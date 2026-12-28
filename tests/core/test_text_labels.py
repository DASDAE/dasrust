"""
A spool selected by the labels of its text coordinates. Patches whose ends
leave room for a label stay, and are cut as they load, so nothing is read to
select. Each test compares with dascore.
"""

import pickle
import re
import shutil

import dascore
import numpy as np
import obspy
import pytest
from dascore.exceptions import CoordError, InvalidSpoolQueryError

from boundary import both
from core.label_cases import MS, T0, label_chain, label_spool, run_label_chain

STATIONS = ("AAA", "BBB", "CCC")
WHERE = ("memory", "directory", "union")

# Two patches along t: one station throughout, and three along x.
ALONE = {"x": [0.0, 1.0], "s": "BB", "c": "ZZ"}
SEVERAL = {"x": [0.0, 1.0, 2.0], "s": ["AA", "BC", "D"], "c": "ZZ"}
EMPTY = {"x": [], "s": "BB", "c": "ZZ"}


def _patches(*specs, n=4):
    """Patches of `n` samples a millisecond apart, one after another."""
    out = []
    for k, spec in enumerate(specs):
        size = len(spec["x"])
        rider = np.broadcast_to(np.array(spec["s"]), size)
        coords = {"x": np.array(spec["x"]), "t": T0 + (k * n + np.arange(n)) * MS}
        coords |= {"s": ("x", rider), "c": ("t", np.array([spec["c"]] * n))}
        out.append(coords)
    return out


def _loaded(spool):
    """How many patches a spool holds, their stations and their shapes."""
    held = [(p.get_array("s").tolist(), p.shape) for p in spool]
    return len(spool), held, spool.unresolved_coords, spool.get_contents()


@pytest.fixture(scope="module")
def stations(tmp_path_factory):
    """The MiniSEED files of three stations, one trace each."""
    folder = tmp_path_factory.mktemp("stations") / "pristine"
    folder.mkdir()
    for k, station in enumerate(STATIONS):
        header = {"network": "XX", "station": station, "channel": "HHZ"}
        header |= {"sampling_rate": 100.0, "starttime": obspy.UTCDateTime(2024, 1, 1)}
        trace = obspy.Trace(np.arange(600, dtype="i4") + 1000 * k, header)
        trace.write(str(folder / f"{station}.mseed"), format="MSEED")
    return folder


class TestStations:
    """A folder of one trace a file, selected by the codes of the traces."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize(
        ("selection", "kept"),
        [
            ({"station": "AAA"}, ["AAA"]),
            ({"station": ["AAA", "CCC"]}, ["AAA", "CCC"]),
            ({"station": np.array(["CCC", "AAA"])}, ["AAA", "CCC"]),
            ({"station": "*A*"}, ["AAA"]),
            ({"station": re.compile("^[BC]")}, ["BBB", "CCC"]),
            ({"seed_id": "XX.AAA..HHZ"}, ["AAA"]),
            ({"channel": "HH?", "station": "BBB"}, ["BBB"]),
            ({"station": "ZZZ"}, []),
            ({"station": []}, []),
            ({"station": ["AAA", "C*"]}, ["AAA", "CCC"]),
            ({"station": np.array(["?B?"])}, ["BBB"]),
            ({"station": {"AAA", "[C]*"}}, ["AAA", "CCC"]),
            ({"station": {"AAA", 5}}, InvalidSpoolQueryError),
            ({"station": (0, 5)}, InvalidSpoolQueryError),
            ({"station": 5}, InvalidSpoolQueryError),
            # a range is taken, and refused as the patch loads
            ({"station": ("AAA", "AAA")}, CoordError),
        ],
    )
    def test_selected(self, stations, selection, kept, where):
        """One code, several, a glob and a pattern, and what selects nothing."""

        def run(dc):
            folder = stations.parent / "files"
            shutil.rmtree(folder, ignore_errors=True)
            shutil.copytree(stations, folder)
            spool = dc.spool(folder).update(progress=None)
            spool = dc.spool(list(spool)) if where == "memory" else spool
            spool = spool.select(**selection)
            assert len(spool) == (1 if kept is CoordError else len(kept))
            return spool.get_contents(), list(spool)

        out = both(run)
        if isinstance(kept, list):
            got = [p.get_array("station").tolist() for p in out.value[1]]
            assert got == [[x] for x in kept]
        else:
            assert isinstance(out.error, kept)

    @pytest.mark.parametrize("location", ["", "00"])
    def test_one_that_shares_a_patch(self, tmp_path, location):
        """A station lies beside another in one file, and alone in the next."""
        header = {"network": "XX", "location": location, "channel": "HHZ"}
        header["sampling_rate"] = 100.0
        for day, sizes in enumerate([(600, 600), (600, 500)]):
            header["starttime"] = obspy.UTCDateTime(2024, 1, 1) + 6 * day
            traces = [
                obspy.Trace(np.arange(n, dtype="i4"), header | {"station": station})
                for station, n in zip(STATIONS, sizes, strict=False)
            ]
            obspy.Stream(traces).write(str(tmp_path / f"{day}.mseed"), format="MSEED")

        def run(dc):
            one = dc.spool(tmp_path).update(progress=None).select(station=STATIONS[0])
            merged, windows = one.chunk(time=None), one.chunk(time=2)
            return list(merged.chunk(time=2)), list(windows.chunk(time=None))

        assert [len(x) for x in both(run).value] == [6, 1]


class TestSelected:
    """What a selection by label says of the patches it may cut."""

    @pytest.mark.parametrize("where", WHERE)
    @pytest.mark.parametrize(
        "labels",
        [
            *("BB", "BC", "C", "B*", ["AA", "D"], ["B", "C"], re.compile("[AD]")),
            *("?", "E", ["?", "BB"], {"A*"}, np.array(["E*", "C?"]), ["[B]"]),
        ],
    )
    def test_kept(self, tmp_path, labels, where):
        """A patch of several labels stays where its ends leave room for one."""

        def run(dc):
            spool = label_spool(dc, _patches(ALONE, SEVERAL), where, tmp_path)
            return _loaded(spool.select(s=labels))

        both(run)

    @pytest.mark.parametrize("where", WHERE)
    @pytest.mark.parametrize("labels", ["BB", ["BB"], [], "", re.compile("B"), "*"])
    def test_no_labels(self, tmp_path, labels, where):
        """A patch without samples holds none of the labels asked for."""

        def run(dc):
            spool = label_spool(dc, _patches(ALONE, EMPTY), where, tmp_path)
            return _loaded(spool.select(s=labels))

        both(run)

    @pytest.mark.parametrize("where", WHERE)
    def test_loaded_coords(self, tmp_path, where):
        """Loaded coordinates tell the patches that hold none of the labels."""

        def run(dc):
            spool = label_spool(dc, _patches(ALONE, SEVERAL), where, tmp_path)
            found = [spool.select(s=x) for x in ("BC", "C")]
            return [len(x) for x in found], [_loaded(x.load_coords()) for x in found]

        lengths, loaded = both(run).value
        assert lengths[0] == lengths[1] == loaded[0][0] and loaded[1][0] == 0

    @pytest.mark.parametrize("where", WHERE)
    @pytest.mark.parametrize("by", ["samples", "relative"])
    def test_counted(self, tmp_path, by, where):
        """Samples are counted before the labels cut, or once they are loaded."""

        def run(dc, then):
            spool = label_spool(dc, _patches(ALONE, SEVERAL), where, tmp_path)
            by_label, counted = {"s": ["AA", "BC", "BB"]}, {"x": (1, None), by: True}
            if then == "first":
                return _loaded(spool.select(**counted).select(**by_label))
            spool = spool.select(**by_label)
            spool = spool.load_coords() if then == "loaded" else spool
            return _loaded(spool.select(**counted))

        first, loaded = (both(run, then).value for then in ("first", "loaded"))
        assert first[0] == loaded[0]
        assert "Select by label last" in str(both(run, "refused").error)
        # along another dimension nothing is cut that is counted
        both(
            lambda dc: _loaded(
                label_spool(dc, _patches(ALONE, SEVERAL), where, tmp_path)
                .select(s="BC")
                .select(t=(1, 3), samples=True)
            )
        )

    @pytest.mark.parametrize(
        "query",
        [
            {"s": {"BB", 3}},
            {"s": 3},
            {"s": (0, 3)},
            {"s": (0, 3), "relative": True},
            {"s": np.array([True, False])},
            {"s": np.array([["BB"]])},
            {"s": ["BB", 3, "D"]},
            {"x": "BB"},
            {"x": ["BB"]},
            {"s": "BB", "samples": True},
            {"s": ["BB"], "x": (0, 1), "samples": True},
            {"s": re.compile("B"), "relative": True},
            {"tag": ["BB"]},
        ],
    )
    def test_refused(self, query):
        """What is no label, or no coordinate of text."""
        both(lambda dc: dc.spool(_built(dc, ALONE, SEVERAL)).select(**query))

    def test_windows(self):
        """Labels beside a list of windows cut each of the pieces."""
        windows = [(T0 + 1 * MS, T0 + 2 * MS), (T0 + 3 * MS, T0 + 5 * MS)]

        def run(dc):
            spool = dc.spool(_built(dc, ALONE, SEVERAL))
            return _loaded(spool.select(s=["AA", "BB"], t=windows))

        both(run)

    def test_kept_over_an_update(self, tmp_path):
        """A pattern meets the labels of files that came after it."""

        def run(dc):
            spool = label_spool(dc, _patches(ALONE), "directory", tmp_path)
            view = spool.select(s=re.compile("[BD]"))
            before = len(view)
            for k, patch in enumerate(_built(dascore, {**ALONE, "s": "D"}, SEVERAL)):
                patch.io.write(tmp_path / "files" / f"more{k}.h5", "DASDAE")
            spool.update(progress=None)
            return before, _loaded(view)

        before, after = both(run).value
        assert (before, after[0]) == (1, 3)

    @pytest.mark.parametrize("case", range(90))
    def test_seeded(self, case, tmp_path):
        """Random labels in chains with other selections, then a plan."""
        patches, where, steps = label_chain(case)
        both(run_label_chain, patches, where, steps, tmp_path)


class TestAttrs:
    """Attrs of text selected by lists that hold globs."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize(
        ("query", "kept"),
        [
            ({"mark": ["AAA", "C*"]}, 2),
            ({"mark": {"?B?", "[AC]*"}}, 3),
            ({"mark": np.array(["AAA", "B"])}, 1),
            ({"mark": ["ZZZ", "b*"]}, 0),
            ({"mark": ["AA[*]", "x"]}, 0),
            # more globs than SQLite lets one OR join
            ({"mark": ["A*", *(f"{k}*" for k in range(2000))]}, 1),
            ({"data_units": ["m*s"]}, 1),
            ({"data_units": ["m*"]}, 3),
        ],
    )
    def test_listed(self, tmp_path, query, kept, where):
        """An item selects what it equals, and what it matches."""
        files = tmp_path / "files"
        files.mkdir()
        built = _built(dascore, ALONE, ALONE, ALONE)
        for k, (patch, units) in enumerate(zip(built, ["m*s", "m/s", "m"])):
            attrs = {"mark": STATIONS[k], "data_units": units}
            patch.update_attrs(**attrs).io.write(files / f"{k}.h5", "DASDAE")

        def run(dc):
            spool = dc.spool(files).update(progress=None)
            spool = dc.spool(list(spool)) if where == "memory" else spool
            return [p.attrs.mark for p in spool.select(**query)]

        assert len(both(run).value) == kept


class TestCoordinate:
    """A coordinate of text, asked alone."""

    LABELS = ("AA", "AB", "B", "A*", "", "É")

    @pytest.mark.parametrize("shape", [(6,), (2, 3)])
    @pytest.mark.parametrize(
        "query",
        [
            *(["A*"], ["[A]*", "B"], {"A*", "É"}, frozenset(), {"AA", 3}, {"AA", None}),
            *(np.array(["?"]), np.array(["A*", None, "B"], object), "A[*]", (0, 1)),
        ],
    )
    def test_selected(self, query, shape):
        """Labels that equal or match any item; a number is refused."""
        labels = np.array(self.LABELS).reshape(shape)
        both(lambda dc: dc.get_coord(data=labels).select(query))

    @pytest.mark.parametrize("value", ["B", 0, None, np.nan])
    @pytest.mark.parametrize("labels", [["A", "B"], ["B", "A"]])
    def test_next_index(self, labels, value):
        """Text has no next label, sorted or not; positions have one."""
        make = lambda dc: dc.get_coord(data=np.array(labels))  # noqa: E731
        both(lambda dc: make(dc).get_next_index(value))
        both(lambda dc: make(dc).get_next_index(1, samples=True))


def _built(dc, *specs):
    """The patches of `specs`, in memory."""
    return list(label_spool(dc, _patches(*specs), "memory", None))


class TestCompared:
    """Spools whose text the index knows only the ends of."""

    @pytest.mark.parametrize("where", WHERE)
    def test_labels_between_the_ends(self, tmp_path, where):
        """Patches whose labels differ between equal ends are not the same."""

        def run(dc):
            other = {**SEVERAL, "s": ["AA", "C", "D"]}
            out = []
            for k, specs in enumerate([(SEVERAL,), (SEVERAL,), (other,)]):
                root = tmp_path / str(k)
                root.mkdir(exist_ok=True)
                out.append(label_spool(dc, _patches(*specs), where, root))
            return out[0] == out[1], out[0] == out[2]

        assert both(run).value[1] is False

    def test_pickled(self, tmp_path):
        """A selection by label is kept through a pickle."""

        def run(dc):
            spool = label_spool(dc, _patches(ALONE, SEVERAL), "directory", tmp_path)
            view = spool.select(s=re.compile("^B"))
            back = pickle.loads(pickle.dumps(view))
            return back == view, _loaded(back), _loaded(back.select(s="BC"))

        both(run)
