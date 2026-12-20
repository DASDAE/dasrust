"""
Corners of spools: attrs of every kind, selections replayed, chunks
refused and planned, reports and the index, each compared with dascore
at the pin.
"""

import os
import pickle
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both

DAY, SECOND = np.timedelta64(1, "D"), np.timedelta64(1, "s")


def _kinds(patches):
    """Patches holding an attr of each kind the index keeps apart."""
    start = np.datetime64("2020-01-01")
    return [
        p.update_attrs(flag=bool(n % 2), stamp=start + n * DAY, span=n * SECOND)
        for n, p in enumerate(patches)
    ]


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """For each library, a folder of the patches, indexed once."""
    out = {}
    for dc in (dascore, dasrust):
        root = tmp_path_factory.mktemp(dc.__name__)
        for num, patch in enumerate(_kinds(dascore.get_example_spool("random_das"))):
            patch.io.write(root / f"{num}.h5", "DASDAE")
        dc.spool(root).update(progress=None)
        out[dc.__name__] = root
    return out


def _spool(dc, where, folders):
    """The random spool's patches, with attrs of every kind, held in `where`."""
    if where == "memory":
        return dc.spool(_kinds(dc.get_example_spool("random_das")))
    return dc.spool(folders[dc.__name__])


KINDS = ["flag", "stamp", "span"]


class TestAttrKinds:
    """Bool, time and duration attrs, held in memory or by an index."""

    @pytest.fixture(params=["memory", "directory"])
    def where(self, request):
        """Where the spool's patches are held."""
        return request.param

    @pytest.mark.parametrize(
        "select",
        [
            dict(flag=True),
            dict(flag=[False]),
            dict(stamp=(np.datetime64("2020-01-02"), None)),
            dict(stamp=np.datetime64("2020-01-03")),
            dict(span=(None, SECOND)),
            dict(span=2 * SECOND),
        ],
    )
    def test_select(self, where, folders, select):
        """A selection by an attr of each kind keeps the rows dascore's does."""
        both(
            lambda dc: _spool(dc, where, folders).select(**select).get_contents()[KINDS]
        )

    @pytest.mark.parametrize("name", KINDS)
    def test_sort(self, where, folders, name):
        """A sort by an attr of each kind orders the rows as dascore's."""
        both(lambda dc: _spool(dc, where, folders).sort(name).get_contents()[KINDS])

    def test_union_and_pickle(self, where, folders):
        """A union of two spools, and a pickled copy, keep every kind."""

        def joined(dc):
            spool = _spool(dc, where, folders)
            other = spool.select(flag=True)
            out = pickle.loads(pickle.dumps(spool + other))
            return out.get_contents()[KINDS]

        both(joined)


def _plain(dc):
    """The example patch."""
    return dc.get_example_patch()


def _along(dc, name, values):
    """The example patch with a coordinate along distance."""
    patch = dc.get_example_patch()
    return patch.update_coords(**{name: ("distance", values(patch))})


def _width(patch):
    """The example patch's distance count."""
    return len(patch.coords.get_array("distance"))


# Patches whose coordinates are of the families selections and plans meet.
FAMILIES = {
    "float32": lambda dc: _plain(dc).update_coords(
        distance=_plain(dc).coords.get_array("distance").astype(np.float32)
    ),
    "int": lambda dc: _plain(dc).update_coords(
        distance=np.arange(_width(_plain(dc)), dtype=np.int64) * 2
    ),
    "text": lambda dc: _along(
        dc, "name", lambda p: np.array([f"c{i:03d}" for i in range(_width(p))])
    ),
    "times": lambda dc: _along(
        dc,
        "when",
        lambda p: np.datetime64("2020-01-01") + np.arange(_width(p)) * SECOND,
    ),
    "lat": lambda dc: _along(dc, "lat", lambda p: np.linspace(10.0, 20.0, _width(p))),
}


def _shown(spool):
    """
    A spool's envelopes, float32 as float64 (deviations.md), and its
    patches' data and coordinates (their ids name each library's folder).
    """
    frame = spool.get_contents()
    frame = frame[[c for c in frame.columns if c.endswith(("_min", "_max", "_step"))]]
    frame = frame.astype({c: "float64" for c in frame if frame[c].dtype == "float32"})
    return frame, [(np.asarray(patch.data), patch.coords) for patch in spool]


PCT = dascore.units.percent
M = dascore.units.get_quantity("m")


def _mem(family, *selects):
    """A spool in memory of one family's patch, the selections applied."""

    def run_it(dc):
        spool = dc.spool([FAMILIES[family](dc) if family else _plain(dc)])
        for kwargs in selects:
            spool = spool.select(**kwargs)
        return _shown(spool)

    return run_it


# Selections replayed on a memory spool's envelopes, as dascore's frame.
REPLAYS = {
    "float32 percents": _mem(
        "float32", dict(distance=(10 * PCT, 60 * PCT), relative=True)
    ),
    "float32 offsets crossed": _mem("float32", dict(distance=(10, 5), relative=True)),
    "time percents from the end": _mem(
        None, dict(time=(-50 * PCT, None), relative=True)
    ),
    "offsets crossed": _mem(None, dict(distance=(10, 5), relative=True)),
    "offsets after offsets keeping all": _mem(
        None,
        dict(distance=(0, 10000), relative=True),
        dict(distance=(1, None), relative=True),
    ),
    "a duration offset on distance": _mem(
        None, dict(distance=(SECOND, None), relative=True)
    ),
    "offsets after quantity offsets": _mem(
        None,
        dict(distance=(10 * M, None), relative=True),
        dict(distance=(1, None), relative=True),
    ),
    "offsets after percents": _mem(
        None,
        dict(distance=(10 * PCT, None), relative=True),
        dict(distance=(1, None), relative=True),
    ),
    "float32 offsets after offsets keeping all": _mem(
        "float32",
        dict(distance=(0, None), relative=True),
        dict(distance=(1, None), relative=True),
    ),
    "offsets after samples emptying": _mem(
        None,
        dict(distance=(5, 5), samples=True),
        dict(distance=(1, None), relative=True),
    ),
}

# Sorts and attr selections of memory spools, as dascore's frame.
ORDERS = {
    "by a text coordinate": lambda dc: dc.spool(
        [FAMILIES["text"](dc), _plain(dc)]
    ).sort("name"),
    "by a time coordinate off time": lambda dc: dc.spool(
        [FAMILIES["times"](dc), _plain(dc)]
    ).sort("when"),
    "by time, then sliced": lambda dc: dc.get_example_spool("random_das").sort("time")[
        1:
    ],
    "chunked by time, then sliced": lambda dc: (
        dc.get_example_spool("random_das").chunk(time=4).sort("time")[1:]
    ),
    "a text range, then sliced": lambda dc: dc.spool([FAMILIES["text"](dc)]).select(
        name=("c010", "c020")
    )[0:1],
    "a range of bools": lambda dc: dc.spool(
        [_plain(dc).update_attrs(flag=True), _plain(dc).update_attrs(flag=False)]
    ).select(flag=(False, True)),
}


class TestReplay:
    """Selections, sorts and attr ranges on memory spools, as dascore's."""

    @pytest.mark.parametrize("case", REPLAYS)
    def test_selected(self, case):
        """The selections' envelopes and patches are dascore's."""
        both(REPLAYS[case])

    @pytest.mark.parametrize("case", ORDERS)
    def test_ordered(self, case):
        """The rows and their order are dascore's."""
        both(lambda dc: _shown(ORDERS[case](dc)))


def _uneven(dc, values=None):
    """The example patch on an unevenly sampled distance."""
    patch = dc.get_example_patch()
    n = _width(patch)
    return patch.update_coords(
        distance=np.cumsum(np.linspace(1.0, 2.0, n)) if values is None else values(n)
    )


CHUNK_REFUSALS = {
    # numpy's arange: windows it cannot number, address or allocate
    "more windows than numpy numbers": lambda dc: dc.spool([_uneven(dc)]).chunk(
        distance=1e-17
    ),
    "more window bytes than numpy addresses": lambda dc: dc.spool([_uneven(dc)]).chunk(
        distance=1e-16
    ),
    "windows numpy cannot allocate": lambda dc: dc.spool([_uneven(dc)]).chunk(
        distance=1e-12
    ),
    "text labels": lambda dc: dc.spool(
        [_uneven(dc, lambda n: np.array([f"c{i:03d}" for i in range(n)]))]
    ).chunk(distance=2),
}


def _duration(dc):
    """The example patch on a time of durations."""
    patch = _plain(dc)
    time = patch.coords.get_array("time")
    return patch.update_coords(time=time - time[0])


def _uneven_time(dc):
    """The example patch on unevenly sampled times."""
    patch = _plain(dc)
    time = patch.coords.get_array("time")
    steps = np.cumsum(np.linspace(1, 2, len(time))).astype("timedelta64[ms]")
    return patch.update_coords(time=time[0] + steps)


CHUNK_REFUSALS.update(
    {
        "a time longer than every stretch": lambda dc: dc.spool([_plain(dc)]).chunk(
            time=1000
        ),
        "a time longer than both kinds' stretches": lambda dc: dc.spool(
            [_plain(dc), _duration(dc)]
        ).chunk(time=1000),
        "a length shorter than an integer step": lambda dc: dc.spool(
            [FAMILIES["int"](dc)]
        ).chunk(distance=1),
        "an overlap as long as the length": lambda dc: dc.spool([_plain(dc)]).chunk(
            time=1, overlap=1
        ),
        "a size beside an unevenly sampled dimension": lambda dc: dc.spool(
            [_uneven_time(dc)]
        ).chunk(distance=1 * dascore.units.get_quantity("MB")),
    }
)


class TestChunkRefusals:
    """Chunks refused as dascore refuses them."""

    @pytest.mark.parametrize("case", CHUNK_REFUSALS)
    def test_refused(self, case):
        """The call fails with dascore's class and message."""
        assert both(CHUNK_REFUSALS[case]).error is not None

    def test_one_sample_past_the_size(self):
        """A size smaller than one sample warns as dascore's, a sample a patch."""
        byte = dascore.units.get_quantity("byte")
        out = both(lambda dc: len(dc.spool([_plain(dc)]).chunk(time=1 * byte)))
        assert out.warnings


def _indexed(factory, name, patches):
    """For each library, a folder of the patches, indexed once."""
    out = {}
    for dc in (dascore, dasrust):
        root = factory.mktemp(f"{dc.__name__}-{name}")
        for num, patch in enumerate(patches):
            patch.io.write(root / f"{num}.h5", "DASDAE")
        dc.spool(root).update(progress=None)
        out[dc.__name__] = root
    return out


def _fresh(dc, tmp_path) -> Path:
    """A new, empty folder for one call of one library."""
    return Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))


# Edits that leave an index file out of the shape dascore checks for, and
# whether the index is opened read only. dasrust's newer index says the
# oldest version that reads it, and is refused where that is newer.
NEWER = {
    "dascore": "UPDATE meta_data SET index_version = 999",
    "dasrust": "UPDATE meta_data SET index_version = 999, min_reader_version = 999",
}
INDEX_EDITS = {
    "no meta_data table": "DROP TABLE meta_data",
    "no meta_data row": "DELETE FROM meta_data",
    "a newer version": NEWER,
    "a newer version, read only": NEWER,
    "a missing table": "DROP TABLE coord_variants",
    "a missing trigger": "DROP TRIGGER count_patch_added",
    "a missing column": "ALTER TABLE meta_data RENAME COLUMN max_shift TO other",
    "a missing attr column": (
        "INSERT INTO attr_meta (attr_name, value_kind, column_name, units) "
        "VALUES ('ghost', 'num', 'ghost__num', NULL)"
    ),
}


class TestIndexRefusals:
    """An index file out of shape is refused as dascore refuses it."""

    @pytest.mark.parametrize("edit", INDEX_EDITS)
    @pytest.mark.parametrize("dc", [dascore, dasrust])
    def test_refused(self, folders, tmp_path, edit, dc):
        """Each library refuses its own malformed or newer index."""
        work = shutil.copytree(folders[dc.__name__], _fresh(dc, tmp_path) / "w")
        index = work / f".{dc.__name__}_index.sqlite3"
        sql = INDEX_EDITS[edit]
        sql = sql[dc.__name__] if isinstance(sql, dict) else sql
        with closing(sqlite3.connect(index)) as con:
            con.executescript(f"PRAGMA synchronous = OFF; {sql}")
        with pytest.raises(dascore.exceptions.InvalidIndexError):
            spool = (
                dc.spool(index=index) if edit.endswith("read only") else dc.spool(work)
            )
            spool.get_contents()


@pytest.fixture(scope="module")
def marked(tmp_path_factory):
    """For each kind, each library's folder of patches marked in that kind;
    `some` marks only the first, with attrs of every kind.
    """
    marks = {"bool": lambda n: bool(n % 2), "str": lambda n: f"t{n}", "num": float}
    spool = dascore.get_example_spool("random_das")
    patches = {
        k: [p.update_attrs(mark=f(n)) for n, p in enumerate(spool)]
        for k, f in marks.items()
    }
    some = dict(
        mark=1.0, label="x", flag=True, stamp=np.datetime64("2020"), span=SECOND
    )
    patches["some"] = [
        p.update_attrs(**some) if not n else p for n, p in enumerate(spool)
    ]
    return {kind: _indexed(tmp_path_factory, kind, ps) for kind, ps in patches.items()}


@pytest.fixture(scope="module")
def stations(tmp_path_factory):
    """Each library's folder of a patch along text stations and one along numbers."""
    patch = dascore.get_example_patch().rename_coords(distance="station")
    labels = np.array([f"s{i:03d}" for i in range(patch.shape[0])])
    return _indexed(
        tmp_path_factory, "stations", [patch.update_coords(station=labels), patch]
    )


# Selections of a union of two indexes, the attr of another kind in each.
UNION_SELECTS = {
    "equal": ("bool", "str", dict(mark=True)),
    "among one kind": ("bool", "str", dict(mark=[True])),
    "among two kinds": ("bool", "str", dict(mark=[True, "t1"])),
    "glob": ("bool", "str", dict(mark="t*")),
    "regex": ("bool", "str", dict(mark=re.compile("t[01]"))),
    "range": ("num", "str", dict(mark=(0.5, 2.0))),
    "range, some unmarked": ("some", "num", dict(mark=(0.5, None))),
    "source path regex": ("num", "str", dict(source_path=re.compile(r".*[12]\.h5$"))),
}
S = dascore.get_quantity("s")
# Selections of text and number stations, and of quantities offset from the start.
STATION_SELECTS = {
    "text range": dict(station=("s001", "s005")),
    "offsets past text": dict(station=(1, 3), relative=True),
    "offset in units none hold": dict(station=(1 * S, None), relative=True),
    "offset in held units": dict(time=(1 * S, None), relative=True),
}


class TestIndexSelect:
    """Selections of indexes, and of their unions, keep the rows dascore's keep."""

    @pytest.mark.parametrize("case", UNION_SELECTS)
    def test_union(self, marked, case):
        """A union of indexes holding the attr in other kinds selects as dascore's."""
        one, other, select = UNION_SELECTS[case]

        def run(dc):
            spool = dc.spool(marked[one][dc.__name__]) + dc.spool(
                marked[other][dc.__name__]
            )
            return spool.select(**select).get_contents()[["mark"]]

        both(run)

    @pytest.mark.parametrize("case", STATION_SELECTS)
    def test_stations(self, stations, case):
        """Text and number stations select as dascore's."""
        select = STATION_SELECTS[case]
        both(lambda dc: dc.spool(stations[dc.__name__]).select(**select).get_contents())


class TestIndexUpdate:
    """Updates writing what the index held apart, as dascore writes it."""

    def test_units_given_later(self, tmp_path):
        """An attr indexed bare takes the units a later update brings."""
        patch, m = dascore.get_example_patch(), dascore.get_quantity("m")

        def run(dc):
            root = _fresh(dc, tmp_path)
            for name, gain in [("a", 2.0), ("b", 3 * m), ("c", 5 * m)]:
                patch.update_attrs(gain=gain).io.write(root / f"{name}.h5", "DASDAE")
                spool = dc.spool(root).update(progress=None)
            return spool.get_contents()[["gain"]], len(spool.select(gain=(4 * m, None)))

        both(run)

    def test_names_sharing_a_column(self, tmp_path):
        """Two attr names of one column name each keep their own column."""
        patch = dascore.get_example_patch()

        def run(dc):
            root = _fresh(dc, tmp_path)
            patch.update_attrs(Gain=2.0).io.write(root / "a.h5", "DASDAE")
            patch.update_attrs(gain=3.0).io.write(root / "b.h5", "DASDAE")
            spool = dc.spool(root).update(progress=None)
            selected = len(spool.select(gain=3.0)), len(spool.select(Gain=2.0))
            return spool.get_contents()[["Gain", "gain"]], selected

        both(run)

    @pytest.mark.parametrize("folder, renamed", [("_x=1", "_x=2"), ("run=1", "run=2")])
    def test_hive_folder_renamed(self, tmp_path, folder, renamed):
        """A hive folder renamed in place, its key skipped by name or held by
        another file as a number, as dascore renames it.
        """
        patch = dascore.get_example_patch()

        def run(dc):
            root = _fresh(dc, tmp_path)
            patch.io.write(root / folder / "a.h5", "DASDAE")
            patch.update_attrs(run=5.0).io.write(root / "b.h5", "DASDAE")
            dc.spool(root).update(progress=None)
            os.rename(root / folder, root / renamed)
            return dc.spool(root).update(progress=None).get_contents()

        both(run)

    def test_copy_outside_scope(self, tmp_path):
        """A copy into the scope, its stats kept, leaves the original indexed."""
        patch = dascore.get_example_patch()

        def run(dc):
            root = _fresh(dc, tmp_path)
            patch.io.write(root / "a" / "x.h5", "DASDAE")
            dc.spool(root).update(progress=None)
            (root / "b").mkdir()
            shutil.copy2(root / "a" / "x.h5", root / "b" / "x.h5")
            spool = dc.spool(root).update(paths=["b"], progress=None)
            return spool.get_contents()

        both(run)

    def test_unreadable_renamed_and_retried(self, tmp_path):
        """An unreadable file renamed is scanned again at its new path."""

        def run(dc):
            root = _fresh(dc, tmp_path)
            dascore.get_example_patch().io.write(root / "x.h5", "DASDAE")
            (root / "junk.h5").write_bytes(b"no reader reads this" * 10)
            dc.spool(root).update(progress=None)
            os.rename(root / "junk.h5", root / "junk2.h5")
            spool = dc.spool(root).update(progress=None, retry_unreadable=True)
            return spool.get_contents()

        both(run)

    def test_union_of_one_files_patches(self, tmp_path):
        """A union of one file's patches, whole or a patch each, keeps each once."""
        patch = dascore.get_example_patch()
        start = patch.get_coord("time").min()
        later = patch.update_coords(time_min=start + 60 * SECOND)
        patches = [patch.update_attrs(tag="a"), later.update_attrs(tag="b")]

        def run(dc):
            root = _fresh(dc, tmp_path)
            dascore.write(dascore.spool(patches), root / "two.h5", "DASDAE")
            spool = dc.spool(root).update(progress=None)
            each = spool.select(tag="a") + spool.select(tag="b")
            frames = (spool + spool).get_contents(), each.get_contents()
            return [f[["tag", "time_min"]] for f in frames]

        both(run)


def _halves(patch, dim, at=100):
    """A patch split in two along a dimension, at a sample."""
    return [
        patch.select(**{dim: (0, at)}, samples=True),
        patch.select(**{dim: (at, None)}, samples=True),
    ]


def _flipped(patch, dim):
    """A patch with a dimension's labels reversed."""
    return patch.update_coords(**{dim: patch.coords.get_array(dim)[::-1]})


def _rider(patch, values):
    """A patch with a coordinate riding time."""
    n = len(patch.coords.get_array("time"))
    return patch.update_coords(clock=("time", values(n)))


def _channels(dc):
    """The example patch on a text dimension, `channel`."""
    patch = _plain(dc).rename_coords(distance="channel")
    n = len(patch.coords.get_array("channel"))
    return patch.update_coords(channel=np.array([f"c{i:03d}" for i in range(n)]))


# Two-patch spools planned along each dimension.
PLAN_SPOOLS = {
    "time halves": lambda dc: _halves(_plain(dc), "time"),
    "distance halves": lambda dc: _halves(_plain(dc), "distance"),
    "descending time halves": lambda dc: _halves(_flipped(_plain(dc), "time"), "time"),
    "descending distance halves": lambda dc: _halves(
        _flipped(_plain(dc), "distance"), "distance"
    ),
    "lat differs": lambda dc: [
        p.update_coords(lat=("distance", np.linspace(0, 10, _width(p)) + 10 * k))
        for k, p in enumerate(_halves(_plain(dc), "time"))
    ],
    "lat alike": lambda dc: _halves(FAMILIES["lat"](dc), "time"),
    "time rider": lambda dc: _halves(
        _rider(_plain(dc), lambda n: np.linspace(0, 1, n)), "time"
    ),
    "descending time rider": lambda dc: _halves(
        _rider(_plain(dc), lambda n: np.linspace(1, 0, n)), "time"
    ),
    "int distance halves": lambda dc: _halves(FAMILIES["int"](dc), "distance"),
    "float32 distance halves": lambda dc: _halves(FAMILIES["float32"](dc), "distance"),
}

MB = dascore.units.get_quantity("MB")
PLAN_OPS = {
    "chunk time": lambda sp: sp.chunk(time=1),
    "merge time": lambda sp: sp.chunk(time=None),
    "merge time keeping the first": lambda sp: sp.chunk(
        time=None, conflict="keep_first"
    ),
    "merge time dropping conflicts": lambda sp: sp.chunk(time=None, conflict="drop"),
    "chunk distance": lambda sp: sp.chunk(distance=50),
    "merge distance": lambda sp: sp.chunk(distance=None),
    "concatenate time": lambda sp: sp.concatenate(time=None),
    "concatenate time keeping the first": lambda sp: sp.concatenate(
        time=None, conflict="keep_first"
    ),
    "concatenate distance": lambda sp: sp.concatenate(distance=None),
    "chunk time by size": lambda sp: sp.chunk(time=1 * MB),
    "chunk distance by size": lambda sp: sp.chunk(distance=1 * MB),
}

# dascore's contents keep `lat_step` of a rider a drop removed; noted, not logged
PLAN_SKIPPED = {("lat differs", "merge time dropping conflicts")}


CUT = dict(channel=(5, 150), samples=True)
START = dascore.get_example_patch().get_coord("time").min()
# Plans of a spool split along a text dimension.
TEXT_OPS = {
    "concatenated": lambda sp: sp.concatenate(channel=None),
    "concatenated in ones": lambda sp: sp.concatenate(channel=1),
    "cut and concatenated": lambda sp: sp.select(**CUT).concatenate(channel=None),
    "cut and concatenated along time": lambda sp: sp.select(**CUT).concatenate(
        time=None
    ),
    "cut and chunked along time": lambda sp: sp.select(**CUT).chunk(time=1),
    # loading the member selects its text labels, which they refuse
    "cut in time and concatenated": lambda sp: sp.select(
        time=(None, START + 4 * SECOND)
    ).concatenate(channel=None),
    "concatenated along a new dimension": lambda sp: sp.concatenate(shot=None),
}


class TestPlanFamilies:
    """Chunks and concatenations of two-patch spools, as dascore plans them."""

    @pytest.mark.parametrize(
        ("spool", "op"),
        [(s, o) for s in PLAN_SPOOLS for o in PLAN_OPS if (s, o) not in PLAN_SKIPPED],
    )
    def test_shown(self, spool, op):
        """The plan's contents and patches are dascore's."""
        both(lambda dc: _shown(PLAN_OPS[op](dc.spool(PLAN_SPOOLS[spool](dc)))))

    @pytest.mark.parametrize(
        "op",
        [dict(time=1), dict(time=1, overlap=0.5)],
        ids=["windows", "overlapping windows"],
    )
    def test_unevenly_sampled_time(self, op):
        """Stepless times chunk into numpy's arange of ticks, as dascore's."""
        both(lambda dc: _shown(dc.spool([_uneven_time(dc)]).chunk(**op)))

    def test_time_attrs_carried(self):
        """A time attr the members share carries to the output."""

        def run_it(dc):
            patches = [
                p.update_attrs(stamp=np.datetime64("2020-01-01"))
                for p in dc.get_example_spool("random_das")
            ]
            planned = dc.spool(patches).chunk(time=None)
            return planned.get_contents()[["stamp"]], len(planned)

        both(run_it)

    @pytest.mark.parametrize("op", TEXT_OPS)
    def test_text_dimension(self, op):
        """A text dimension concatenates, cut or whole, as dascore's. Beside
        a cut one, the contents of a plan along time differ (#107).
        """
        shown = list if "along time" in op else _shown
        both(
            lambda dc: shown(TEXT_OPS[op](dc.spool(_halves(_channels(dc), "channel"))))
        )


def _grid(dc, x, coords=None):
    """A 3 by 4 patch on dimensions x and y, with these coordinates."""
    return dc.Patch(
        data=np.ones((3, 4)),
        coords=coords or {"x": x, "y": np.arange(4)},
        dims=("x", "y"),
    )


@pytest.fixture(scope="module")
def odd(tmp_path_factory):
    """Folders of patches sampled unevenly or lacking a dimension's labels."""
    patches = [
        _grid(dascore, np.array([0, 1, 5])).update_attrs(tag="uneven"),
        _grid(dascore, None, {"x": np.arange(3)}).update_attrs(tag="unlabeled"),
    ]
    return _indexed(tmp_path_factory, "odd", patches)


T0 = dascore.get_example_spool("random_das")[0].get_coord("time").min()
# Loads whose size is estimated from envelopes, refused past the memory there is.
LOADS = {
    "trimmed in time": lambda dc, f: f(dc).select(time=(None, T0 + 2 * SECOND)),
    "trimmed in distance": lambda dc, f: f(dc).select(distance=(10, 100)),
    "chunked": lambda dc, f: f(dc).chunk(time=2),
}
ODD_LOADS = {
    "trimmed unevenly sampled": lambda sp: sp.select(tag="uneven", y=(1, None)),
    "trimmed without labels": lambda sp: sp.select(tag="unlabeled", x=(1, None)),
}


class TestIndexedViews:
    """Loads, patterns and selections of indexed spools, as dascore's."""

    @pytest.mark.parametrize("case", LOADS)
    def test_load_estimate(self, folders, monkeypatch, case):
        """The bytes a load needs are dascore's estimate."""
        monkeypatch.setattr(dascore.core.spool, "available_memory", lambda: 1)
        spool = lambda dc: _spool(dc, "directory", folders)  # noqa: E731
        assert both(lambda dc: LOADS[case](dc, spool).load()).error is not None

    @pytest.mark.parametrize("case", ODD_LOADS)
    def test_odd_load_estimate(self, odd, monkeypatch, case):
        """Rows whose sizes the envelopes cannot tell count as dascore's."""
        monkeypatch.setattr(dascore.core.spool, "available_memory", lambda: 1)
        both(lambda dc: ODD_LOADS[case](dc.spool(odd[dc.__name__])).load())

    def test_unlabeled_row(self, tmp_path_factory):
        """A row whose label is NaN is kept as its files merge twice, though
        no range of labels holds it.
        """
        patches = [
            dascore.Patch(
                data=np.arange(4.0)[:, None] * 1000 + start + np.arange(100),
                coords={
                    "distance": [0, np.nan, 2, 3],
                    "time": start + np.arange(100.0),
                },
                dims=("distance", "time"),
            )
            for start in (0, 50)
        ]
        roots = _indexed(tmp_path_factory, "unlabeled", patches)

        def merged_twice(dc):
            once = dc.spool(roots[dc.__name__]).chunk(time=None)
            return list(once.select(time=(10, 120)).chunk(time=None))

        (patch,) = both(merged_twice).value
        assert patch.shape == (4, 111)

    def test_source_path_pattern(self, folders):
        """A pattern over source paths keeps the rows dascore's does."""
        both(
            lambda dc: _shown(
                _spool(dc, "directory", folders).select(
                    source_path=re.compile(r".*1\.h5")
                )
            )
        )


def _graded(dc, missing=False):
    """The random spool with attrs of each kind, the first lacking them if `missing`."""
    patches = _kinds(dc.get_example_spool("random_das"))
    patches = [p.update_attrs(level=float(n)) for n, p in enumerate(patches)]
    if missing:
        patches[0] = dc.get_example_spool("random_das")[0].update_attrs(other=1.0)
    return dc.spool(patches)


# Gap and coverage reports grouped by attrs and envelopes of every kind.
REPORTS = {
    "gaps by a bool": lambda dc: _graded(dc).get_gaps(group=["flag"]),
    "gaps by a time": lambda dc: _graded(dc).get_gaps(group=["stamp"]),
    "gaps by a number": lambda dc: _graded(dc).get_gaps(group="level"),
    "gaps by a bool some lack": lambda dc: _graded(dc, True).get_gaps(group=["flag"]),
    "gaps by a time some lack": lambda dc: _graded(dc, True).get_gaps(group=["stamp"]),
    "gaps by a number some lack": lambda dc: _graded(dc, True).get_gaps(
        group=["level"]
    ),
    "gaps by a NaN number": lambda dc: dc.spool(
        [p.update_attrs(level=np.nan) for p in dc.get_example_spool("random_das")]
    ).get_gaps(group=["level"]),
    "gaps by an envelope's step": lambda dc: _graded(dc).get_gaps(
        group=["distance_step"]
    ),
    "gaps by an envelope some lack": lambda dc: dc.spool(
        [FAMILIES["lat"](dc), _plain(dc)]
    ).get_gaps(group=["lat_min"]),
    "gaps by a name the report emits": lambda dc: _graded(dc).get_gaps(group=["span"]),
    "coverage by a time and a bool": lambda dc: _graded(dc, True).get_coverage(
        group=["stamp", "flag"]
    ),
}


class TestReports:
    """Gap and coverage reports grouped as dascore groups them."""

    @pytest.mark.parametrize("case", REPORTS)
    def test_grouped(self, case):
        """The report's frame, or its refusal, is dascore's."""
        both(REPORTS[case])


def _holed(dc, dim, uneven=False):
    """The example patch with a hole along a dimension; `uneven` moves a label."""
    patch = _plain(dc)
    first, second = (
        patch.select(**{dim: (0, 100)}, samples=True),
        patch.select(**{dim: (200, 300)}, samples=True),
    )
    if uneven:
        labels = second.coords.get_array(dim).copy()
        labels[1] = labels[0] + (labels[1] - labels[0]) / 3
        second = second.update_coords(**{dim: labels})
    return dc.spool([first, second]).concatenate(**{dim: None})[0]


# Plans and reports of a patch whose coordinate holds two runs.
RUNS = {
    "chunked along time": lambda dc: _shown(
        dc.spool([_holed(dc, "time")]).chunk(time=0.1)
    ),
    "chunked along an uneven distance": lambda dc: _shown(
        dc.spool([_holed(dc, "distance", True)]).chunk(distance=20)
    ),
    "gaps along time": lambda dc: dc.spool([_holed(dc, "time")]).get_gaps(),
}


class TestRuns:
    """A coordinate with a hole, planned and reported as dascore's."""

    @pytest.mark.parametrize("case", RUNS)
    def test_planned(self, case):
        """The plan or report is dascore's."""
        both(RUNS[case])
