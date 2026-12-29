"""Spools written in the pickle format, and read again."""

import pickle
import shutil

import dascore
import numpy as np
import pytest

import dasrust

VERBS = {
    "whole": lambda spool: spool,
    "selected": lambda spool: spool.select(x=(5, 14)),
    "chunked": lambda spool: spool.chunk(x=None),
    "windows": lambda spool: spool.chunk(x=7, overlap=2),
    "empty": lambda spool: spool[:0],
}


def _patches(dc):
    return [
        dc.Patch(np.arange(10.0) + 10 * i, {"x": np.arange(10.0) + 10 * i}, ("x",))
        for i in range(3)
    ]


def _written(dc, spool, path):
    """What a spool gives, written as pickle and read again."""
    dc.write(spool, path, "pickle")
    with dc.config_context(allow_pickle_format=True):
        return [(p.get_array("x").tolist(), p.data.tolist()) for p in dc.read(path)]


class TestPickledSpools:
    """A spool written as pickle reads as dascore's does."""

    @pytest.mark.parametrize("verb", VERBS)
    @pytest.mark.parametrize("files", [False, True])
    def test_as_dascore(self, tmp_path, verb, files):
        """Its patches, their labels and their data come back."""
        found = []
        for dc in (dascore, dasrust):
            spool = dc.spool(_patches(dc))
            if files:
                folder = tmp_path / dc.__name__
                folder.mkdir()
                for i, patch in enumerate(spool):
                    dc.write(patch, folder / f"{i}.h5", "dasdae")
                spool = dc.spool(folder).update()
            name = tmp_path / f"{dc.__name__}.pkl"
            found.append(_written(dc, VERBS[verb](spool), name))
        assert found[0] == found[1]
        assert found[0] or verb == "empty"

    def test_files_that_are_gone(self, tmp_path):
        """The pickle of a folder's spool needs none of its files."""
        folder = tmp_path / "files"
        folder.mkdir()
        dasrust.write(_patches(dasrust)[0], folder / "a.h5", "dasdae")
        path = tmp_path / "a.pkl"
        dasrust.write(dasrust.spool(folder).update(), path, "pickle")
        shutil.rmtree(folder)
        with dasrust.config_context(allow_pickle_format=True):
            assert dasrust.read(path)[0].data.tolist() == list(range(10))


# selections made of windows, each unlike the others in what it says of them
SELECTIONS = {
    "range": lambda spool: spool.select(x=(1, None)),
    "two ranges": lambda spool: spool.select(x=(1, None)).select(x=(None, 22)),
    "units": lambda spool: spool.select(x=(1 * spool[0].get_coord("x").units, None)),
    "relative": lambda spool: spool.select(x=(1, None), relative=True),
    "samples": lambda spool: spool.select(x=(1, None), samples=True),
    "another coordinate": lambda spool: spool.select(rank=(2, 44)),
}
# one sample left of a window states no step of the other coordinate
LOOSE = {"keep_partial": True, "conflict": "keep_first"}
PLANS = {
    "windows": lambda spool: spool.chunk(x=2, **LOOSE),
    "counted windows": lambda spool: spool.chunk(x=2, samples=True, **LOOSE),
    "merged": lambda spool: spool.chunk(x=None, conflict="keep_first"),
    "joined": lambda spool: spool.concatenate(x=None),
    "filled": lambda spool: spool.fill_gaps("x", conflict="keep_first"),
    "summed": lambda spool: (spool + spool[:1]).chunk(x=2, **LOOSE),
}


def _stated(spool):
    """The contents, without the paths that name a plan by chance."""
    return spool.get_contents().drop(columns="source_path")


@pytest.fixture(scope="module")
def windows():
    """Windows of three patches of ten samples each, in metres."""
    patches = []
    for start in (0.0, 10.0, 20.0):
        x = dasrust.get_coord(data=start + np.arange(10), units="m")
        coords = {"x": x, "rank": ("x", 2 * (start + np.arange(10)))}
        patches.append(dasrust.Patch(np.arange(10) + start, coords, ("x",)))
    return dasrust.spool(patches).chunk(x=4, keep_partial=True)


class TestPlansAfterAPickle:
    """A spool plans after a pickle as it does without one."""

    @pytest.mark.parametrize("plan", PLANS)
    @pytest.mark.parametrize("selection", SELECTIONS)
    def test_windows_of_a_selection(self, windows, selection, plan):
        """What is planned over it holds the same samples and states them alike."""
        selected = SELECTIONS[selection](windows)
        once = pickle.loads(pickle.dumps(selected))
        twice = pickle.loads(pickle.dumps(once))
        want = PLANS[plan](selected)
        for spool in (once, twice):
            assert spool == selected
            found = PLANS[plan](spool)
            assert len(found) == len(want)
            for one, other in zip(found, want, strict=True):
                np.testing.assert_array_equal(one.data, other.data)
            assert _stated(found).equals(_stated(want))

    def test_as_dascore(self):
        """The windows of windows a range cut are dascore's."""
        found = []
        for dc in (dascore, dasrust):
            spool = dc.spool(_patches(dc)[:1]).chunk(x=4, keep_partial=True)
            spool = pickle.loads(pickle.dumps(spool.select(x=(1, None))))
            again = spool.chunk(x=2, keep_partial=True)
            found.append([p.data.tolist() for p in again])
        assert found[0] == found[1] == [[1, 2], [3, 4], [5, 6], [7, 8], [9]]

    def test_beside_labels_in_no_step(self):
        """What a coordinate holds in windows is stated, after a pickle too."""
        found = []
        for dc in (dascore, dasrust):
            patches = []
            for x in ([0.0, 1.0, 1.5, 2.0], np.arange(9.0, 18.0)):
                coords = {"x": np.array(x), "rank": ("x", 2.0 * np.arange(len(x)))}
                patches.append(dc.Patch(np.arange(len(x)), coords, ("x",)))
            spool = dc.spool(patches).chunk(x=2.5, keep_partial=True)
            spool = pickle.loads(pickle.dumps(spool.select(x=(13.7, 15.3))))
            contents = spool.chunk(x=3, keep_partial=True).get_contents()
            found.append(contents[["rank_min", "rank_max"]].to_numpy().tolist())
        assert found[0] == found[1] == [[10.0, 12.0]]

    def test_beside_labels_a_merge_moved(self):
        """A label keeps its place, though the output beside it is left out."""
        start = np.datetime64("2024-01-01", "ns")
        time = start + np.round(np.arange(31, 40) * 1e9 / 4096).astype("m8[ns]")
        step = np.timedelta64(244_141, "ns")
        patches = [
            dasrust.Patch(np.arange(a, b), {"time": time[a:b]}, ("time",))
            for a, b in ((0, 4), (4, 9))
        ]
        spool = dasrust.spool(patches).chunk(time=4 * step, overlap=step, **LOOSE)
        spool = spool.select(time=(time[5] - step // 3, time[5] + step // 3))
        (label,) = spool[0].get_array("time")
        for held in (spool, pickle.loads(pickle.dumps(spool))):
            (patch,) = held.chunk(time=2, samples=True, keep_partial=True)
            assert patch.data.tolist() == [5]
            assert patch.get_array("time").tolist() == [label.astype(int)]


def _with_a_hole(count):
    """Eight labels from 0 to 13, the first `count` before a hole."""
    runs = ((0.0, count), (6.0 + count, 8 - count))
    coords = [dasrust.get_coord(start=x, step=1.0, shape=(n,)) for x, n in runs]
    return dasrust.core.concat_coords(*coords)


class TestWhatAPickleHolds:
    """A pickle holds each row's own labels, and is refused when damaged."""

    @pytest.fixture()
    def one_run(self):
        """An index that stores the runs of no coordinate of several."""
        with dasrust.config_context(max_index_runs=1):
            yield

    def _restored(self, spool):
        """The spool out of a pickle, stating and loading what it did."""
        out = pickle.loads(pickle.dumps(spool))
        assert out.get_contents().equals(spool.get_contents())
        assert [p.data.tolist() for p in out] == [p.data.tolist() for p in spool]
        return out

    @pytest.mark.usefixtures("one_run")
    def test_two_coordinates_of_equal_ends(self, tmp_path):
        """Coordinates cut to equal ends keep holes of their own."""
        coords = {"x": _with_a_hole(4), "y": np.arange(4.0), "z": _with_a_hole(6)}
        data = np.arange(256.0).reshape(8, 4, 8)
        patch = dasrust.Patch(data, coords, ("x", "y", "z"))
        dasrust.write(patch, tmp_path / "a.h5", "dasdae")
        spool = dasrust.spool(tmp_path).update().select(x=(1, 13), z=(1, 13))
        spool = spool.chunk(y=4).select(x=(10, 11), z=(4, 5))
        assert [p.shape for p in self._restored(spool)] == [(2, 4, 2)]

    @pytest.mark.usefixtures("one_run")
    def test_two_files_of_equal_ends(self, tmp_path):
        """Files cut to equal ends keep holes of their own."""
        for i, count in enumerate((4, 6)):
            coords = {"x": _with_a_hole(count), "y": np.arange(4.0) + 10 * i}
            patch = dasrust.Patch(np.arange(32.0).reshape(8, 4), coords, ("x", "y"))
            dasrust.write(patch, tmp_path / f"{i}.h5", "dasdae")
        spool = dasrust.spool(tmp_path).update().select(x=(1, 13))
        spool = self._restored(spool.chunk(y=4).select(x=(4, 12)))
        assert spool.get_contents()["x_min"].tolist() == [10.0, 4.0]
        # between the runs of the first file, in a run of the second
        assert [p.shape for p in spool.select(x=(4.5, 5.5))] == [(1, 4)]

    @pytest.mark.usefixtures("one_run")
    def test_a_file_missing_before_its_runs_are_read(self, tmp_path):
        """A row whose file is missing takes no runs of another's."""
        for i in range(2):
            patch = dasrust.Patch(np.arange(8.0), {"x": _with_a_hole(4)}, ("x",))
            dasrust.write(patch, tmp_path / f"{i}.h5", "dasdae")
        spool = dasrust.spool(tmp_path).update()
        (tmp_path / "0.h5").rename(tmp_path / "0.moved")
        # in the hole: the file that is there tells so, the other cannot
        spool = spool.select(x=(5, 7))
        out = pickle.loads(pickle.dumps(spool))
        assert len(spool) == 1
        assert out.get_contents().equals(spool.get_contents())

    @pytest.mark.parametrize("other", [b"<\xc3\xa9xxxxxxxxxxx", b"datetime64[ms]"])
    def test_a_damaged_duration(self, other):
        """A type that is none, or a date, is refused, without a panic."""
        x = np.arange(10) * np.timedelta64(1, "s")
        spool = dasrust.spool(dasrust.Patch(np.arange(10.0), {"x": x}, ("x",)))
        spool = spool.select(x=(np.timedelta64(2, "s"), None), relative=True)
        damaged = pickle.dumps(spool).replace(b"timedelta64[s]", other)
        with pytest.raises(ValueError, match="no pickled spool"):
            pickle.loads(damaged)

    @pytest.mark.parametrize("at", [8, 9])
    def test_a_damaged_flag(self, at):
        """A flag that is neither 0 nor 1 is refused, not read as false."""
        spool = dasrust.spool(_patches(dasrust)).select(x=(2, None), relative=True)
        log = spool.__reduce__()[1][-1]
        damaged = log[:at] + b"\x02" + log[at + 1 :]
        with pytest.raises(ValueError, match="no pickled spool"):
            pickle.loads(pickle.dumps(spool).replace(log, damaged))

    def test_a_damaged_bound(self):
        """A bound's flag that is neither 0 nor 1 is not read as no bound."""
        spool = dasrust.spool(_patches(dasrust)).select(x=(1, None), samples=True)
        log = spool.__reduce__()[1][-1]
        damaged = log[:28] + b"\x02" + log[29:]
        with pytest.raises(ValueError, match="no pickled spool"):
            pickle.loads(pickle.dumps(spool).replace(log, damaged))
