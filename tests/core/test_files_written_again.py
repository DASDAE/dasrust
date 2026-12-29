"""Samples keep their own labels where a planned spool's file is written again."""

import pickle

import numpy as np
import pytest

import dasrust

DAY, SECOND = np.datetime64("2024-01-01", "ns"), np.timedelta64(1, "s")


def _write(folder, num, seconds):
    """A file whose samples are their times in seconds, which `clock` states too."""
    seconds = np.asarray(seconds)
    coords = {
        "distance": [0.0, 1.0],
        "time": DAY + seconds * SECOND,
        "clock": ("time", seconds * 1.0),
    }
    path = folder / f"{num}.h5"
    path.unlink(missing_ok=True)
    data = np.stack([seconds, seconds]) * 1.0
    dasrust.write(dasrust.Patch(data, coords, ("distance", "time")), path, "dasdae")


def _seconds(spool):
    """The distinct seconds patches state, which samples and `clock` agree with."""
    out = []
    for patch in spool:
        seconds = (patch.get_array("time") - DAY) / SECOND
        axis = patch.dims.index("time")
        for row in np.moveaxis(patch.data, axis, -1).reshape(-1, len(seconds)):
            assert row.tolist() == seconds.tolist()
        if "clock" in patch.coords.coord_map:
            assert patch.get_array("clock").tolist() == seconds.tolist()
        if seconds.tolist() not in out:
            out.append(seconds.tolist())
    return out


FIRST = {
    "chunk": lambda spool: spool.chunk(distance=1),
    "concatenate": lambda spool: spool.concatenate(distance=1),
    "snap": lambda spool: spool.snap_coords("time").chunk(distance=1),
    "sum": lambda spool: spool[:2].chunk(distance=1) + spool[2:].chunk(distance=1),
    "ranges": lambda spool: spool[:2].select(distance=(0, 1)) + spool[2:],
}


class TestFilesWrittenAgain:
    """A plan of a plan labels a file's samples by the times it holds now."""

    @pytest.fixture()
    def folder(self, tmp_path):
        """Three files of ten seconds each, one after another."""
        for num in range(3):
            _write(tmp_path, num, np.arange(10) + 10 * num)
        return tmp_path

    @pytest.mark.parametrize("first", FIRST)
    @pytest.mark.parametrize("when", ["before", "after", "updated", "pickled"])
    def test_later_times(self, folder, first, when):
        """A file moved past the others, under a plan or before it is made."""
        spool = dasrust.spool(folder).update()

        def plan(spool):
            return FIRST[first](spool).chunk(time=None)

        planned = plan(spool)
        if when == "pickled":
            planned = pickle.loads(pickle.dumps(planned))
        _write(folder, 0, np.arange(30, 40))
        if when == "updated":
            dasrust.spool(folder).update()
        out = plan(spool) if when == "after" else planned
        assert _seconds(out) == [list(range(10, 40))]

    def test_overlapping_times(self, folder):
        """A file moved over the next one keeps its own times."""
        spool = dasrust.spool(folder).update().chunk(distance=1).chunk(time=None)
        _write(folder, 1, np.arange(17, 27))
        (seconds,) = _seconds(spool)
        assert sorted(seconds) == sorted([*range(10), *range(17, 27), *range(20, 30)])

    def test_times_in_turn(self, folder):
        """Files whose times come in turn keep each sample at its own."""
        spool = dasrust.spool(folder).update().chunk(distance=1).chunk(time=None)
        _write(folder, 1, np.arange(40, 60, 2))
        _write(folder, 2, np.arange(39, 59, 2))
        (seconds,) = _seconds(spool)
        assert sorted(seconds) == [*range(10), *range(39, 59)]

    def test_falling_times(self, folder):
        """A file whose times fall moves past the others."""
        for num in range(3):
            _write(folder, num, np.arange(10)[::-1] + 10 * num)
        spool = dasrust.spool(folder).update().chunk(distance=1).chunk(time=None)
        _write(folder, 0, np.arange(10)[::-1] + 30)
        assert _seconds(spool) == [list(range(10, 40))[::-1]]

    @pytest.mark.parametrize("nested", [False, True])
    def test_lone_samples(self, folder, nested):
        """Files of a sample each change places in a window of the two."""
        _write(folder, 1, [10])
        _write(folder, 2, [11])
        spool = dasrust.spool(folder).update()
        spool = spool.chunk(distance=1) if nested else spool
        spool = spool.chunk(time=2 * SECOND, conflict="drop")
        assert _seconds(spool)[-1] == [10.0, 11.0]
        _write(folder, 1, [11])
        _write(folder, 2, [10])
        assert _seconds(spool)[-1] == [10.0, 11.0]
