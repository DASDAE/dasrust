"""
A merge of indexed files whose lazy data keep only their index rows: read
through the index when filled, after the spool is gone, and refused where
an update since took a row away.
"""

import gc
import os
import pickle
from pathlib import Path

import dascore
import numpy as np
import pytest
from dascore.exceptions import PatchError
from dascore.extensions import LazyBackend, Recipe, reading_onto
from dascore.warnings import DASCoreWarning

import dasrust
from boundary import both
from dasrust.lazy.array import LazyArray

STEP = np.timedelta64(10, "ms")
START = np.datetime64("2024-01-01T00:00:00", "ns")
COUNT = 40


def _patch(k: int, scale: int = 1) -> dascore.Patch:
    """The k-th of consecutive patches along time, 3 by 20."""
    time = START + np.arange(20) * STEP + k * 20 * STEP
    data = (np.arange(60, dtype=np.float32).reshape(3, 20) + 100 * k) * scale
    return dascore.Patch(
        data=data,
        coords={"distance": np.arange(3.0), "time": time},
        dims=("distance", "time"),
        attrs={"station": "S1"},
    )


def _write(folder: Path, k: int, scale: int = 1) -> Path:
    path = folder / f"p{k:03d}.h5"
    dascore.write(_patch(k, scale), path, "DASDAE")
    return path


@pytest.fixture()
def folder(tmp_path):
    """COUNT consecutive DASDAE files, indexed."""
    for k in range(COUNT):
        _write(tmp_path, k)
    dasrust.spool(tmp_path).update(progress=None)
    return tmp_path


def _merged(folder):
    """The folder's files merged into one patch, unread."""
    spool = dasrust.spool(folder).update(progress=None).set_backend(None)
    (patch,) = spool.chunk(time=None)
    return patch


def _expected():
    return np.concatenate([_patch(k).data for k in range(COUNT)], axis=1)


class TestRowsKept:
    """A merge's members keep their index rows and nothing else."""

    def test_reads_the_files(self, folder):
        """Every sample, and a window of a few members, as written."""
        patch = _merged(folder)
        assert isinstance(patch._data, LazyArray)
        assert np.array_equal(
            patch.select(time=(START, START + 30 * STEP)).data, _expected()[:, :31]
        )
        assert np.array_equal(patch.data, _expected())

    def test_holds_less_than_its_sources(self, folder):
        """Rows held, a few bytes a member, below its sources' columns."""
        patch = _merged(folder)
        rows = dasrust._engine.lazy_held(patch._data)
        sources = [dascore.read(p)[0]._source for p in sorted(folder.glob("*.h5"))]
        laid = LazyArray(Recipe.from_sources(sources, axis=1))
        assert rows < dasrust._engine.lazy_held(laid) / 2

    def test_outlives_its_spool(self, folder):
        """The index the rows are in stays open for the array."""
        data = _merged(folder)._data
        gc.collect()
        assert np.array_equal(np.asarray(data), _expected())

    def test_pickles_as_its_array(self, folder):
        """Pickled, the array carries the samples it read."""
        data = _merged(folder)._data
        back = pickle.loads(pickle.dumps(data))
        assert np.array_equal(np.asarray(back), _expected())

    def test_joins_with_arrays_in_memory(self, folder):
        """Rows and memory joined lazily, read as numpy joins them."""
        data = _merged(folder)._data
        ones = LazyArray(np.ones((3, 7), np.float32))
        joined = dasrust._engine.lazy_concat([ones, data[:, 5:300], ones], 1)
        ours = np.asarray(joined)
        ones = np.ones((3, 7), np.float32)
        assert np.array_equal(
            ours, np.concatenate([ones, _expected()[:, 5:300], ones], 1)
        )


class TestPieces:
    """A piece of one file's patch on dascore's lazy backend."""

    @pytest.mark.parametrize(
        "piece",
        [
            lambda s: s.chunk(time=0.05)[1],
            lambda s: s.cut(distance=[[0, 1]])[0],
            lambda s: s.select(time=(3, None), samples=True).chunk(time=0.05)[1],
        ],
    )
    def test_steps_pending(self, tmp_path, piece):
        """It has the steps pending that dascore's has, and its samples."""
        _write(tmp_path, 0)

        def made(dc):
            spool = dc.spool(tmp_path).update(progress=None).set_backend("lazy")
            patch = piece(spool)
            return len(patch.data.chain), patch.load()

        both(made)


class TestRowsChanged:
    """Rows an update took away refuse the read; files read as they are."""

    def test_a_removed_file(self, folder):
        """A file removed and the index updated: its row is gone."""
        patch = _merged(folder)
        (folder / "p007.h5").unlink()
        dasrust.spool(folder).update(progress=None)
        with pytest.raises(PatchError, match="no longer holds row"):
            np.asarray(patch.data)
        # members the update left read still
        window = patch.select(time=(START, START + 60 * STEP))
        assert np.array_equal(window.data, _expected()[:, :61])

    def test_a_file_indexed_again(self, folder):
        """A file rewritten and indexed again is a new row."""
        patch = _merged(folder)
        with pytest.warns(DASCoreWarning, match="Replaced another patch"):
            path = _write(folder, 3, scale=2)
        later = os.stat(path).st_mtime_ns + 10**9
        os.utime(path, ns=(later, later))
        dasrust.spool(folder).update(progress=None)
        with pytest.raises(PatchError, match="no longer holds row"):
            np.asarray(patch.data)

    def test_a_moved_file_reads_where_it_is_now(self, folder):
        """A file an update records as moved keeps its row, at its new path."""
        patch = _merged(folder)
        (folder / "p007.h5").rename(folder / "moved.h5")
        dasrust.spool(folder).update(progress=None)
        assert np.array_equal(patch.data, _expected())

    def test_a_file_rewritten_alike_is_refused(self, tmp_path):
        """
        Rewritten after the merge was made, the index not updated: dascore's
        lazy merge reads the new samples under the old labels.
        """

        def rewritten(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            for k in range(COUNT):
                _write(folder, k)
            spool = dc.spool(folder).update(progress=None)
            with reading_onto(LazyBackend()):
                (patch,) = spool.chunk(time=None)
            with pytest.warns(DASCoreWarning, match="Replaced another patch"):
                path = _write(folder, 5, scale=3)
            later = os.stat(path).st_mtime_ns + 10**9
            os.utime(path, ns=(later, later))
            return np.asarray(patch.data)

        assert not np.array_equal(rewritten(dascore), _expected())
        with pytest.raises(PatchError, match="changed after the patch was read"):
            rewritten(dasrust)
