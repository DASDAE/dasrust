"""The deliberate differences of lazy arrays from dascore, in docs/deviations.md."""

import os
import pickle

import dascore
import numpy as np
import pytest
from dascore.exceptions import LazyOperationError, PatchError
from dascore.extensions import (
    ArraySource,
    LazyBackend,
    NumpyBackend,
    Recipe,
    reading_onto,
)
from dascore.extensions import LazyArray as DascoreLazyArray
from dascore.utils.downloader import fetch

import dasrust
from boundary import assert_same, both, run
from dasrust.lazy.array import LazyArray
from h5edits import edited, set_attr


@pytest.fixture()
def changed(tmp_path):
    """A source stating its file's stat, and the file rewritten since."""
    path = tmp_path / "example.h5"
    patch = dascore.get_example_patch()
    dascore.write(patch, path, "DASDAE")
    stat = os.stat(path)
    source = dascore.read(path)[0]._source
    fields = {**source.to_dict(), "dtype": source.dtype}
    fields |= {"mtime_ns": stat.st_mtime_ns, "size_bytes": stat.st_size}
    path.unlink()
    dascore.write(patch.update(data=patch.data * 2), path, "DASDAE")
    later = stat.st_mtime_ns + 10**9
    os.utime(path, ns=(later, later))
    return ArraySource(**fields), patch


class TestChangedFile:
    """A lazy array whose file changed after its metadata were read."""

    def test_refused_where_dascore_reads_it_again(self, changed):
        """The new contents for dascore; a PatchError for dasrust."""
        source, patch = changed
        again = np.asarray(DascoreLazyArray(Recipe.from_source(source)))
        assert np.array_equal(again, patch.data * 2)
        with pytest.raises(PatchError, match="changed after the patch was read"):
            np.asarray(LazyArray(source))


class TestCache:
    """A lazy array fills once and answers from its read-only array."""

    def test_filled_array_is_held_read_only(self):
        """Two reads give one array, which cannot be written."""
        lazy = LazyArray(np.arange(6.0))
        first = np.asarray(lazy)
        assert first is np.asarray(lazy)
        assert not first.flags.writeable


class TestPickling:
    """A lazy array pickles as the array it holds."""

    def test_pickles_where_dascore_refuses(self):
        """A TypeError from dascore's; dasrust's carries its array across."""
        recipe = Recipe.from_source(ArraySource.full((4, 3), 2.0))
        with pytest.raises(TypeError):
            pickle.dumps(DascoreLazyArray(recipe))
        back = pickle.loads(pickle.dumps(LazyArray(recipe)))
        assert np.array_equal(np.asarray(back), np.full((4, 3), 2.0))


class TestRowsReadLazily:
    """A spool's rows read their data lazily."""

    def test_unshaped_data_raise_when_read(self, tmp_path):
        """A file whose coordinates do not shape its data: dascore's spool
        raises as it hands out the row, dasrust's as its data are read, as
        dascore's does when it reads lazily.
        """
        path = edited(
            tmp_path, "h5_simple_2.h5", set_attr("/", "dims", "time,distance")
        )
        with pytest.raises(dascore.exceptions.InvalidFiberIOError):
            list(dascore.spool(path))
        (patch,) = list(dasrust.spool(path))

        def data(dc):
            with reading_onto(LazyBackend()):
                (patch,) = list(dc.spool(path))
            return np.asarray(patch.data)

        both(data)
        with pytest.raises(dascore.exceptions.InvalidFiberIOError):
            np.asarray(patch.data)


class TestPendingCount:
    """dasrust's lazy array is described unread without its pending count."""

    def test_described(self, tmp_path):
        """Unread, dasrust's states no count where dascore's states none
        pending, nor after a window it composes, where dascore's states one;
        the rest of the text is dascore's.
        """
        path = tmp_path / "a.h5"
        dascore.write(dascore.get_example_patch(), path, "DASDAE")
        stored = dascore.read(path)[0]

        def shown(dc, take):
            data = Recipe.from_source(stored._source)
            patch = dc.Patch(data=data, coords=stored.coords, attrs=stored.attrs)
            return str(take(patch))

        before = dasrust._engine.lazy_reads()
        for pending, take in (
            ("; 0 operations pending", lambda p: p),
            ("; 1 operation pending", lambda p: p.select(time=(0, 10), samples=True)),
        ):
            ours, theirs = shown(dasrust, take), shown(dascore, take)
            assert "pending" not in ours and pending in theirs
            assert ours == theirs.replace(pending, "")
        assert dasrust._engine.lazy_reads() == before


class TestLazyRechunk:
    """A lazy rechunk's piece of one member states its window as pending."""

    def test_window_pending(self, tmp_path):
        """The piece holds its member's lazy array with the window as one step
        pending, where dascore's holds a recipe of the window with none; their
        values are the same.
        """
        pieces = []
        for dc in (dasrust, dascore):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            dascore.write(dascore.get_example_patch(), folder / "a.h5", "DASDAE")
            spool = dc.spool(folder).update(progress=None).set_backend("lazy")
            pieces.append(spool.chunk(time=1)[1])
        ours, theirs = pieces
        assert len(ours.data.chain) == 1 and len(theirs.data.chain) == 0
        assert "1 operation pending" in str(ours)
        assert "0 operations pending" in str(theirs)
        np.testing.assert_array_equal(ours.load().data, theirs.load().data)


class TestZeroWidthText:
    """A recipe of a text dtype of no width."""

    def test_reads_as_numpy_allocates_it(self):
        """DASRust reads the array numpy allocates; dascore refuses it."""
        recipe = Recipe.from_sources([ArraySource.full((3,), 12)], dtype="U0")
        with pytest.raises(PatchError, match="dtype <U1 where the stored one"):
            np.asarray(DascoreLazyArray(recipe))
        out = np.asarray(LazyArray(recipe))
        assert out.dtype == np.dtype("U1") and out.tolist() == ["1"] * 3


class TestLazyBackend:
    """An existing engine array set to another lazy backend stays the engine's."""

    def test_operations_read_it(self):
        """An operation computing data reads it, giving a patch in memory of
        the backend computed on; dascore's keeps the step lazy, or refuses
        one it cannot run lazily.
        """
        path = fetch("example_dasdae_event_1.h5")
        ours = dasrust.spool(path)[0].set_backend("lazy")
        theirs = dascore.spool(path).set_backend("lazy")[0]
        assert ours.backend == theirs.backend == LazyBackend()
        assert theirs.abs().backend == LazyBackend()
        assert ours.abs().backend == NumpyBackend()
        assert_same(run(lambda: theirs.abs().load()), run(lambda: ours.abs()))
        with pytest.raises(LazyOperationError):
            theirs.mean("time")
        mean = theirs.load().mean("time")
        assert_same(run(lambda: mean), run(lambda: ours.mean("time")))

    def test_stack_reads_it(self):
        """A stack reads its patches, where dascore's refuses to."""
        path = fetch("example_dasdae_event_1.h5")
        ours = dasrust.spool(path)[0].set_backend("lazy")
        theirs = dascore.spool(path).set_backend("lazy")[0]
        with pytest.raises(LazyOperationError, match="stack"):
            dascore.spool([theirs, theirs]).stack()
        loaded = dascore.spool([theirs.load()] * 2).stack()
        assert_same(run(lambda: loaded), run(lambda: dasrust.spool([ours] * 2).stack()))

    def test_fill_reads_it(self, tmp_path):
        """A fill across a gap reads, where dascore's refuses to; one with
        no gap stays lazy in both.
        """
        second = np.timedelta64(1, "s")
        time = np.datetime64("2024-01-01", "ns") + np.arange(10) * second
        spools = []
        for dc in (dasrust, dascore):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            for k, offset in enumerate((0, 20)):
                coords = {"distance": np.arange(3.0), "time": time + offset * second}
                patch = dascore.Patch(
                    data=np.ones((3, 10)), coords=coords, dims=("distance", "time")
                )
                patch.io.write(folder / f"p{k}.h5", "DASDAE")
            spool = dc.spool(folder).update(progress=None)
            if dc is dasrust:
                spool = dc.spool(list(spool))
            spools.append(spool.set_backend("lazy"))
        ours, theirs = spools
        with pytest.raises(LazyOperationError, match="fill cannot stay lazy"):
            list(theirs.fill_gaps(time=None))
        (filled,) = ours.fill_gaps(time=None)
        assert filled.backend == NumpyBackend()
        assert isinstance(filled._data, np.ndarray)
        (loaded,) = theirs.load().fill_gaps(time=None)
        np.testing.assert_array_equal(filled.data, loaded.data)
        early = (time[0], time[5])
        (kept,) = ours.select(time=early).fill_gaps(time=None)
        assert kept.backend == LazyBackend() and isinstance(kept._data, LazyArray)
        (kept,) = theirs.select(time=early).fill_gaps(time=None)
        assert isinstance(kept.data, DascoreLazyArray)

    def test_data_reads_it(self):
        """Its data are the values read, where dascore's are its lazy array."""
        path = fetch("example_dasdae_event_1.h5")
        ours = dasrust.spool(path)[0].set_backend("lazy")
        theirs = dascore.spool(path).set_backend("lazy")[0]
        assert isinstance(ours._data, LazyArray)
        assert isinstance(theirs.data, DascoreLazyArray)
        assert not isinstance(ours.data, LazyArray | DascoreLazyArray)
        np.testing.assert_array_equal(ours.data, theirs.load().data)

    def test_windows_keep_it(self):
        """A window keeps the lazy backend and the engine's array, unread, as
        dascore's lazy window keeps its backend; so does a transpose, which
        dascore's lazy array refuses.
        """
        path = fetch("example_dasdae_event_1.h5")
        ours = dasrust.spool(path)[0].set_backend("lazy")
        theirs = dascore.spool(path).set_backend("lazy")[0]
        before = dasrust._engine.lazy_reads()
        selected = ours.select(time=(0, 10), samples=True)
        transposed = ours.transpose()
        assert dasrust._engine.lazy_reads() == before
        window = theirs.select(time=(0, 10), samples=True)
        assert selected.backend == window.backend == LazyBackend()
        assert transposed.backend == LazyBackend()
        assert isinstance(selected._data, LazyArray)
        assert isinstance(transposed._data, LazyArray)
        np.testing.assert_array_equal(selected.data, window.load().data)
        with pytest.raises(LazyOperationError):
            theirs.transpose()
        np.testing.assert_array_equal(transposed.data, theirs.load().transpose().data)
