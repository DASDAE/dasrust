"""Fills: memory, constants and stored arrays written into one buffer."""

import contextlib
import contextvars
import os
import threading
import time

import dascore
import h5py
import numpy as np
import pytest
from dascore.exceptions import PatchError
from dascore.extensions import ArraySource, Recipe
from dascore.extensions import LazyArray as DascoreLazyArray

import dasrust
from boundary import both
from dasrust.lazy.array import LazyArray

# dascore's lazy array is private since its API freeze: each library's class.
LAZY = {dascore: DascoreLazyArray, dasrust: LazyArray}


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """A DASDAE file of dascore's example patch, and the patch read from it."""
    path = tmp_path_factory.mktemp("fill") / "example.h5"
    dascore.write(dascore.get_example_patch(), path, "DASDAE")
    return path, dascore.read(path)[0]


def _base():
    """An array whose every sample says where it is."""
    return np.arange(5 * 6 * 4, dtype=np.int32).reshape(5, 6, 4)


class TestMemory:
    """Arrays in memory are read in place through their strides."""

    @pytest.mark.parametrize(
        "view",
        [
            lambda a: a,
            lambda a: a[::2, 1:, ::-1],
            lambda a: a.transpose(2, 0, 1),
            lambda a: a[:, ::-2].T,
            lambda a: a[1, :, 2],
            lambda a: a[2, 3, 1, ...],
            lambda a: a[:0],
            lambda a: a.astype(">f8")[:, ::3],
            lambda a: (a + 1j * a).astype(np.complex64)[::2],
        ],
        ids=[
            "whole",
            "stepped",
            "transposed",
            "reversed",
            "line",
            "scalar",
            "empty",
            "big-endian",
            "complex",
        ],
    )
    def test_fills_as_numpy_copies(self, view):
        """The filled array equals the view, dtype and byte order kept."""
        array = view(_base())
        out = np.asarray(LazyArray(array))
        assert out.dtype == array.dtype and out.shape == array.shape
        assert out.tobytes() == np.ascontiguousarray(array).tobytes()
        assert not out.flags.writeable and out.flags.c_contiguous

    def test_object_arrays_are_refused(self):
        """An array of objects has no samples to fill."""
        with pytest.raises(TypeError, match="objects"):
            LazyArray(np.array([object()]))


def _recipe(dc, sources, **kwargs):
    """The library's lazy array of dascore's recipe of sources."""
    return LAZY[dc](Recipe.from_sources(sources, **kwargs))


class TestConstants:
    """Constants fill in the engine where it converts exactly, else in numpy."""

    @pytest.mark.parametrize(
        "sources, kwargs",
        [
            ([ArraySource.full((2, 3), 1, "i2"), ArraySource.full((2, 3), 0.5)], {}),
            ([ArraySource.full((3,), np.nan), ArraySource.full((2,), -0.0)], {}),
            ([ArraySource.full((4,), 0.1, "f8")], {"dtype": "f4"}),
            ([ArraySource.full((4,), 0.1, "f8")], {"cast_via": ["f4"]}),
            ([ArraySource.full((2,), True), ArraySource.full((2,), 3, "u1")], {}),
            ([ArraySource.full((3,), np.nan)], {"dtype": "i8"}),
            ([ArraySource.full((3,), 2.5)], {"dtype": "?"}),
            ([ArraySource.full((2, 2), 7, ">i4")], {}),
        ],
        ids=[
            "promoted",
            "nan",
            "narrowed",
            "via",
            "bool",
            "nan-to-int",
            "to-bool",
            "big-endian",
        ],
    )
    def test_fills_as_dascore_loads(self, sources, kwargs):
        """Values, dtype and numpy's cast warnings are dascore's."""
        both(lambda dc: np.asarray(_recipe(dc, sources, **kwargs)))


class TestStored:
    """
    Stored arrays are read through dascore's readers on the calling thread,
    with native readers off.
    """

    def test_window_of_a_file(self, stored):
        """A window of a DASDAE file reads as dascore reads it."""
        _, patch = stored
        source = patch._source

        def window(dc):
            recipe = Recipe.from_source(source)[10:50, 5:]
            return np.asarray(LAZY[dc](recipe))

        assert np.array_equal(both(window).value, patch.data[10:50, 5:])

    def test_read_on_the_calling_thread_in_its_context(self, stored, monkeypatch):
        """The reader runs on the caller's thread and sees its context."""
        _, patch = stored
        seen = []
        marker = contextvars.ContextVar("marker", default=None)
        original = dascore.io.core._open_array_reader

        def spy(source, *args, **kwargs):
            seen.append((threading.get_ident(), marker.get()))
            return original(source, *args, **kwargs)

        monkeypatch.setattr(dascore.io.core, "_open_array_reader", spy)
        marker.set("caller")
        with dasrust.native_readers(False):
            np.asarray(LazyArray(patch._source))
        assert seen == [(threading.get_ident(), "caller")]

    def test_one_resource_is_opened_once(self, stored, monkeypatch):
        """Members of one file share one reader; abutting windows read once."""
        _, patch = stored
        recipe = Recipe.from_sources(
            [patch._source[:100], patch._source[100:], patch._source[:50]], axis=0
        )
        opened = []
        original = dascore.io.core._open_array_reader

        def spy(source, *args, **kwargs):
            opened.append(source.windows)
            return original(source, *args, **kwargs)

        monkeypatch.setattr(dascore.io.core, "_open_array_reader", spy)
        before = dasrust._engine.lazy_reads()
        with dasrust.native_readers(False):
            out = np.asarray(LazyArray(recipe))
        assert np.array_equal(out, np.concatenate([patch.data, patch.data[:50]]))
        assert len(opened) == 1
        assert dasrust._engine.lazy_reads() - before == 2

    def test_reader_errors_propagate(self, tmp_path):
        """A file the reader cannot open fails as dascore's read fails."""
        source = ArraySource(
            path=str(tmp_path / "gone.h5"), format="DASDAE", version="2", key="x"
        ).describe((3,), "f8")
        out = both(lambda dc: np.asarray(LAZY[dc](source)))
        assert out.error is not None


class TestOffsets:
    """A source recording where its bytes lie is read by plain reads."""

    @pytest.fixture()
    def prodml(self, tmp_path):
        """A PRODML file of the example patch, and the source scanned from it."""
        path = tmp_path / "example.h5"
        patch = dascore.get_example_patch()
        dascore.write(patch, path, "PRODML")
        (meta,) = dascore.scan_payloads(path, progress=None)
        return path, meta._source, patch.data

    def test_read_without_a_parse(self, prodml):
        """
        With its HDF5 signature gone and its stat kept, the file's array
        still reads natively, by its offsets alone, as dascore reads it.
        """
        path, source, data = prodml
        assert source.offsets
        stat = os.stat(path)
        with open(path, "r+b") as handle:
            handle.write(bytes(8))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        recipe = Recipe.from_source(source)[10:50, 5:]
        before = dasrust._engine.native_counts()[1]
        out = both(lambda dc: np.asarray(LAZY[dc](recipe)))
        assert dasrust._engine.native_counts()[1] > before
        assert np.array_equal(out.value, data[10:50, 5:])

    def test_offsets_past_the_file_read_by_the_parse(self, prodml):
        """Offsets the file does not reach: read natively, by the parse."""
        path, source, data = prodml
        fields = {**source.to_dict(), "dtype": source.dtype}
        moved = ArraySource(**fields | {"offsets": (os.stat(path).st_size,)})
        recipe = Recipe.from_source(moved)[10:50]
        before = dasrust._engine.native_counts()[1]
        out = both(lambda dc: np.asarray(LAZY[dc](recipe)))
        assert dasrust._engine.native_counts()[1] > before
        assert np.array_equal(out.value, data[10:50])

    @pytest.fixture()
    def dasdae_row(self, tmp_path):
        """A spool's patch of a DASDAE file, its data not read yet."""
        path = tmp_path / "data" / "example.h5"
        path.parent.mkdir()
        dascore.write(dascore.get_example_patch(), path, "DASDAE")
        return path, dasrust.spool(path.parent)[0]

    def test_dasdae_row_read_natively(self, dasdae_row):
        """
        A spool row of a DASDAE file reads its data natively, by the offsets
        its source states, as dascore's DASDAE reader states them.
        """
        path, patch = dasdae_row
        assert patch._source.offsets == dascore.read(path)[0]._source.offsets != ()
        before = dasrust._engine.native_counts()[1]
        assert np.array_equal(np.asarray(patch.data), dascore.read(path)[0].data)
        assert dasrust._engine.native_counts()[1] > before

    def test_dasdae_file_edited_in_place_reads_as_it_is(self, dasdae_row):
        """
        A DASDAE file whose data were written again in place, its stat put
        back, is read as it is now, as dascore reads it.
        """
        path, patch = dasdae_row
        stat = os.stat(path)
        with h5py.File(path, "r+") as h5:
            (group,) = h5["waveforms"].values()
            group["data"][...] = group["data"][...] * 2 + 1
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert os.stat(path).st_size == stat.st_size
        assert np.array_equal(np.asarray(patch.data), dascore.read(path)[0].data)

    def test_rewritten_dasdae_file_is_refused(self, dasdae_row):
        """
        A DASDAE file rewritten after its row was read is not read by the
        offsets found before: the read is refused, as for any source stating
        its file's stat (docs/deviations.md).
        """
        path, patch = dasdae_row
        new = dascore.get_example_patch()
        new = new.new(data=new.data * 2 + 1)
        path.unlink()
        dascore.write(new, path, "DASDAE")
        with pytest.raises(PatchError, match="changed after the patch was read"):
            np.asarray(patch.data)


class TestJudgedFormats:
    """A fill judges the readers of the formats its window's members read."""

    def test_a_window_judges_its_own_members(self, tmp_path, monkeypatch):
        """
        Of a DASDAE and a PRODML member, a window of the first asks for
        DASDAE's reader alone.
        """
        patch = dascore.get_example_patch()
        sources = []
        for name in ("DASDAE", "PRODML"):
            path = tmp_path / f"{name}.h5"
            dascore.write(patch, path, name)
            (meta,) = dascore.scan_payloads(path, progress=None)
            sources.append(meta._source)
        recipe = Recipe.from_sources(sources, axis=0)
        manager = dascore.io.core.FiberIO.manager
        asked, original = [], manager.get_fiberio

        def spy(*args, **kwargs):
            asked.append(kwargs.get("format"))
            return original(*args, **kwargs)

        monkeypatch.setattr(manager, "get_fiberio", spy)
        out = np.asarray(LazyArray(recipe)[: patch.shape[0]])
        assert np.array_equal(out, patch.data)
        assert {x.upper() for x in asked} == {"DASDAE"}


class TestHeldFiles:
    """A fill holds some files open at once, and opens again one it let go."""

    def test_more_files_than_are_held(self, tmp_path):
        """
        70 files' sources stating no offsets, the first read again last:
        each reads natively, the first twice, as dascore reads them.
        """
        # large enough for the fill to run on the pool
        patch = dascore.get_example_patch("random_das", shape=(10, 2000))
        sources, arrays = [], []
        for i in range(70):
            path = tmp_path / f"f{i}.h5"
            dascore.write(patch.new(data=patch.data + i), path, "DASDAE")
            (meta,) = dascore.scan_payloads(path, progress=None)
            sources.append(meta._source)
            arrays.append(patch.data + i)
        recipe = Recipe.from_sources([*sources, sources[0]], axis=1)
        before = dasrust._engine.native_counts()[1]
        out = np.asarray(LazyArray(recipe))
        assert np.array_equal(out, np.concatenate([*arrays, arrays[0]], axis=1))
        assert dasrust._engine.native_counts()[1] - before == 71


class TestDetached:
    """A fill lets other Python threads run."""

    def test_large_fill_frees_the_interpreter(self):
        """Python runs in another thread while 4 * 10^7 strided samples copy:
        in the middle third of one of the fills, each a few milliseconds. The
        fill may keep every core busy, so the thread can go without one
        through several of them.
        """
        base = np.ones((2, 4 * 10**7), dtype=np.float32)[:, ::2]
        ticks, done = [], threading.Event()

        def tick():
            while not done.is_set():
                ticks.append(time.perf_counter())
                time.sleep(0.001)

        ticker = threading.Thread(target=tick)
        ticker.start()
        time.sleep(0.01)
        for _ in range(100):
            start = time.perf_counter()
            np.asarray(LazyArray(base))
            third = (time.perf_counter() - start) / 3
            ran = any(start + third < t < start + 2 * third for t in list(ticks))
            if ran:
                break
        done.set()
        ticker.join()
        assert ran, "no other thread ran in the middle of 100 fills"


class TestOnce:
    """Concurrent reads of one array fill it once."""

    def test_threads_share_one_fill(self, stored):
        """Eight threads asking at once see one read and one array."""
        _, patch = stored
        array = LazyArray(patch._source)
        before = dasrust._engine.lazy_reads()
        results = []
        threads = [
            threading.Thread(target=lambda: results.append(np.asarray(array)))
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert dasrust._engine.lazy_reads() - before == 1
        assert all(x is results[0] for x in results)


def test_stat_unchanged_reads(stored):
    """A source whose file is what its stat says reads as usual."""
    path, patch = stored
    stat = os.stat(path)
    source = ArraySource(
        **{
            **patch._source.to_dict(),
            "dtype": patch.dtype,
            "mtime_ns": stat.st_mtime_ns,
            "size_bytes": stat.st_size,
        }
    )
    assert np.array_equal(np.asarray(LazyArray(source)), patch.data)


def _loading(monkeypatch, give):
    """Each array dascore's loaders read handed back as `give(array)`."""
    original = dascore.io.core._open_array_reader

    @contextlib.contextmanager
    def opened(source, *args, **kwargs):
        with original(source, *args, **kwargs) as load:
            yield lambda s: give(load(s))

    monkeypatch.setattr(dascore.io.core, "_open_array_reader", opened)


class TestHeldArrays:
    """An array dascore's reader hands back is the loaded data only where
    nothing else holds it; else the data are a copy, as before.
    """

    def test_a_memory_map_is_copied(self, stored, tmp_path, monkeypatch):
        """A later write to a mapped file does not reach loaded data."""
        path, patch = stored
        mapped = tmp_path / "mapped.raw"

        def mapping(array):
            array.tofile(mapped)
            return np.memmap(mapped, array.dtype, "r", shape=array.shape)

        _loading(monkeypatch, mapping)
        with dasrust.native_readers(False):
            data = np.asarray(dasrust.spool(path)[0].data)
        (patch.data + 1).astype(patch.data.dtype).tofile(mapped)
        assert np.array_equal(data, patch.data)

    def test_a_kept_buffer_is_copied(self, stored, monkeypatch):
        """Loads through a reader reusing one buffer keep their values, and
        the reader can write its buffer again.
        """
        path, patch = stored
        kept = []

        def keeping(array):
            if not kept:
                kept.append(np.empty_like(array))
            kept[0][...] = array
            return kept[0]

        _loading(monkeypatch, keeping)
        with dasrust.native_readers(False):
            first = np.asarray(dasrust.spool(path)[0].data)
            kept[0][...] = 0
            second = np.asarray(dasrust.spool(path)[0].data)
        assert np.array_equal(first, patch.data)
        assert np.array_equal(second, patch.data)
