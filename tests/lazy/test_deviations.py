"""The deliberate differences of lazy arrays from dascore, in docs/deviations.md."""

import os
import pickle

import dascore
import numpy as np
import pytest
from dascore.backends import LazyBackend, reading_onto
from dascore.core.source import ArraySource
from dascore.exceptions import PatchError
from dascore.lazy.array import LazyArray as DascoreLazyArray
from dascore.lazy.recipe import Recipe

import daso3
from boundary import both
from daso3.lazy.array import LazyArray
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
        """The new contents for dascore; a PatchError for daso3."""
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
        """A TypeError from dascore's; daso3's carries its array across."""
        recipe = Recipe.from_source(ArraySource.full((4, 3), 2.0))
        with pytest.raises(TypeError):
            pickle.dumps(DascoreLazyArray(recipe))
        back = pickle.loads(pickle.dumps(LazyArray(recipe)))
        assert np.array_equal(np.asarray(back), np.full((4, 3), 2.0))


class TestRowsReadLazily:
    """A spool's rows read their data lazily."""

    def test_unshaped_data_raise_when_read(self, tmp_path):
        """A file whose coordinates do not shape its data: dascore's spool
        raises as it hands out the row, daso3's as its data are read, as
        dascore's does when it reads lazily.
        """
        path = edited(
            tmp_path, "h5_simple_2.h5", set_attr("/", "dims", "time,distance")
        )
        with pytest.raises(dascore.exceptions.InvalidFiberIOError):
            list(dascore.spool(path))
        (patch,) = list(daso3.spool(path))

        def data(dc):
            with reading_onto(LazyBackend()):
                (patch,) = list(dc.spool(path))
            return np.asarray(patch.data)

        both(data)
        with pytest.raises(dascore.exceptions.InvalidFiberIOError):
            np.asarray(patch.data)


class TestZeroWidthText:
    """A recipe of a text dtype of no width."""

    def test_reads_as_numpy_allocates_it(self):
        """daso3 reads the array numpy allocates; dascore refuses it."""
        recipe = Recipe.from_sources([ArraySource.full((3,), 12)], dtype="U0")
        with pytest.raises(PatchError, match="dtype <U1 where the stored one"):
            np.asarray(DascoreLazyArray(recipe))
        out = np.asarray(LazyArray(recipe))
        assert out.dtype == np.dtype("U1") and out.tolist() == ["1"] * 3
