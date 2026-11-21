"""The deliberate differences of lazy arrays from dascore, in docs/deviations.md."""

import os
import pickle

import dascore
import numpy as np
import pytest
from dascore.core.source import ArraySource
from dascore.exceptions import PatchError
from dascore.lazy.array import LazyArray as DascoreLazyArray
from dascore.lazy.recipe import Recipe

from daso3.lazy.array import LazyArray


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
