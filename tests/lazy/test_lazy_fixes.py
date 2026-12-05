"""
The lazy arrays area review's findings (`.scratch/review-astra-2/lazy.md`,
R3a), each a case that failed before its fix.
"""

import numpy as np
import pytest
from dascore._lazy.array import LazyArray as DascoreLazyArray
from dascore._lazy.recipe import Recipe
from dascore.core.source import ArraySource

from boundary import assert_same, run
from daso3.lazy.array import LazyArray


def _same(ours, theirs):
    """`ours` of daso3's lazy array, `theirs` of dascore's, alike."""
    assert_same(run(theirs), run(ours), provenance=False)


def test_an_incomplete_source_is_refused():
    """A source stating too little to load is dascore's ParameterError."""
    source = ArraySource(path="x", format="X", shape=(2,), dtype=np.dtype("i8"))
    recipe = Recipe.from_source
    _same(lambda: LazyArray(source), lambda: DascoreLazyArray(recipe(source)))


class TestPastAnIndex:
    """A recipe of more samples than an i64 counts them exactly."""

    @pytest.mark.parametrize("dtype", ["u1", "V0"])
    def test_size(self, dtype):
        """The size is the exact count."""
        recipe = Recipe.from_sources([ArraySource.full((2**32, 2**32), 1)], dtype=dtype)
        _same(lambda: LazyArray(recipe).size, lambda: DascoreLazyArray(recipe).size)

    @pytest.mark.parametrize("dtype", ["u1", "V0"])
    def test_load(self, dtype):
        """Loading refuses as dascore refuses."""
        recipe = Recipe.from_sources([ArraySource.full((2**32, 2**32), 1)], dtype=dtype)
        _same(
            lambda: np.asarray(LazyArray(recipe)),
            lambda: np.asarray(DascoreLazyArray(recipe)),
        )


@pytest.mark.parametrize("over", ["raise", "warn"])
def test_a_constant_past_its_float(over):
    """A constant's value cast to its dtype as numpy casts it, errors and all."""
    source = ArraySource(filled=True, value=1e300).describe((2,), "f4")
    recipe = Recipe.from_source(source)

    def read(cls):
        with np.errstate(over=over):
            return np.asarray(cls(recipe))

    _same(lambda: read(LazyArray), lambda: read(DascoreLazyArray))
