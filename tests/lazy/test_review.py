"""The D2b counterpart review's accepted findings, each pinned at the boundary."""

import dascore
import numpy as np
import pytest
from dascore._lazy.recipe import concat
from dascore.extensions import ArraySource, Recipe
from dascore.extensions import LazyArray as DascoreLazyArray
from dasrust._engine import lazy_concat

import dasrust
from boundary import assert_same, both, run
from dasrust.lazy.array import LazyArray

# dascore's lazy array is private since its API freeze: each library's class.
LAZY = {dascore: DascoreLazyArray, dasrust: LazyArray}


def _described(array):
    return array.dtype, array.data_id, np.asarray(array)


class TestSources:
    """Distinct sources stay distinct, whatever their fields hold."""

    def test_fields_do_not_run_together(self):
        """Keys and ids that join alike name two sources, as dascore's do."""
        sources = [
            ArraySource(path="p", format="F", version="1", key=key, origin_id=origin)
            for key, origin in [("a|b", "c"), ("a", "b|c")]
        ]
        recipe = Recipe.from_sources([x.describe((1,), "i8") for x in sources])
        assert LazyArray(recipe).data_id == recipe.data_id


class TestDtypes:
    """Output dtypes as numpy allocates and promotes them."""

    @pytest.mark.parametrize(
        "dtypes",
        [
            ["i2", "u2", "f4"],
            [">i4", ">i4"],
            ["m8[ns]", "?"],
            ["m8[Y]", "m8[D]"],
            ["U3", "i2"],
            ["c8", "c16"],
            ["f2", "f4"],
            ["S3", "S5"],
        ],
    )
    def test_joins_promote_as_numpy(self, dtypes):
        """A join's dtype is np.result_type of its arrays', as dascore's is."""
        recipes = [
            Recipe.from_sources([ArraySource.full((1,), 1)], dtype=x) for x in dtypes
        ]
        expected = run(lambda: _described(DascoreLazyArray(concat(recipes))))
        parts = [LazyArray(x) for x in recipes]
        actual = run(lambda: _described(lazy_concat(parts)))
        assert_same(expected, actual, provenance=False)

    def test_narrowing_keeps_numpy_errstate(self):
        """A float64 to float32 overflow raises where numpy is told to."""
        recipe = Recipe.from_sources([ArraySource.full((2,), 1e300, "f8")], dtype="f4")

        def read(dc):
            with np.errstate(over="raise"):
                return np.asarray(LAZY[dc](recipe))

        assert isinstance(both(read).error, FloatingPointError)

    def test_objects_are_refused(self):
        """A recipe of objects is refused, as an array of them is."""
        recipe = Recipe.from_sources([ArraySource.full((2,), 1)], dtype=object)
        with pytest.raises(TypeError, match="objects"):
            LazyArray(recipe)

    def test_float_values_name_as_python_writes_them(self):
        """A constant whose shortest spelling has 17 digits keeps dascore's id."""
        source = ArraySource.full((2,), 2065594985630696.2)
        recipe = concat([Recipe.from_source(source)] * 2)
        assert LazyArray(recipe).data_id == recipe.data_id


class TestAxes:
    """Axes are integers, as numpy takes them."""

    @pytest.mark.parametrize("axes", [(True, False), ([True, False],)])
    def test_bool_axes_are_refused(self, axes):
        """Booleans as axes fail as numpy's transpose fails them."""
        recipe = Recipe.from_source(ArraySource.full((2, 3), 1.0))
        loaded = recipe.load()
        expected = run(lambda: loaded.transpose(*axes))
        assert_same(expected, run(lambda: LazyArray(recipe).transpose(*axes)))
