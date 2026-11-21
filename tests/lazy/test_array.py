"""
daso3's LazyArray against dascore's over the same recipes.

Recipes are generated from dascore's public `Recipe` and `ArraySource`:
constants of several dtypes (NaN among them) and windows of DASDAE files,
laid end to end, stacked, cast, sliced and transposed. Each is compared
through dascore's `LazyArray` where it has the operation, and otherwise
through numpy on the array dascore loads.
"""

import pickle

import dascore
import numpy as np
import pytest
from dascore.core.source import ArraySource
from dascore.lazy.array import LazyArray as DascoreLazyArray
from dascore.lazy.recipe import Recipe, concat, stack

import daso3
from boundary import assert_same, both, run
from daso3.lazy.array import LazyArray


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Sources of DASDAE files of three dtypes, each 40 by 30."""
    folder = tmp_path_factory.mktemp("lazy")
    patch = dascore.get_example_patch().select(
        time=(0, 30), distance=(0, 40), samples=True
    )
    out = []
    for name, dtype in (("f8", "f8"), ("f4", "f4"), ("i2", "i2")):
        path = folder / f"{name}.h5"
        data = (patch.data * 1000).astype(dtype)
        dascore.write(patch.update(data=data), path, "DASDAE")
        out.append(dascore.read(path)[0]._source)
    return out


def _constant(rng, shape):
    """A constant source of a drawn dtype and value."""
    dtype = rng.choice(["f8", "f4", "i8", "i2", "u1", "?"])
    value = {
        "f": rng.choice([0.5, np.nan, -0.0, 1e300]),
        "i": int(rng.integers(-99, 99)),
        "u": int(rng.integers(0, 99)),
        "b": bool(rng.integers(2)),
    }
    kind = np.dtype(dtype).kind
    value = value[kind]
    if kind == "f" and dtype == "f4" and value == 1e300:
        value = 2.5
    return ArraySource.full(tuple(int(x) for x in shape), value, dtype)


def _piece(rng, files, shape):
    """A source of this shape: a window of a file, or a constant."""
    if len(shape) == 2 and rng.integers(3):
        source = files[int(rng.integers(len(files)))]
        start = [int(rng.integers(0, n - k + 1)) for n, k in zip(source.shape, shape)]
        return source[tuple(slice(a, a + k) for a, k in zip(start, shape))]
    return _constant(rng, shape)


def recipe_case(seed: int, files) -> Recipe:
    """A seeded dascore recipe of up to three dimensions."""
    rng = np.random.default_rng(seed)
    ndim = int(rng.choice([1, 2, 2, 2, 3]))
    shape = [int(x) for x in rng.integers(1, 6, ndim)]
    axis = int(rng.integers(ndim))
    count = int(rng.integers(1, 4))
    sources = []
    for _ in range(count):
        piece = list(shape)
        piece[axis] = int(rng.integers(1, 5))
        sources.append(_piece(rng, files, piece))
    kwargs = {}
    if rng.integers(4) == 0:
        kwargs["dtype"] = rng.choice(["f8", "f4"])
    if rng.integers(4) == 0:
        kwargs["cast_via"] = [rng.choice([None, "f4"]) for _ in sources]
    recipe = Recipe.from_sources(sources, axis=axis, **kwargs)
    if rng.integers(4) == 0:
        recipe = stack([recipe, recipe], axis=int(rng.integers(ndim + 1)))
    if rng.integers(3) == 0:
        recipe = recipe[_spans(rng, recipe.shape)]
    if rng.integers(3) == 0:
        recipe = recipe.transpose(tuple(rng.permutation(recipe.ndim).tolist()))
    return recipe


def _spans(rng, shape) -> tuple:
    """Step-1 slices for some leading axes, negative bounds among them."""
    out = []
    for n in shape[: int(rng.integers(1, len(shape) + 1))]:
        start = int(rng.integers(-n, n + 1))
        stop = rng.choice([None, int(rng.integers(-n, n + 2))])
        out.append(slice(start, stop))
    return tuple(out)


def _described(array):
    """What an array says of itself, and its values."""
    return (
        array.shape,
        array.dtype,
        array.ndim,
        array.size,
        len(array),
        array.data_id,
        np.asarray(array),
    )


@pytest.fixture()
def recipe(seed, files):
    """The recipe of this run's seed."""
    return recipe_case(seed, files)


class TestGenerated:
    """Generated recipes read alike through both libraries."""

    def test_described_and_read(self, recipe):
        """Shape, dtype, sizes, id and values are dascore's."""
        both(lambda dc: _described(dc.lazy.array.LazyArray(recipe)))

    def test_slices_compose(self, recipe):
        """A step-1 slice is lazy and is dascore's recipe slice."""
        key = _spans(np.random.default_rng(len(recipe.data_id)), recipe.shape)
        sliced = LazyArray(recipe)[key]
        assert isinstance(sliced, LazyArray)
        expected = run(lambda: _described(DascoreLazyArray(recipe[key])))
        assert_same(expected, run(lambda: _described(sliced)), provenance=False)

    def test_joins_compose(self, recipe, seed):
        """Arrays laid end to end are dascore's recipe concat."""
        axis = seed % recipe.ndim
        other = recipe[(slice(None),) * axis + (slice(0, 1),)]
        expected = run(
            lambda: _described(DascoreLazyArray(concat([recipe, other], axis)))
        )
        parts = [LazyArray(recipe), LazyArray(other)]
        joined = run(lambda: _described(daso3._engine.lazy_concat(parts, axis)))
        assert_same(expected, joined, provenance=False)

    def test_transposes_compose(self, recipe):
        """A transpose is lazy and is dascore's recipe transpose."""
        order = tuple(range(recipe.ndim))[::-1]
        expected = run(lambda: _described(DascoreLazyArray(recipe.transpose(order))))
        moved = LazyArray(recipe).transpose(*order)
        assert isinstance(moved, LazyArray)
        assert_same(expected, run(lambda: _described(moved)), provenance=False)
        assert_same(
            expected, run(lambda: _described(LazyArray(recipe).T)), provenance=False
        )


def _keys(shape):
    """Index forms beyond step-1 slices, for an array of this shape."""
    first = shape[0]
    keys = [
        0,
        -1,
        first,
        slice(None, None, -1),
        slice(0, None, 2),
        (Ellipsis, 0),
        None,
        np.arange(first) % 2 == 0,
        [0, 0],
        (slice(None), None),
        1.5,
    ]
    if len(shape) > 1:
        keys += [(0, slice(1, None)), (slice(None), -1)]
    return keys


class TestIndexing:
    """Other index forms read the array and index it as numpy does."""

    @pytest.mark.parametrize("number", range(40))
    def test_as_numpy(self, files, number):
        """Ints, steps, masks, new axes and fancy keys, errors too."""
        recipe = recipe_case(number, files)
        loaded = recipe.load()
        for key in _keys(recipe.shape):
            expected = run(lambda key=key: loaded[key])
            assert_same(
                expected, run(lambda key=key: LazyArray(recipe)[key]), provenance=False
            )

    @pytest.mark.parametrize("number", range(40))
    def test_filled_arrays_give_views(self, files, number):
        """Once read, slices and transposes are views of the array held."""
        recipe = recipe_case(number, files)
        array = LazyArray(recipe)
        held = np.asarray(array)
        key = _spans(np.random.default_rng(number), recipe.shape)
        for out, expected in ((array[key], held[key]), (array.T, held.T)):
            assert isinstance(out, np.ndarray)
            assert not out.size or np.shares_memory(out, held)
            assert_same(
                run(lambda e=expected: e), run(lambda o=out: o), provenance=False
            )
        before = daso3._engine.lazy_reads()
        np.asarray(array[key])
        assert daso3._engine.lazy_reads() == before

    def test_transpose_refusals_are_numpy_s(self, files):
        """Wrong axes fail as numpy's transpose fails, without a read."""
        recipe = recipe_case(3, files)
        loaded = recipe.load()
        before = daso3._engine.lazy_reads()
        for axes in [
            (0,) * (recipe.ndim + 1),
            (recipe.ndim, *range(1, recipe.ndim)),
            (0, 0),
        ]:
            expected = run(lambda axes=axes: loaded.transpose(*axes))
            actual = run(lambda axes=axes: LazyArray(recipe).transpose(*axes))
            assert_same(expected, actual, provenance=False)
        assert daso3._engine.lazy_reads() == before


class TestProtocol:
    """numpy's array protocol, and the rest of what dascore's array answers."""

    def test_array_dtype_and_copy(self, files):
        """`np.asarray` with a dtype or a copy asked for answers as numpy's."""
        recipe = recipe_case(5, files)
        loaded = recipe.load()
        for kwargs in (
            {},
            {"dtype": "f4"},
            {"copy": True},
            {"dtype": "i8", "copy": False},
            {"dtype": loaded.dtype, "copy": False},
        ):
            expected = run(lambda kwargs=kwargs: np.asarray(loaded, **kwargs))
            actual = run(lambda kwargs=kwargs: np.asarray(LazyArray(recipe), **kwargs))
            assert_same(expected, actual, provenance=False)

    def test_copies_are_writable(self, files):
        """A copy asked for is the caller's own."""
        array = LazyArray(recipe_case(5, files))
        copy = np.array(array, copy=True)
        assert copy.flags.writeable and not np.shares_memory(copy, np.asarray(array))

    @pytest.mark.parametrize("shape", [(1,), (3,), (1, 1), (2, 2)])
    def test_truth(self, shape):
        """One element reads as its truth; more are refused in dascore's words."""
        source = ArraySource.full(shape, 0.0)
        both(lambda dc: bool(dc.lazy.array.LazyArray(Recipe.from_source(source))))

    def test_zero_dimensions(self):
        """A 0-d array has no length, as numpy's has none."""
        array = LazyArray(np.array(4.0))
        assert array.shape == () and array.size == 1 and bool(array)
        with pytest.raises(TypeError, match="len\\(\\) of unsized object"):
            len(array)

    def test_repr(self):
        """The repr names the shape and dtype; nbytes is numpy's."""
        array = LazyArray(Recipe.from_source(ArraySource.full((4, 3), 1.0, "f4")))
        assert repr(array) == "LazyArray(shape=(4, 3), dtype=float32)"
        assert array.nbytes == 48

    def test_takes_sources_and_dascore_lazy_arrays(self, files):
        """A source, a recipe and dascore's lazy array are one array."""
        recipe = Recipe.from_source(files[0])
        ids = {
            LazyArray(x).data_id for x in (files[0], recipe, DascoreLazyArray(recipe))
        }
        assert ids == {recipe.data_id}

    def test_memory_ids_name_contents(self):
        """An array in memory is named by its contents, however it is laid."""
        base = np.arange(12.0).reshape(3, 4)
        assert LazyArray(base.T).data_id == LazyArray(base.T.copy()).data_id
        assert LazyArray(base).data_id != LazyArray(base + 1).data_id


def _frame(files):
    """The frame of a valid recipe of four members, and its shape and dtype."""
    recipe = concat(
        [
            Recipe.from_source(files[0][:5, :4]),
            Recipe.from_source(ArraySource.full((3, 4), 1.0)),
            Recipe.from_source(files[1][5:7, 2:6]),
        ]
    )
    return recipe.to_frame(), recipe.shape, recipe.dtype


def _broken(frame, how):
    """The frame broken one way: overlap, hole, order, outside or empty."""
    frame = frame.copy()
    last = frame["ordinal"] == frame["ordinal"].max()
    first_axis = frame["out_axis"] == 0
    if how == "overlap":
        frame.loc[last & first_axis, "out_start"] -= 1
    elif how == "hole":
        frame.loc[last & first_axis, "out_start"] += 1
    elif how == "order":
        frame["ordinal"] = frame["ordinal"].max() - frame["ordinal"]
    elif how == "outside":
        frame.loc[last & first_axis, "out_stop"] += 1
    elif how == "window":
        frame.loc[last & first_axis, "src_start"] += 100
    return frame


class TestRefusals:
    """Broken recipes are refused in dascore's words."""

    @pytest.mark.parametrize("how", ["overlap", "hole", "order", "outside", "window"])
    def test_broken_frames(self, files, how):
        """Each broken rule fails as dascore's load fails."""
        frame, shape, dtype = _frame(files)
        broken = _broken(frame, how)

        def read(dc):
            return np.asarray(
                dc.lazy.array.LazyArray(Recipe.from_frame(broken, shape, dtype))
            )

        assert both(read).error is not None

    def test_pending_operations_are_refused(self, files):
        """A lazy array of dascore's with operations pending is not taken."""
        array = (
            dascore.read(files[0].path)[0]
            .set_backend("lazy")
            .pass_filter(time=(None, 10))
        )
        with pytest.raises(
            dascore.exceptions.ParameterError, match="no operations pending"
        ):
            LazyArray(array.data)


class TestPickling:
    """A lazy array pickles as the array it holds."""

    def test_round_trip(self, files):
        """Unpickled, it holds the array, read-only."""
        recipe = recipe_case(11, files)
        array = LazyArray(recipe)
        back = pickle.loads(pickle.dumps(array))
        assert isinstance(back, LazyArray) and back.shape == array.shape
        assert_same(run(recipe.load), run(lambda: np.asarray(back)), provenance=False)
        assert not np.asarray(back).flags.writeable
