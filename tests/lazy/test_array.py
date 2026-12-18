"""
dasrust's LazyArray against dascore's over the same recipes.

Recipes are generated from dascore's public `Recipe` and `ArraySource`:
constants of several dtypes (NaN among them) and windows of DASDAE files,
laid end to end, stacked, cast, sliced and transposed. Each is compared
through dascore's `LazyArray` where it has the operation, and otherwise
through numpy on the array dascore loads.
"""

import dataclasses
import pickle

import dascore
import numpy as np
import pytest
from dascore._lazy.recipe import RecipeTable, concat, stack
from dascore.extensions import ArraySource, Recipe
from dascore.extensions import LazyArray as DascoreLazyArray

import dasrust
from boundary import assert_same, both, run
from dasrust.lazy.array import LazyArray

# dascore's lazy array is private since its API freeze: each library's class.
LAZY = {dascore: DascoreLazyArray, dasrust: LazyArray}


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
        both(lambda dc: _described(LAZY[dc](recipe)))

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
        joined = run(lambda: _described(dasrust._engine.lazy_concat(parts, axis)))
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
        np.arange(first),
        np.arange(first)[::-1],
        np.arange(first, dtype="u1") - (first > 1),
        np.arange(0),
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
            actual = run(lambda key=key: _read(LazyArray(recipe)[key]))
            assert_same(expected, actual, provenance=False)

    @pytest.mark.parametrize("number", range(40))
    def test_runs_of_integers_compose(self, files, number):
        """One array of consecutive positions is its slice, read nothing for."""
        recipe = recipe_case(number, files)
        first = recipe.shape[0]
        start = first // 2
        for key in (np.arange(start, first), (np.arange(start, first), Ellipsis)):
            out = LazyArray(recipe)[key]
            assert isinstance(out, LazyArray)
            expected = run(lambda key=key: recipe.load()[key])
            assert_same(expected, run(lambda o=out: np.asarray(o)), provenance=False)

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
        before = dasrust._engine.lazy_reads()
        np.asarray(array[key])
        assert dasrust._engine.lazy_reads() == before

    @pytest.mark.parametrize(
        "key",
        [
            np.s_[::-1],
            np.s_[::-3, 1::4],
            np.s_[97:12:-7],
            np.s_[2:190:3, ::-5],
            np.s_[-1:-80:-3],
            np.s_[5, ::-2],
            np.s_[[44, 1, 170], ::3],
            np.s_[3:3:-1],
        ],
    )
    def test_stepped_keys(self, files, key):
        """Negative and partial steps, across members, give numpy's samples."""
        recipe = concat([Recipe.from_source(x) for x in files * 2], axis=0)
        expected = run(lambda: recipe.load()[key])
        actual = run(lambda: _read(LazyArray(recipe)[key]))
        assert_same(expected, actual, provenance=False)

    def test_advanced_indices_apart(self, files):
        """An ellipsis between an integer and an array puts their axis
        first, as numpy does, though it spans no axis.
        """
        recipe = stack([Recipe.from_source(files[0])] * 3, axis=0)
        key = np.s_[:, 0, ..., [1, 0]]
        expected = run(lambda: recipe.load()[key])
        actual = run(lambda: _read(LazyArray(recipe)[key]))
        assert_same(expected, actual, provenance=False)

    def test_stepped_keys_read_their_box(self, files):
        """A stepped key reads only the members its samples lie among."""
        recipe = concat([Recipe.from_source(files[0])] * 5, axis=0)
        before = dasrust._engine.lazy_reads()
        out = LazyArray(recipe)[45:95:7]
        assert dasrust._engine.lazy_reads() - before == 2
        assert_same(
            run(lambda: recipe.load()[45:95:7]), run(lambda: out), provenance=False
        )

    def test_transpose_refusals_are_numpy_s(self, files):
        """Wrong axes fail as numpy's transpose fails, without a read."""
        recipe = recipe_case(3, files)
        loaded = recipe.load()
        before = dasrust._engine.lazy_reads()
        for axes in [
            (0,) * (recipe.ndim + 1),
            (recipe.ndim, *range(1, recipe.ndim)),
            (0, 0),
        ]:
            expected = run(lambda axes=axes: loaded.transpose(*axes))
            actual = run(lambda axes=axes: LazyArray(recipe).transpose(*axes))
            assert_same(expected, actual, provenance=False)
        assert dasrust._engine.lazy_reads() == before


def _read(out):
    """What a call gave, read: lazy arrays as the arrays they hold."""
    return np.asarray(out) if isinstance(out, LazyArray) else out


def _as_numpy(loaded, recipe, call):
    """
    Compare `call` on the array dascore loads with it on dasrust's lazy array;
    return what dasrust's gave.
    """
    made = []

    def ours():
        made.append(call(LazyArray(recipe)))
        return _read(made[-1])

    assert_same(run(lambda: call(loaded)), run(ours), provenance=False)
    return made[0] if made else None


def _squeezes(shape):
    """`squeeze` axes for this shape, refused ones among them."""
    ones = [i for i, n in enumerate(shape) if n == 1]
    long = [i for i, n in enumerate(shape) if n != 1]
    out = [None, *ones, *(i - len(shape) for i in ones), tuple(ones), len(shape)]
    out += [(ones[0], ones[0])] if ones else []
    return out + long[:1] + [True]


def _reshapes(shape):
    """`reshape` arguments for this shape: new axes of length 1, and others."""
    return [shape, (*shape, 1), (*shape, 1, 1), ((*shape, 1),), (-1,), shape[::-1]]


class TestShapes:
    """squeeze, reshape, copy and numpy's functions answer as numpy's."""

    @pytest.mark.parametrize("number", range(40))
    def test_squeeze(self, files, number):
        """Length-1 axes go unread; refusals are numpy's."""
        recipe = recipe_case(number, files)
        loaded = recipe.load()
        for axis in _squeezes(recipe.shape):
            out = _as_numpy(loaded, recipe, lambda x, axis=axis: x.squeeze(axis))
            if axis is not True and out is not None:
                assert isinstance(out, LazyArray)
        before = dasrust._engine.lazy_reads()
        assert isinstance(np.squeeze(LazyArray(recipe)), LazyArray)
        assert isinstance(LazyArray(recipe).squeeze(), LazyArray)
        assert dasrust._engine.lazy_reads() == before

    @pytest.mark.parametrize("number", range(40))
    def test_reshape(self, files, number):
        """New axes of length 1 at the end go unread; anything else reads."""
        recipe = recipe_case(number, files)
        loaded = recipe.load()
        for shape in _reshapes(recipe.shape):
            out = _as_numpy(loaded, recipe, lambda x, shape=shape: x.reshape(*shape))
            appended = (shape and isinstance(shape[0], tuple)) or shape[:1] != (-1,)
            if appended and shape != recipe.shape[::-1]:
                assert isinstance(out, LazyArray)
        ordered = _as_numpy(loaded, recipe, lambda x: x.reshape(x.shape, order="F"))
        assert isinstance(ordered, np.ndarray)
        moved = _as_numpy(loaded, recipe, lambda x: np.reshape(x, (*x.shape, 1)))
        assert isinstance(moved, LazyArray)

    @pytest.mark.parametrize("axis", [None, 0, -1, (0,), 1, ()])
    def test_squeeze_zero_dimensions(self, axis):
        """A 0-d array squeezes as numpy's, which takes axis 0 and -1 alone."""
        array = np.array(2.5)
        expected = run(lambda: array.squeeze(axis))
        assert_same(expected, run(lambda: _read(LazyArray(array).squeeze(axis))))

    def test_shapes_numpy_refuses(self):
        """Bools and generators are refused as numpy refuses them, unread or not."""
        array = np.ones((1, 2))
        calls = [
            lambda x: np.broadcast_to(x, (True, 2)),
            lambda x: x.reshape(n for n in (1, 2, 1)),
            lambda x: x.reshape((True, 2, 1)),
        ]
        for call in calls:
            expected = run(lambda call=call: call(array))
            assert expected.error is not None
            assert_same(expected, run(lambda call=call: call(LazyArray(array))))

    def test_copy(self, files):
        """A copy of an array not read is another lazy array of its samples."""
        recipe = recipe_case(5, files)
        loaded = recipe.load()
        assert isinstance(_as_numpy(loaded, recipe, lambda x: x.copy()), LazyArray)
        held = _as_numpy(loaded, recipe, lambda x: x.copy(order="F"))
        assert isinstance(held, np.ndarray) and held.flags.writeable
        array = LazyArray(recipe)
        np.asarray(array)
        assert isinstance(array.copy(), np.ndarray)

    def test_numpy_functions(self, files):
        """Numpy's functions read the array, but for those composed unread."""
        recipe = recipe_case(7, files)
        loaded = recipe.load()
        shape = recipe.shape
        composed = [
            lambda x: np.broadcast_to(x, shape),
            lambda x: np.broadcast_to(x, shape=shape),
            lambda x: np.transpose(x),
            lambda x: np.squeeze(x),
        ]
        for call in composed:
            assert isinstance(_as_numpy(loaded, recipe, call), LazyArray)
        read = [
            lambda x: np.broadcast_to(x, (2, *shape)),
            lambda x: np.mean(x),
            lambda x: np.concatenate([x, x]),
            lambda x: np.array_equal(x, x),
            lambda x: np.broadcast_to(x, (0,)),
        ]
        for call in read:
            _as_numpy(loaded, recipe, call)
        assert np.broadcast_to(array := LazyArray(recipe), shape) is array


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
        both(lambda dc: bool(LAZY[dc](Recipe.from_source(source))))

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


def _valid(files):
    """A valid recipe of three members, two read and one constant."""
    return concat(
        [
            Recipe.from_source(files[0][:5, :4]),
            Recipe.from_source(ArraySource.full((3, 4), 1.0)),
            Recipe.from_source(files[1][5:7, 2:6]),
        ]
    )


def _broken(recipe, how):
    """
    The recipe broken one way, its table's placement edited: overlap, hole,
    order, outside or window. No constructor makes such an array, so it
    claims no axis its members are stacked along.
    """
    table = RecipeTable.from_arrays([recipe])
    axes = {name: np.array(values) for name, values in table.axes.items()}
    members = table.members
    last = (len(members) - 1) * recipe.ndim  # the last member's first axis
    if how == "overlap":
        axes["out_start"][last] -= 1
    elif how == "hole":
        axes["out_start"][last] += 1
    elif how == "order":
        rows = np.arange(len(members))[::-1]
        axes = {k: v.reshape(len(members), -1)[rows].ravel() for k, v in axes.items()}
        members = members.take(rows)
    elif how == "outside":
        axes["out_stop"][last] += 1
    elif how == "window":
        axes["src_start"][last] += 100
    unclaimed = np.full_like(table.concat_axes, -1)
    kept = {"axes": axes, "members": members, "concat_axes": unclaimed, "_ids": {}}
    return dataclasses.replace(table, **kept)[0]


class TestRefusals:
    """Broken recipes are refused in dascore's words."""

    def test_valid_recipe_loads(self, files):
        """The recipe the broken ones are made from loads in both."""
        recipe = _valid(files)
        assert both(lambda dc: np.asarray(LAZY[dc](recipe))).error is None

    @pytest.mark.parametrize("how", ["overlap", "hole", "order", "outside", "window"])
    def test_broken_recipes(self, files, how):
        """Each broken rule fails as dascore's load fails."""
        broken = _broken(_valid(files), how)
        error = both(lambda dc: np.asarray(LAZY[dc](broken))).error
        assert isinstance(error, dascore.exceptions.ParameterError | ValueError)

    def test_pending_operations_are_refused(self, files):
        """A lazy array of dascore's with operations pending is not taken."""
        array = (
            dascore.spool(files[0].path)
            .set_backend("lazy")[0]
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
