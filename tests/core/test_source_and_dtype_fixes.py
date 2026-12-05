"""
The counterpart review of R3a's fixes (`.scratch/review-r3a/codex.md`),
each a case that failed before its fix.
"""

import re
import types

import dascore
import numpy as np
import pytest
from dascore._lazy.array import LazyArray as DascoreLazyArray
from dascore._lazy.recipe import Recipe
from dascore.core.coords import CoordSummary as DascoreSummary
from dascore.core.source import ArraySource
from dascore.units import m

from boundary import assert_same, both, run
from daso3.core.coords import CoordSummary
from daso3.lazy.array import LazyArray


class Held:
    """An array of another library: numpy's underneath, never numpy's."""

    device = "cpu"

    def __init__(self, values):
        self.values = np.asarray(values)

    shape = property(lambda self: self.values.shape)
    dtype = property(lambda self: self.values.dtype)
    ndim = property(lambda self: self.values.ndim)
    size = property(lambda self: self.values.size)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, key):
        return Held(self.values[key])

    def __array__(self, *args, **kwargs):
        raise TypeError("held arrays stay where they are")

    def __array_namespace__(self, api_version=None):
        return HELD


def _bare(x):
    return x.values if isinstance(x, Held) else x


HELD = types.SimpleNamespace(
    concat=lambda arrays, axis=0: Held(
        np.concatenate([_bare(x) for x in arrays], axis)
    ),
    astype=lambda x, dtype, copy=True: Held(_bare(x).astype(dtype)),
    asarray=lambda x, dtype=None, copy=None, device=None: Held(
        np.asarray(_bare(x), dtype=dtype)
    ),
    empty=lambda shape, dtype=None: Held(np.empty(shape, dtype)),
    __name__="held",
)


def _patch(dc, x, data=None):
    data = np.arange(len(x)) if data is None else data
    return dc.Patch(data=data, coords={"x": x}, dims=("x",))


def test_another_librarys_members_join_there():
    """A merge of members of several dtypes on another library stays on it."""

    def merged(dc):
        patches = [
            _patch(dc, np.arange(3) + 3 * i, Held(np.arange(3, dtype=d)))
            for i, d in enumerate(("int32", "float32"))
        ]
        out = dc.spool(patches).chunk(x=None)[0]
        held = out._data
        return type(held).__name__, str(held.dtype), _bare(held).tolist()

    assert both(merged).value[0] == "Held"


def test_three_dtypes_promote_together():
    """int16, uint16 and float32 labels join as float32, as numpy joins them."""
    labels = [
        np.array([-8, -3, 0, 1], "i2"),
        np.array([2], "u2"),
        np.array([3.0000002, 9.3, 10.7], "f4"),
    ]

    def steps(dc):
        coords = [dc.get_coord(data=x, units="m", snap=False) for x in labels]
        spool = dc.spool([_patch(dc, c) for c in coords])
        plan = spool.chunk_plan(x=4, keep_partial=True, tolerance=20 * m)
        return plan.outputs["x_step"].tolist()

    both(steps)


def test_a_view_runs_the_subclass_constructor():
    """A view of a subclass is made by its constructor, as dascore's is."""

    def cache(dc):
        class Cached(dc.Spool):
            def __init__(self, data=None):
                super().__init__(data)
                self.cache = {}

        spool = Cached([_patch(dc, np.arange(5))])
        spool.cache["limits"] = [0, 4]
        return spool.select(x=(1, 3)).cache

    assert both(cache).value == {}


def test_a_regex_before_any_text(tmp_path):
    """A regex on an attr holding no text yet matches the text an update adds."""

    def updated(dc):
        folder = tmp_path / dc.__name__
        folder.mkdir()
        first = _patch(dascore, np.arange(5)).update_attrs(group=1)
        dascore.write(first, folder / "a.h5", "DASDAE")
        root = dc.spool(folder).update()
        view = root.select(group=re.compile("^A"))
        later = _patch(dascore, np.arange(5)).update_attrs(group="AB")
        dascore.write(later, folder / "b.h5", "DASDAE")
        root.update()
        return len(view)

    assert both(updated).value == 1


class TestSources:
    """A source's dtype is read once it says enough to load."""

    def test_no_dtype(self):
        """A source of no dtype is dascore's ParameterError."""
        source = ArraySource(path="x", format="X", shape=(2,))
        assert_same(
            run(lambda: DascoreLazyArray(Recipe.from_source(source))),
            run(lambda: LazyArray(source)),
            provenance=False,
        )

    def test_a_dtype_named(self):
        """A dtype given by name is that dtype."""
        source = ArraySource(
            path="x", format="X", shape=(2,), dtype="f8", windows=((0, 2),), extent=(2,)
        )
        assert_same(
            run(lambda: DascoreLazyArray(Recipe.from_source(source)).dtype),
            run(lambda: LazyArray(source).dtype),
            provenance=False,
        )


def test_a_grid_count_past_an_i64_without_a_length():
    """A count dascore leaves unread without a length is not read."""
    count = 1 << 63
    assert_same(
        run(lambda: DascoreSummary(min=0, max=4, step=1, grid_count=count).to_coord()),
        run(lambda: CoordSummary(min=0, max=4, step=1, grid_count=count).to_coord()),
    )


def test_coverage_refuses_by_group_in_order():
    """Each group's gaps are sized just before its span, as dascore's are."""
    rows = [
        ("a", [-8 * 10**18, -(10**18)]),
        ("a", [0, 7 * 10**18]),
        ("b", [-7 * 10**18, -7 * 10**18 + 1]),
        ("b", [8 * 10**18, 8 * 10**18 + 1]),
    ]

    def coverage(dc):
        patches = [
            _patch(dc, np.array(x, dtype="datetime64[ns]")).update_attrs(tag=tag)
            for tag, x in rows
        ]
        return dc.spool(patches).get_coverage("x", group="tag")

    both(coverage)


@pytest.mark.parametrize("dtype", ["u1", "f8"])
def test_sizes_past_an_i128(dtype):
    """A recipe's size and bytes are Python's exact counts."""
    shape = (2**32,) * 4
    recipe = Recipe.from_sources([ArraySource.full(shape, 1)], dtype=dtype)

    def counted(cls):
        array = cls(recipe)
        return array.size, array.size * np.dtype(dtype).itemsize

    assert_same(
        run(lambda: counted(DascoreLazyArray)),
        run(lambda: counted(LazyArray)),
        provenance=False,
    )
    assert LazyArray(recipe).nbytes == 2**128 * np.dtype(dtype).itemsize
