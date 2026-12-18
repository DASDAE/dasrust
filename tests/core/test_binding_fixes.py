"""
The bindings area review's findings (`.scratch/review-astra-2/py-glue.md`,
R3a), each a case that failed before its fix; the pool's are Rust tests in
`pool::tests`.
"""

import dascore
import numpy as np
import pytest
from dascore.extensions import Blank, Grid
from dascore.extensions import CoordSummary as DascoreSummary

from boundary import assert_same, both, run
from dasrust.core.coords import CoordSummary


def test_xarray_concat_with_dascores_index():
    """A dasrust lazy index joins a dascore one."""
    xr = pytest.importorskip("xarray")

    def joined(dc):
        def array(lib):
            x = np.arange(3)
            patch = lib.Patch(data=x, coords={"x": x}, dims=("x",))
            return patch.io.to_xarray(lazy_coords=True)

        return xr.concat([array(dc), array(dascore)], dim="x").x.values

    both(joined)


@pytest.mark.parametrize("name", ["grid", "blank"])
def test_one_run_alone(name):
    """A run alone builds as runs of one."""
    alone = {"grid": Grid(0, 1, 1, 3), "blank": Blank((3,))}[name]
    both(lambda dc: dc.get_coord(runs=alone, dtype="int64"))


def test_lazy_coords_named_by_a_string():
    """A string names a coordinate, not its letters."""
    pytest.importorskip("xarray")

    def index(dc):
        coords = {"time": np.arange(3)}
        patch = dc.Patch(data=np.arange(3.0), coords=coords, dims=("time",))
        array = dc.io.patch_to_xarray(patch, lazy_coords="time")
        return type(array.xindexes["time"]).__name__

    both(index)


def test_a_grid_count_without_a_length():
    """A summary rebuilds from its bounds where it states no length."""
    assert_same(
        run(lambda: DascoreSummary(min=0, max=4, step=1, grid_count=5).to_coord()),
        run(lambda: CoordSummary(min=0, max=4, step=1, grid_count=5).to_coord()),
    )


@pytest.mark.parametrize(
    "key",
    [slice(None, 1 << 100), slice(-(1 << 100), None), slice(1 << 64, None)],
    ids=["stop", "start", "past"],
)
def test_slice_ends_past_an_i64(key):
    """Slice ends past an i64 clip to the coordinate."""
    both(lambda dc: dc.get_coord(start=0, stop=5, step=1)[key])
