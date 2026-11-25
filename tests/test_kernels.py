"""
The engine's kernels for the daso3 backend: each operation, computed in
Rust, gives what dascore's numpy kernel gives, bit for bit where numpy's
order of operations is followed, and within a stated bound where it is not.
"""

import dascore
import numpy as np
import pytest
from dascore.exceptions import ParameterError

import daso3

# Lengths around numpy's pairwise blocks (8 and 128) and past them.
LENGTHS = [1, 5, 8, 9, 127, 128, 129, 300, 1001]
# A linear detrend fits its line in float64 about the lane's middle, where
# scipy solves a least-squares problem: the two differ by at most this many
# epsilons of the dtype times the lane's largest magnitude.
DETREND_EPSILONS = 16

EXACT = {
    "demean": lambda p: p.demean("time"),
    "demean_distance": lambda p: p.demean("distance"),
    "constant": lambda p: p.detrend("time", type="constant"),
    "l1": lambda p: p.normalize("time", norm="l1"),
    "l2": lambda p: p.normalize("time"),
    "l2_distance": lambda p: p.normalize("distance"),
    "max": lambda p: p.normalize("time", norm="max"),
    "bit": lambda p: p.normalize("time", norm="bit"),
    "standardize": lambda p: p.standardize("time"),
    "standardize_distance": lambda p: p.standardize("distance"),
    **{
        f"{name}_{dim}": lambda p, n=name, d=dim: getattr(p, n)(d)
        for name in ("mean", "sum", "max", "min", "std")
        for dim in ("time", "distance")
    },
    "mean_all": lambda p: p.mean(None),
    "std_squeezed": lambda p: p.std("distance", dim_reduce="squeeze"),
}
VIEWS = {
    "whole": lambda p: p,
    "selected": lambda p: p.select(time=(1, -1), samples=True),
    "transposed": lambda p: p.transpose("time", "distance"),
    "flipped": lambda p: p.flip("time"),
}


def signal(dc, length, dtype, seed=0):
    """A patch of random samples of `length` along time, on dc."""
    rng = np.random.default_rng(seed + length)
    data = (rng.standard_normal((7, length)) * 100 + 3).astype(dtype)
    coords = {"distance": np.arange(7.0), "time": np.arange(length) * 0.01}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


def computed(call, patch):
    """`call` on the daso3 backend: its values, and whether the engine ran."""
    before = daso3._engine.kernel_counts()["computed"]
    out = call(patch.set_backend("daso3"))
    assert type(out.data) is daso3.Array
    ran = daso3._engine.kernel_counts()["computed"] > before
    return np.asarray(out.data), ran


class TestExact:
    """Operations whose numpy order the engine follows match bit for bit."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("length", LENGTHS)
    @pytest.mark.parametrize("name", EXACT)
    def test_matches(self, name, length, dtype, view):
        """The engine's result is dascore's, sample for sample."""
        call, shape = EXACT[name], VIEWS[view]
        if view == "selected" and length < 3:
            pytest.skip("nothing left to select")
        try:
            expected = call(shape(signal(dascore, length, dtype))).data
        except ParameterError as error:
            with pytest.raises(type(error)):
                computed(call, shape(signal(daso3, length, dtype)))
            return
        got, ran = computed(call, shape(signal(daso3, length, dtype)))
        assert ran
        assert got.dtype == expected.dtype and got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)


class TestDetrend:
    """A linear detrend is within its stated bound of scipy's."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("length", LENGTHS)
    def test_within_bound(self, length, dtype):
        """Each lane's difference is a few epsilons of its largest sample."""
        for dim in ("time", "distance"):
            patch = signal(dascore, length, dtype)
            expected = patch.detrend(dim).data
            got, ran = computed(lambda p: p.detrend(dim), signal(daso3, length, dtype))
            assert ran and got.dtype == expected.dtype
            axis = patch.get_axis(dim)
            scale = np.max(np.abs(patch.data), axis=axis, keepdims=True)
            bound = DETREND_EPSILONS * np.finfo(dtype).eps * scale
            assert np.all(np.abs(got - expected) <= bound)


class TestLeftToNumpy:
    """What the engine does not compute is dascore's numpy kernel's."""

    def test_nan(self):
        """Data holding NaN run numpy's kernel, its rules and result."""
        patch = signal(dascore, 50, "float64")
        data = patch.data.copy()
        data[2, 7] = np.nan
        nan = patch.new(data=data)
        ours = daso3.Patch(data=data, coords=patch.coords, dims=patch.dims)
        for call in (lambda p: p.mean("time"), lambda p: p.detrend("time")):
            got, ran = computed(call, ours)
            assert not ran
            np.testing.assert_array_equal(got, call(nan).data)

    def test_kernels_slower_than_numpy(self):
        """A magnitude and a taper, slower in the engine, run numpy's kernel."""
        patch = signal(dascore, 300, "float32")
        ours = signal(daso3, 300, "float32")
        for call in (lambda p: p.abs(), lambda p: p.taper(time=0.1)):
            got, ran = computed(call, ours)
            assert not ran
            np.testing.assert_array_equal(got, call(patch).data)

    def test_integers(self):
        """Integer data, which the kernels promote, run numpy's kernel."""
        patch = signal(dascore, 50, "int32")
        ours = signal(daso3, 50, "int32")
        got, ran = computed(lambda p: p.demean("time"), ours)
        assert not ran
        np.testing.assert_array_equal(got, patch.demean("time").data)
