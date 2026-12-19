"""
The counterpart review of K2's window steps: sums that overflow are numpy's,
long sums stay within the stated bound, and window results lie in memory
as dascore's, so the next reduction sums in numpy's order.
"""

import dascore
import numpy as np
import pytest

import dasrust
from proc.test_backend_windows import window_bound
from test_kernels import computed


def patch_of(dc, data):
    """A patch of `data`, distance by time."""
    rows, columns = data.shape
    coords = {"distance": np.arange(float(rows)), "time": np.arange(columns) * 0.01}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


class TestOverflow:
    """Window sums the data's dtype cannot hold run numpy's kernel."""

    @pytest.mark.parametrize("name", ["sum", "mean"])
    def test_float64_sums_past_the_largest(self, name):
        """Huge samples of both signs give dascore's values, not infinity."""
        row = np.tile(np.r_[np.full(8, 1e308), np.full(8, -1e308)], 2)
        data = np.stack([row, row])

        def call(p):
            window = p.window(time=16, align="left", ends="drop", samples=True)
            return getattr(window, name)()

        with np.errstate(all="ignore"):
            expected = call(patch_of(dascore, data)).data
            got, ran = computed(call, patch_of(dasrust, data))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    def test_float32_sums_past_the_largest(self):
        """float32 windows whose sum overflows are numpy's, as dascore's are."""
        data = np.full((2, 40), 2e38, dtype=np.float32)

        def call(p):
            return p.window(time=2, samples=True).sum()

        with np.errstate(all="ignore"):
            expected = call(patch_of(dascore, data)).data
            got, ran = computed(call, patch_of(dasrust, data))
        assert not ran
        np.testing.assert_array_equal(got, expected)


class TestLongSums:
    """A long window's sum is within the stated bound of numpy's."""

    def test_sum_of_a_thousand(self):
        """Sums of a thousand near-equal samples stay within the bound."""
        data = np.full((2, 1010), 1 + 1e-12)

        def call(p):
            return p.window(time=1000, samples=True, ends="drop").sum()

        expected = call(patch_of(dascore, data)).data
        got, ran = computed(call, patch_of(dasrust, data))
        assert ran
        assert np.all(np.abs(got - expected) <= window_bound(1000, data, total=True))


class TestLayouts:
    """Window results lie in memory as dascore's, so later sums match bits."""

    def test_fortran_ordered_reduction(self):
        """A window max over a Fortran-ordered patch, then a sum, is dascore's."""
        data = np.asfortranarray(np.random.default_rng(0).standard_normal((30, 9)))

        def call(p):
            window = p.window(distance=8, samples=True, ends="drop")
            return window.max().sum("distance")

        expected = call(patch_of(dascore, data)).data
        got, ran = computed(call, patch_of(dasrust, data))
        assert ran
        np.testing.assert_array_equal(got, expected)

    def test_blend_along_an_innermost_first_axis(self):
        """A blend along time, innermost but first, then a sum, is dascore's."""
        data = np.asfortranarray(np.random.default_rng(1).standard_normal((300, 7)))
        coords = {"time": np.arange(300) * 0.01, "distance": np.arange(7.0)}

        def make(dc):
            return dc.Patch(data=data, coords=coords, dims=("time", "distance"))

        def call(p):
            return p.window(time=16, samples=True).demean("time").sum("distance")

        expected = call(make(dascore)).data
        before = dasrust._engine.kernel_counts()["computed"]
        got = np.asarray(call(make(dasrust).set_backend("dasrust")).data)
        # the blend and the sum
        assert dasrust._engine.kernel_counts()["computed"] - before == 2
        np.testing.assert_array_equal(got, expected)
