"""
pass_filter in the engine: dascore designs the sections and scipy their
start states; the engine runs the recurrence in scipy's order, so the
results are scipy's bit for bit. Chained, in `test_chains.py`.
"""

import dascore
import numpy as np
import pytest

import dasrust
from test_kernels import VIEWS, computed, signal

FILTERS = {
    "lowpass": {"time": (None, 10)},
    "highpass": {"time": (5, None)},
    "band": {"time": (2, 20)},
    "band_8": {"time": (2, 20), "corners": 8},
    "one_pass": {"time": (2, 20), "zerophase": False},
    "distance": {"distance": (None, 0.2), "zerophase": False},
}


def outcome(call, patch):
    """`call(patch)`'s values, or the type of what it raised."""
    try:
        return np.asarray(call(patch).data)
    except Exception as error:
        return type(error)


class TestPassFilter:
    """The engine's filter is scipy's, sample for sample."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("length", [9, 300, 1001])
    @pytest.mark.parametrize("name", FILTERS)
    def test_matches(self, name, length, dtype, view):
        """
        The result dascore gives, or the error it raises, on every view: a
        lane no longer than the filter's extension is scipy's to refuse.
        """
        shape = VIEWS[view]

        def call(p):
            return p.pass_filter(**FILTERS[name])

        if view == "selected" and length < 3:
            pytest.skip("nothing left to select")
        expected = outcome(call, shape(signal(dascore, length, dtype)))
        ours = shape(signal(dasrust, length, dtype))
        if isinstance(expected, type):
            with pytest.raises(expected):
                computed(call, ours)
            return
        got, ran = computed(call, ours)
        assert ran
        assert got.dtype == expected.dtype and got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)

    # blocks of lanes filtered side by side on the pool, the last one
    # short; along time (contiguous lanes) and distance (strided)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", ["band", "lowpass", "one_pass", "notch"])
    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_many_lanes(self, name, dim, dtype):
        """Many lanes filtered are scipy's, sample for sample."""
        got, ran, expected = self.many(name, dim, dtype)
        assert ran
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("name", ["band", "notch"])
    def test_nan_in_the_last_block(self, name):
        """NaN in a lane of the last, short, block runs scipy's filter."""
        got, ran, expected = self.many(name, "time", "float64", nan=True)
        assert not ran
        np.testing.assert_array_equal(got, expected)

    @staticmethod
    def many(name, dim, dtype, nan=False):
        """The filter `name` along `dim` of 37 lanes of 2,000 samples, by both."""
        rng = np.random.default_rng(1)
        shape = (37, 2000) if dim == "time" else (2000, 37)
        data = rng.standard_normal(shape).astype(dtype)
        if nan:
            data[36, 1000] = np.nan
        # both sampled as time is, so one filter fits either
        coords = {d: np.arange(n) * 0.01 for d, n in zip(("distance", "time"), shape)}

        def call(p):
            if name == "notch":
                return p.notch_filter(**{dim: 20}, q=30)
            given = {dim: FILTERS[name]["time"]}
            given |= {k: v for k, v in FILTERS[name].items() if k != "time"}
            return p.pass_filter(**given)

        def make(dc):
            return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

        # past the pool's threshold, so the blocks run on the pool
        got, ran = computed(call, make(dasrust))
        return got, ran, call(make(dascore)).data

    def test_nan_is_scipys(self):
        """Data holding NaN run scipy's filter."""
        patch = signal(dascore, 300, "float64")
        data = patch.data.copy()
        data[2, 7] = np.nan
        ours = dasrust.Patch(data=data, coords=patch.coords, dims=patch.dims)
        got, ran = computed(lambda p: p.pass_filter(time=(None, 10)), ours)
        assert not ran
        expected = patch.new(data=data).pass_filter(time=(None, 10)).data
        np.testing.assert_array_equal(got, expected)

    def test_integers_are_scipys(self):
        """Integer data, which scipy filters in float64, run scipy's filter."""
        patch = signal(dascore, 300, "int32")
        got, ran = computed(
            lambda p: p.pass_filter(time=(None, 10)), signal(dasrust, 300, "int32")
        )
        assert not ran
        np.testing.assert_array_equal(got, patch.pass_filter(time=(None, 10)).data)

    def test_in_windows_is_dascores(self):
        """A filter in each window runs dascore's blend: its extension is long."""
        patch = signal(dascore, 1001, "float64")

        def call(p):
            return p.window(time=200, samples=True).pass_filter(time=(None, 10))

        got, ran = computed(call, signal(dasrust, 1001, "float64"))
        assert not ran
        np.testing.assert_array_equal(got, call(patch).data)
