"""
The engine's K7 reductions: `median` and `demedian` (numpy's NaN-skipping
median: the middle sample, or the two middle ones' mean in the data's
float), `first` and `last`, and `aggregate` by a method's name or numpy's
own function. Each gives dascore's result bit for bit, float32 and
float64, on every view; chained, in one engine call.
"""

import dascore
import numpy as np
import pytest

import dasrust
from test_filters import outcome
from test_kernels import VIEWS, computed
from test_steps import matches


def traces(dc, dtype, rows=9, length=50):
    """Random traces, distance by time."""
    rng = np.random.default_rng(rows * length)
    data = (rng.standard_normal((rows, length)) * 100 + 3).astype(dtype)
    coords = {"distance": np.arange(rows) * 1.0, "time": np.arange(length) * 0.01}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


REDUCTIONS = {
    "median": lambda p: p.median("time"),
    "median_distance": lambda p: p.median("distance"),
    "median_squeezed": lambda p: p.median("distance", dim_reduce="squeeze"),
    "median_all": lambda p: p.median(),
    "demedian": lambda p: p.demedian("time"),
    "demedian_distance": lambda p: p.demedian("distance"),
    "first": lambda p: p.first("time"),
    "last": lambda p: p.last("distance"),
    "aggregate_median": lambda p: p.aggregate("time", method="median"),
    "aggregate_nanmean": lambda p: p.aggregate("distance", method=np.nanmean),
    "aggregate_first": lambda p: p.aggregate("time", method="first"),
}


class TestReductions:
    """Each reduction is dascore's, sample for sample."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("length", [49, 50])
    @pytest.mark.parametrize("name", REDUCTIONS)
    def test_matches(self, name, length, dtype, view):
        """Odd and even lanes, the values dascore gives, run by the engine."""
        shape = VIEWS[view]
        theirs = shape(traces(dascore, dtype, length=length))
        ours = shape(traces(dasrust, dtype, length=length))
        matches(REDUCTIONS[name], theirs, ours)

    @pytest.mark.parametrize("length", [3, 4, 700])
    @pytest.mark.parametrize("name", ["median", "demedian"])
    def test_negative_zeros_are_numpys(self, name, length):
        """A zero median is numpy's: of negative zeros alone it is +0."""
        data = np.full((2, length), -0.0)
        patch = traces(dascore, "float64", rows=2, length=length)
        expected = outcome(REDUCTIONS[name], patch.new(data=data))
        ours = traces(dasrust, "float64", rows=2, length=length).new(data=data)
        got, ran = computed(REDUCTIONS[name], ours)
        assert not ran
        np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))

    @pytest.mark.parametrize("length", [50, 600])
    def test_three_axes_are_numpys(self, length):
        """A median of three axes is numpy's, laid out as its path lays it."""
        rng = np.random.default_rng(12)
        data = rng.normal(size=(3, 17, length)).astype("float32").transpose(1, 0, 2)
        coords = {
            "x": np.arange(17.0),
            "y": np.arange(3.0),
            "z": np.arange(length * 1.0),
        }

        def build(dc):
            return dc.Patch(data=data.copy(), coords=coords, dims=("x", "y", "z"))

        def call(patch):
            return patch.median("z", dim_reduce="squeeze")

        matches(call, build(dascore), build(dasrust), run=False)
        # laid out as numpy's, so a sum after it is numpy's too
        ours = call(build(dasrust).set_backend("dasrust"))
        assert np.asarray(ours.data).strides == call(build(dascore)).data.strides
        np.testing.assert_array_equal(
            np.asarray(ours.sum("x").data), call(build(dascore)).sum("x").data
        )

    def test_mixed_zeros_are_numpys(self):
        """A zero median of a lane holding zeros of both signs is numpy's."""
        data = np.zeros((3, 7))
        data[:, 1::2] = -0.0
        call = REDUCTIONS["demedian"]
        expected = outcome(
            call, traces(dascore, "float64", rows=3, length=7).new(data=data)
        )
        got, ran = computed(
            call, traces(dasrust, "float64", rows=3, length=7).new(data=data)
        )
        assert not ran
        np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))

    @pytest.mark.parametrize("name", ["median", "demedian", "first"])
    def test_nan(self, name):
        """A median of data holding NaN is numpy's; a sample taken is the engine's."""
        data = traces(dascore, "float64").data.copy()
        data[2, 0] = np.nan
        call = REDUCTIONS[name]
        expected = outcome(call, traces(dascore, "float64").new(data=data))
        got, ran = computed(call, traces(dasrust, "float64").new(data=data))
        assert ran == (name == "first")
        np.testing.assert_array_equal(got, expected)

    def test_a_users_method_is_numpys(self):
        """A callable of the user's runs dascore's kernel."""

        def call(patch):
            return patch.aggregate("time", method=lambda x, axis: np.max(x, axis=axis))

        matches(call, traces(dascore, "float64"), traces(dasrust, "float64"), run=False)


def test_chained(tmp_path):
    """Demedian, a gain and a median in one run on a file's unread patch."""
    traces(dasrust, "float32", rows=300, length=4000).io.write(
        tmp_path / "a.h5", "dasdae"
    )

    def call(patch):
        return patch.demedian("time").pow_coord(time=1).median("distance")

    before = dasrust._engine.kernel_counts()
    got = np.asarray(call(dasrust.spool(tmp_path / "a.h5")[0]).data)
    after = {k: v - before[k] for k, v in dasrust._engine.kernel_counts().items()}
    assert (after["runs"], after["bridged"], after["computed"]) == (1, 0, 3)
    np.testing.assert_array_equal(got, call(dascore.spool(tmp_path / "a.h5")[0]).data)
