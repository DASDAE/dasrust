"""
The engine's resampling (K6): scipy's linear interpolation along an axis,
bit for bit, and scipy's FFT resample, within the FFT bound of the data's
float, followed by the interpolation where dascore's new step is not
exact. Results take the dtype and layout dascore's do.
"""

import dascore
import numpy as np
import pytest

import dasrust
from test_filters import outcome
from test_kernels import VIEWS, computed
from test_spectral import FFT_EPSILONS
from test_steps import matches


def sampled(dc, dtype, clock=False, rows=7, length=400):
    """A patch distance by time, the time a clock's or seconds."""
    rng = np.random.default_rng(rows + length)
    data = (rng.standard_normal((rows, length)) * 100 + 3).astype(dtype)
    time = np.arange(length) * 0.01
    if clock:
        start = np.datetime64("2020-01-01", "ns")
        time = start + np.arange(length) * np.timedelta64(10, "ms")
    coords = {"distance": np.arange(rows) * 2.5, "time": time}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


def between(patch):
    """Every third time, 37% of a step past it: never a sample's own."""
    time = patch.get_coord("time").values
    step = time[1] - time[0]
    offset = step * 37 // 100 if time.dtype.kind == "M" else step * 0.37
    out = time[2:-3:3] + offset
    assert not np.isin(out, time).any()
    return out


INTERPOLATIONS = {
    "time": lambda p: p.interpolate(time=between(p)),
    "past_the_ends": lambda p: p.interpolate(distance=np.array([-1.0, 0.3, 7.7, 20.0])),
}
RESAMPLES = {
    "half": lambda p: p.resample(time=0.02),
    "double": lambda p: p.resample(time=0.005),
    "by_length": lambda p: p.resample(time=251, samples=True),
    # 133.3 samples: 133, then interpolated onto the step asked for
    "interpolated": lambda p: p.resample(time=0.03),
    "distance": lambda p: p.resample(distance=5.0),
}


class TestInterpolate:
    """scipy's linear interp1d, bit for bit."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("clock", [False, True])
    @pytest.mark.parametrize("name", INTERPOLATIONS)
    def test_matches(self, name, clock, dtype, view):
        """The values, float64 dtype and layout dascore gives, from the engine."""
        shape = VIEWS[view]
        call = INTERPOLATIONS[name]
        theirs, ours = (
            shape(sampled(dascore, dtype, clock)),
            shape(sampled(dasrust, dtype, clock)),
        )
        matches(call, theirs, ours)
        expected = call(theirs).data
        assert (
            np.asarray(call(ours.set_backend("dasrust")).data).strides
            == expected.strides
        )

    def test_other_kinds_are_scipys(self):
        """A kind other than linear runs scipy's."""
        call = lambda p: p.interpolate(time=between(p), kind="cubic")  # noqa: E731
        matches(
            call, sampled(dascore, "float64"), sampled(dasrust, "float64"), run=False
        )

    def test_nan_is_numpys(self):
        """NaN among the samples runs numpy's kernel, as it does in dascore."""
        data = sampled(dascore, "float64").data.copy()
        data[2, 11] = np.nan
        call = INTERPOLATIONS["time"]
        got, ran = computed(call, sampled(dasrust, "float64").new(data=data))
        assert not ran
        expected = call(sampled(dascore, "float64").new(data=data)).data
        np.testing.assert_array_equal(got, expected)


class TestResample:
    """scipy's FFT resample, within the FFT bound of the data's float."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", RESAMPLES)
    def test_within_bound(self, name, dtype, view):
        """The dtype and layout dascore gives; values within the bound."""
        shape = VIEWS[view]
        call = RESAMPLES[name]
        theirs, ours = shape(sampled(dascore, dtype)), shape(sampled(dasrust, dtype))
        expected = outcome(call, theirs)
        if isinstance(expected, type):
            # a descending coordinate, which dascore refuses
            with pytest.raises(expected):
                computed(call, ours)
            return
        got, ran = computed(call, ours)
        dim = "distance" if name == "distance" else "time"
        axis = theirs.get_axis(dim)
        # float32 along any axis but the last stays scipy's
        assert ran == (dtype == "float64" or axis == theirs.ndim - 1)
        assert got.dtype == expected.dtype and got.shape == expected.shape
        assert got.strides == expected.strides
        eps = np.finfo(dtype).eps
        length = max(theirs.shape[axis], expected.shape[axis])
        lanes = [
            np.max(np.abs(x), axis=axis, keepdims=True) for x in (expected, theirs.data)
        ]
        bound = FFT_EPSILONS * np.log2(length) * eps * np.maximum(*lanes)
        assert np.all(np.abs(got - expected) <= bound)

    def test_overflow_is_scipys(self):
        """An FFT that would overflow runs scipy's, which stays finite."""
        data = np.array([2, -1, -1, 2, 0, -1, 2], dtype="float32") * np.float32(1e38)
        kwargs = dict(data=data, coords={"time": np.arange(7.0)}, dims=("time",))
        call = lambda p: p.resample(time=3, samples=True)  # noqa: E731
        matches(call, dascore.Patch(**kwargs), dasrust.Patch(**kwargs), run=False)

    def test_a_window_is_scipys(self):
        """A Fourier window runs scipy's resample."""
        call = lambda p: p.resample(time=0.02, window="hann")  # noqa: E731
        matches(
            call, sampled(dascore, "float64"), sampled(dasrust, "float64"), run=False
        )

    def test_chained(self, tmp_path):
        """Resampled and interpolated in one run on a file's unread patch."""
        sampled(dasrust, "float64").io.write(tmp_path / "a.h5", "dasdae")

        def call(patch):
            resampled = patch.resample(time=0.02)
            return resampled.interpolate(time=between(resampled)).mean("distance")

        counts = dasrust._engine.kernel_counts()
        got = np.asarray(call(dasrust.spool(tmp_path / "a.h5")[0]).data)
        after = dasrust._engine.kernel_counts()
        assert (
            after["runs"] - counts["runs"],
            after["bridged"] - counts["bridged"],
        ) == (1, 0)
        assert after["computed"] - counts["computed"] == 3
        expected = call(dascore.spool(tmp_path / "a.h5")[0]).data
        np.testing.assert_allclose(
            got, expected, rtol=0, atol=1e-9 * np.max(np.abs(expected))
        )


class TestPad:
    """numpy's constant pad, bit for bit; a step of a chain only."""

    def test_values_made_are_numpys(self):
        """On values already made it only copies, so numpy's kernel runs it."""
        call = lambda p: p.pad(time=(2, 3), samples=True)  # noqa: E731
        matches(
            call, sampled(dascore, "float64"), sampled(dasrust, "float64"), run=False
        )

    @pytest.mark.parametrize("value", [0, 1.5])
    @pytest.mark.parametrize(
        "widths", [{"time": (3, 5)}, {"distance": 2}, {"time": 4, "distance": (1, 0)}]
    )
    def test_chained(self, tmp_path, widths, value):
        """In one run on a file's unread patch, a pad along time in its jobs."""
        sampled(dasrust, "float32", rows=300, length=4000).io.write(
            tmp_path / "a.h5", "dasdae"
        )

        def call(patch):
            padded = patch.detrend("time", type="constant").pad(
                **widths, samples=True, constant_values=value
            )
            return padded.normalize("distance")

        counts = dasrust._engine.kernel_counts()
        got = np.asarray(call(dasrust.spool(tmp_path / "a.h5")[0]).data)
        after = {k: v - counts[k] for k, v in dasrust._engine.kernel_counts().items()}
        assert (after["runs"], after["bridged"], after["computed"]) == (1, 0, 3)
        # cut along distance; a pad along time alone lands in the jobs' output
        assert after["jobs"] > 0
        expected = call(dascore.spool(tmp_path / "a.h5")[0]).data
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)
