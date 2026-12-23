"""
The engine's K7 smoothing: `median_filter`, `hampel_filter`,
`gaussian_filter`, `savgol_filter` and `notch_filter`.
Each gives dascore's result bit for bit, float32 and float64, on every
view, a zero's sign included, but `savgol_filter`'s refitted ends in its
default mode (within the bound in `docs/deviations.md`) and the sign of a
zero in the approximate `hampel_filter`; chained, in one engine call.
"""

import dascore
import numpy as np
import pytest

import dasrust
from test_filters import outcome
from test_kernels import VIEWS, computed
from test_steps import matches


def record(dc, dtype, rows=20, length=200, zeros=True):
    """A record, distance by time at 1 kHz, a fifth of it zeros of both signs."""
    rng = np.random.default_rng(rows + length)
    data = rng.standard_normal((rows, length)) * 100 + 3
    if zeros:
        data[:, : length // 5] *= 0.0
    data[rows // 2, length // 2] = 5000.0  # a spike
    coords = {"distance": np.arange(rows) * 2.0, "time": np.arange(length) * 0.001}
    return dc.Patch(data=data.astype(dtype), coords=coords, dims=("distance", "time"))


S = {"samples": True}
EXACT = {
    "median": lambda p: p.median_filter(time=5, **S),
    "median_both": lambda p: p.median_filter(time=5, distance=3, **S),
    "median_even": lambda p: p.median_filter(time=4, distance=2, **S),
    "median_constant": lambda p: p.median_filter(
        time=3, distance=3, mode="constant", cval=1.5, **S
    ),
    "median_nearest": lambda p: p.median_filter(distance=5, mode="nearest", **S),
    "median_mirror": lambda p: p.median_filter(time=7, mode="mirror", **S),
    "median_wrap": lambda p: p.median_filter(time=3, distance=3, mode="wrap", **S),
    "hampel_exact": lambda p: p.hampel_filter(
        time=5, distance=3, threshold=3, approximate=False, **S
    ),
    "gaussian": lambda p: p.gaussian_filter(time=2.5, **S),
    "gaussian_both": lambda p: p.gaussian_filter(time=1.5, distance=0.8, **S),
    "gaussian_constant": lambda p: p.gaussian_filter(
        time=2, mode="constant", cval=0.25, truncate=3.0, **S
    ),
    "savgol_nearest": lambda p: p.savgol_filter(
        polyorder=3, time=11, mode="nearest", **S
    ),
    "savgol_mirror": lambda p: p.savgol_filter(
        polyorder=2, distance=5, mode="mirror", **S
    ),
    "notch": lambda p: p.notch_filter(time=60, q=30),
    "notch_both": lambda p: p.notch_filter(time=60, distance=0.1, q=10),
}
# approximately, dascore's moving median along each axis in turn
HAMPEL = {
    "hampel": lambda p: p.hampel_filter(time=5, distance=3, threshold=3, **S),
    "hampel_time": lambda p: p.hampel_filter(time=7, threshold=3.5, **S),
}
# the default mode refits each end, within the bound
FITTED = {
    "savgol_1": lambda p: p.savgol_filter(polyorder=1, time=5, **S),
    "savgol_2": lambda p: p.savgol_filter(polyorder=2, time=9, **S),
    "savgol_3": lambda p: p.savgol_filter(polyorder=3, time=11, **S),
}


def scaled(dc):
    """A record whose rows span twelve decades of magnitude, no zeros."""
    patch = record(dc, "float64", zeros=False)
    gains = 10.0 ** np.linspace(-6, 6, patch.shape[0])[:, None]
    return patch.new(data=patch.data * gains)


def within_fit(got, expected, data, window):
    """The refitted ends' bound: 512 epsilons of float64 times the largest
    magnitude in each lane's end window; the rest exact. Lanes along the
    last axis.
    """
    assert got.dtype == expected.dtype and got.shape == expected.shape
    half, eps = window // 2, np.finfo(np.float64).eps
    for end, cut in (
        (slice(None, half), slice(None, window)),
        (slice(-half, None), slice(-window, None)),
    ):
        scale = np.max(np.abs(data[..., cut]), axis=-1, keepdims=True)
        assert np.all(np.abs(got[..., end] - expected[..., end]) <= 512 * eps * scale)
    np.testing.assert_array_equal(got[..., half:-half], expected[..., half:-half])


class TestExact:
    """Each filter is dascore's, sample for sample."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", EXACT)
    def test_matches(self, name, dtype, view):
        """The values, signs, dtype and shape dascore gives, run by the engine."""
        shape = VIEWS[view]
        matches(
            EXACT[name], shape(record(dascore, dtype)), shape(record(dasrust, dtype))
        )

    @pytest.mark.parametrize("name", ["median", "hampel_exact", "gaussian", "notch"])
    def test_nan_is_numpys(self, name):
        """Data holding NaN run dascore's kernel."""
        data = record(dascore, "float64").data.copy()
        data[3, 40] = np.nan
        expected = outcome(EXACT[name], record(dascore, "float64").new(data=data))
        got, ran = computed(EXACT[name], record(dasrust, "float64").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("axes", [2, 3])
    def test_median_of_a_wide_or_deep_window(self, axes):
        """
        A window of 25 samples, kept sorted by bisection as it moves, and one
        over three axes, each gathered in scipy's order.
        """

        def deep(dc):
            patch = record(dc, "float64", rows=6, length=40)
            if axes == 2:
                return patch
            data = np.stack([patch.data, -patch.data[::-1]], axis=-1)
            coords = {**patch.coords.coord_map, "channel": np.arange(2)}
            return dc.Patch(data=data, coords=coords, dims=(*patch.dims, "channel"))

        size = {"time": 5, "distance": 5} if axes == 2 else {"time": 3, "channel": 3}
        call = lambda p: p.median_filter(**size, **S)  # noqa: E731
        matches(call, deep(dascore), deep(dasrust))

    def test_sobel_is_scipys(self):
        """The Sobel gradient's two short correlations lose to scipy's at one thread."""
        call = lambda p: p.sobel_filter("time")  # noqa: E731
        matches(call, record(dascore, "float64"), record(dasrust, "float64"), run=False)

    def test_short_lanes_are_scipys(self):
        """A notch along lanes no longer than its extension raises scipy's error."""
        call = lambda p: p.notch_filter(distance=0.1, q=10)  # noqa: E731
        matches(
            call, record(dascore, "float64", rows=8), record(dasrust, "float64", rows=8)
        )


class TestHampel:
    """The approximate despiking, dascore's moving medians in turn."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", HAMPEL)
    def test_matches(self, name, dtype, view):
        """The values dascore gives, run by the engine."""
        shape = VIEWS[view]
        theirs = shape(record(dascore, dtype, zeros=False))
        ours = shape(record(dasrust, dtype, zeros=False))
        matches(HAMPEL[name], theirs, ours)

    def test_a_zero_median(self):
        """An outlier replaced by a zero median, which may have either sign."""
        call = HAMPEL["hampel_time"]
        expected = outcome(call, record(dascore, "float64"))
        got, ran = computed(call, record(dasrust, "float64"))
        assert ran
        np.testing.assert_array_equal(got, expected)


class TestFitted:
    """`savgol_filter`'s default mode: the middle exact, the ends bounded."""

    @pytest.mark.parametrize("view", ["whole", "selected", "flipped"])
    @pytest.mark.parametrize("name", FITTED)
    def test_within_bound(self, name, view):
        """Within each end window's bound, lanes of every magnitude."""
        shape = VIEWS[view]
        data = shape(scaled(dascore)).data
        expected = FITTED[name](shape(scaled(dascore))).data
        got, ran = computed(FITTED[name], shape(scaled(dasrust)))
        assert ran
        window = {"savgol_1": 5, "savgol_2": 9, "savgol_3": 11}[name]
        within_fit(got, expected, data, window)

    def test_transposed(self):
        """Lanes along the first axis, as the second of a transposed patch."""
        call = FITTED["savgol_3"]
        data = scaled(dascore).data
        expected = call(scaled(dascore).transpose("time", "distance")).data
        got, ran = computed(call, scaled(dasrust).transpose("time", "distance"))
        assert ran
        within_fit(got.T, expected.T, data, 11)

    def test_two_axes(self):
        """Along time, then along distance on its result, within the bound."""
        call = lambda p: p.savgol_filter(polyorder=2, time=9, distance=5, **S)  # noqa: E731
        expected = call(record(dascore, "float64")).data
        got, ran = computed(call, record(dasrust, "float64"))
        assert ran
        bound = 512 * np.finfo(np.float64).eps * np.max(np.abs(expected))
        assert np.all(np.abs(got - expected) <= bound)

    @pytest.mark.parametrize(
        "call",
        [
            FITTED["savgol_3"],
            lambda p: p.savgol_filter(polyorder=4, time=11, **S),
            lambda p: p.savgol_filter(polyorder=4, time=7, **S),
        ],
    )
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_float32_and_high_orders_are_scipys(self, call, dtype):
        """Float32 ends scipy refits in float32; an order past three is
        ill-conditioned (order four on seven samples was 651 epsilons off).
        """
        if call is FITTED["savgol_3"] and dtype == "float64":
            pytest.skip("the engine's")
        matches(call, record(dascore, dtype), record(dasrust, dtype), run=False)

    def test_huge_windows_are_scipys(self):
        """Samples near the float's limit overflow scipy's fit, as it reports."""
        data = np.full((20, 200), 1e308)
        call = FITTED["savgol_1"]
        expected = call(record(dascore, "float64").new(data=data)).data
        got, ran = computed(call, record(dasrust, "float64").new(data=data))
        assert not ran and np.isinf(expected).any()
        np.testing.assert_array_equal(got, expected)

    def test_long_windows_are_scipys(self):
        """A window longer than the lane raises scipy's error."""
        call = lambda p: p.savgol_filter(polyorder=2, distance=31, **S)  # noqa: E731
        matches(call, record(dascore, "float64"), record(dasrust, "float64"))


def test_a_negative_radius_is_scipys():
    """A truncation making the Gaussian's radius negative raises scipy's error."""
    call = lambda p: p.gaussian_filter(time=1, truncate=-10, **S)  # noqa: E731
    matches(call, record(dascore, "float64"), record(dasrust, "float64"))


@pytest.fixture(scope="module")
def record_file(tmp_path_factory):
    """A DASDAE file of a record, large enough to be cut into jobs."""
    out = tmp_path_factory.mktemp("smoothing") / "record.h5"
    record(dasrust, "float32", rows=200, length=6000).io.write(out, "dasdae")
    return out


def smoothed(patch):
    """Despiked and smoothed along time, then a gradient and a mean."""
    return (
        patch.detrend("time", type="constant")
        .hampel_filter(time=5, threshold=3, **S)
        .median_filter(time=3, **S)
        .gaussian_filter(time=2, **S)
        .savgol_filter(polyorder=2, time=7, mode="nearest", **S)
        .gaussian_filter(distance=1.5, **S)
        .mean("time")
    )


class TestChained:
    """The smoothing chains on a file's unread patch, in one run."""

    def test_one_run(self, record_file):
        """Seven steps in one engine call, those along time in jobs."""
        before = dasrust._engine.kernel_counts()
        values = np.asarray(smoothed(dasrust.spool(record_file)[0]).data)
        after = dasrust._engine.kernel_counts()
        done = {k: after[k] - before[k] for k in ("runs", "computed", "bridged")}
        assert done == {"runs": 1, "computed": 7, "bridged": 0}
        assert after["jobs"] > before["jobs"]
        expected = smoothed(dascore.spool(record_file)[0]).data
        assert values.dtype == expected.dtype
        np.testing.assert_array_equal(values, expected)

    @pytest.mark.parametrize("mode", ["reflect", "nearest", "constant", "wrap"])
    def test_sobel_along_distance(self, record_file, mode):
        """The Sobel gradient along distance chains, bit for bit; along time
        (the last axis) it is scipy's, the chain split at it, as it lost there.
        """
        steps = {"distance": (1, 3, 0), "time": (2, 2, 1)}
        for dim, counts in steps.items():

            def call(patch):
                demeaned = patch.detrend("time", type="constant")
                return demeaned.sobel_filter(dim, mode=mode).mean("distance")

            before = dasrust._engine.kernel_counts()
            values = np.asarray(call(dasrust.spool(record_file)[0]).data)
            after = {
                k: v - before[k] for k, v in dasrust._engine.kernel_counts().items()
            }
            assert (after["runs"], after["computed"], after["bridged"]) == counts
            expected = call(dascore.spool(record_file)[0]).data
            assert values.dtype == expected.dtype
            np.testing.assert_array_equal(values, expected)
