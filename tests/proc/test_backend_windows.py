"""
Windows on the dasrust backend: an operation run in each window and blended,
`apply`, the window reductions and `rolling` give what dascore's numpy
backend gives, their data dasrust arrays; the forms the engine computes, bit
for bit or within their stated bounds.
"""

import dascore
import numpy as np
import pytest
from dascore.extensions import operation_context

import dasrust
from boundary import both
from proc.signal_cases import build_signal, signal_case
from proc.test_backend_gate import checked, on_backend
from test_kernels import DETREND_EPSILONS, computed, signal


def _scaled(tiles):
    """Each window scaled to unit root mean square, as gain control does."""
    rms = np.sqrt(np.mean(np.asarray(tiles.data) ** 2)) or 1.0
    return tiles.update(data=np.asarray(tiles.data) / rms)


FORMS = {
    "detrend": lambda p: p.window(time=8, samples=True).detrend("time"),
    "taper": lambda p: p.window(time=8, samples=True).taper(time=0.1),
    "mean": lambda p: p.window(time=8, samples=True).mean(),
    "max": lambda p: p.window(time=8, step=4, samples=True).max(),
    "std": lambda p: p.window(time=8, step=4, ends="drop", samples=True).std(),
    "reduce": lambda p: p.window(time=8, samples=True).reduce(np.percentile, 80),
    "apply": lambda p: p.window(time=8, samples=True).apply(_scaled),
    "rolling": lambda p: p.rolling(time=4, samples=True).mean(),
    "rolling_step": lambda p: p.rolling(time=4, step=2, samples=True).max(),
}


def window_bound(size, data, total=False):
    """
    How far a window's mean (or with `total`, its sum) may lie from
    dascore's: the engine sums in float64 with its roundings carried, where
    dascore sums in the data's dtype (pairwise) or keeps pandas' running
    sums, so within log2 of the window's length plus three epsilons of the
    data's dtype times its largest magnitude, for a mean; a sum, the
    window's length times that.
    """
    data = np.asarray(data)
    magnitude = np.max(np.abs(data[np.isfinite(data)]), initial=0.0)
    epsilons = np.log2(size) + 3
    return epsilons * np.finfo(data.dtype).eps * magnitude * (size if total else 1)


# The forms the engine computes within a bound of dascore's rather than to
# its bits, as epsilons of the data's dtype times its largest magnitude: a
# linear detrend in each window (as `test_kernels.py` bounds it), and the
# window means of eight samples (`window_bound`).
BOUNDS = {"detrend": DETREND_EPSILONS, "mean": np.log2(8) + 3}


def within(call, make, epsilons):
    """
    fn(dc) as `on_backend`'s, dasrust's data held within `epsilons` of the
    data's dtype times their largest magnitude of dascore's, and then
    compared as dascore's.
    """

    def run(dc):
        patch = make(dc)
        if dc is not dasrust:
            return call(patch)
        out = checked(call(patch.set_backend("dasrust")))
        expected = call(patch)
        got, want = np.asarray(out.data), np.asarray(expected.data)
        data = np.asarray(patch.data)
        eps = np.finfo(data.dtype).eps if data.dtype.kind == "f" else 0.0
        magnitudes = np.abs(data[np.isfinite(data)])
        bound = epsilons * eps * np.max(magnitudes, initial=0.0)
        finite = np.isfinite(want)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got[~finite], want[~finite])
        assert np.all(np.abs(got[finite] - want[finite]) <= bound)
        # inside an operation, so the attrs still describe the data
        with operation_context():
            return out.update(data=expected.data)

    return run


class TestBackendWindows:
    """Each window form on the dasrust backend, as on dascore's numpy one."""

    @pytest.mark.parametrize("number", range(4))
    @pytest.mark.parametrize("form", FORMS)
    def test_form(self, form, number):
        """One window form on one generated patch."""
        case = signal_case(number)

        def make(dc):
            return build_signal(dc, case)

        if form in BOUNDS:
            both(within(FORMS[form], make, BOUNDS[form]))
        else:
            both(on_backend(FORMS[form], make))


# Window forms the engine computes, each with the bound it holds to, in
# epsilons of the data's dtype times its largest magnitude: 0 where it
# gives dascore's bits.
ENGINE = {
    "demean": (lambda p: p.window(time=16, samples=True).demean("time"), 0),
    "normalize": (lambda p: p.window(time=16, samples=True).normalize("time"), 0),
    "standardize": (
        lambda p: p.window(time=16, overlap=8, samples=True).standardize("time"),
        0,
    ),
    "detrend": (
        lambda p: p.window(time=16, samples=True).detrend("time"),
        DETREND_EPSILONS,
    ),
    "mean": (lambda p: p.window(time=16, samples=True).mean(), np.log2(16) + 3),
    "sum": (lambda p: p.window(time=16, samples=True).sum(), 16 * 7),
    "max": (lambda p: p.window(time=16, step=4, align="right", samples=True).max(), 0),
    "min": (lambda p: p.window(time=16, ends="drop", samples=True).min(), 0),
    "partial": (
        lambda p: p.window(time=16, ends="partial", samples=True).mean(),
        np.log2(16) + 3,
    ),
    "long": (lambda p: p.window(time=200, samples=True).mean(), np.log2(200) + 3),
}


class TestEngineWindows:
    """The window forms the engine computes, held to their bounds."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("form", ENGINE)
    def test_form(self, form, dtype):
        """The engine runs the form and gives dascore's values, or within bound."""
        call, epsilons = ENGINE[form]
        expected = call(signal(dascore, 300, dtype)).data
        got, ran = computed(call, signal(dasrust, 300, dtype))
        assert ran and got.dtype == expected.dtype and got.shape == expected.shape
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(got[~finite], expected[~finite])
        scale = np.max(np.abs(signal(dascore, 300, dtype).data))
        bound = epsilons * np.finfo(dtype).eps * scale
        assert np.all(np.abs(got[finite] - expected[finite]) <= bound)

    @pytest.mark.parametrize("form", ["detrend", "mean"])
    def test_nan_is_numpys(self, form):
        """Data holding NaN run dascore's numpy kernels, their rules and values."""
        call, _ = ENGINE[form]
        data = signal(dascore, 300, "float64").data.copy()
        data[2, 40] = np.nan
        theirs = signal(dascore, 300, "float64").new(data=data)
        got, ran = computed(call, signal(dasrust, 300, "float64").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, call(theirs).data)

    def test_outer_axis_is_numpys(self):
        """A blend along an axis that is not innermost runs dascore's kernel."""

        def call(p):
            return p.window(distance=4, samples=True).demean("distance")

        expected = call(signal(dascore, 300, "float64")).data
        got, ran = computed(call, signal(dasrust, 300, "float64"))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    # windows far enough apart are each read whole, closer ones from the
    # runs: shorter steps than windows, equal and longer, incomplete ends,
    # windows past a block of the read, a short step, and lanes along
    # distance (strided)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", ["max", "min"])
    @pytest.mark.parametrize(
        "window",
        [
            {"time": 16, "step": 4},
            {"time": 16, "step": 16},
            {"time": 8, "step": 12},
            {"time": 16, "step": 5, "ends": "partial"},
            {"time": 16, "step": 6, "ends": "drop", "align": "right"},
            {"time": 200, "step": 100},
            {"time": 200, "step": 20},
            {"time": 200, "step": 2},
            {"distance": 4, "step": 2},
        ],
    )
    def test_stepped_extremes(self, window, name, dtype):
        """Stepped window extremes are dascore's exactly."""

        def call(p):
            return getattr(p.window(samples=True, **window), name)()

        expected = call(signal(dascore, 1001, dtype)).data
        got, ran = computed(call, signal(dasrust, 1001, dtype))
        assert ran and got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    @pytest.mark.parametrize("name", ["max", "min"])
    def test_stepped_extremes_not_finite(self, name, value):
        """Stepped extremes of data not finite are numpy's, as its NaN rules."""

        def call(p):
            return getattr(p.window(time=16, step=8, samples=True), name)()

        data = signal(dascore, 300, "float32").data.copy()
        data[2, 40] = value
        expected = call(signal(dascore, 300, "float32").new(data=data)).data
        got, ran = computed(call, signal(dasrust, 300, "float32").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    # read whole (a step of 8) and from the runs (a step of 1)
    @pytest.mark.parametrize("step", [8, 1])
    @pytest.mark.parametrize("name", ["max", "min"])
    def test_extremes_of_signed_zeros(self, name, step):
        """
        A window whose extreme is zero gives dascore's zero, signed as it
        is: a window holding zeros of both signs is numpy's.
        """

        def call(p):
            return getattr(p.window(time=16, step=step, samples=True), name)()

        data = signal(dascore, 300, "float64").data.copy()
        sign = -1.0 if name == "max" else 1.0
        data[:, 32:48] = sign * np.abs(data[:, 32:48])
        data[1, 40] = -0.0
        data[2, 40], data[2, 42] = 0.0, -0.0
        data[3, 40], data[3, 42] = -0.0, 0.0
        expected = call(signal(dascore, 300, "float64").new(data=data)).data
        one_sign = data.copy()
        one_sign[2:4, 32:48] = sign
        ours = signal(dasrust, 300, "float64")
        got, ran = computed(call, ours.new(data=data))
        assert not ran
        np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))
        theirs = call(signal(dascore, 300, "float64").new(data=one_sign)).data
        got, ran = computed(call, ours.new(data=one_sign))
        assert ran
        np.testing.assert_array_equal(got, theirs)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(theirs))

    def test_stepped_sum_is_numpys(self):
        """A sum of windows a step apart is numpy's, which sums a few faster."""

        def call(p):
            return p.window(time=16, step=4, samples=True).sum()

        expected = call(signal(dascore, 300, "float64")).data
        got, ran = computed(call, signal(dasrust, 300, "float64"))
        assert not ran
        np.testing.assert_array_equal(got, expected)


def rows(dc, dtype, seed=0, shape=(60, 300)):
    """A patch of distances by times, for windows along distance."""
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal(shape) * 100 + 3).astype(dtype)
    coords = {
        "distance": np.arange(float(shape[0])),
        "time": np.arange(shape[1]) * 0.01,
    }
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


# Windows along distance, strided in memory, reduced a row at a time, with
# the bound each holds to (as `ENGINE`): sums and means of windows read
# whole across rows are numpy's, from the runs (windows of 24 samples or
# more a step of one) within `window_bound`'s; extremes are exact either way.
ACROSS = {
    "mean_32": ({"distance": 32}, "mean", np.log2(32) + 3),
    "sum_30": ({"distance": 30}, "sum", 30 * (np.log2(30) + 3)),
    "mean_32_partial": ({"distance": 32, "ends": "partial"}, "mean", np.log2(32) + 3),
    "mean_16": ({"distance": 16}, "mean", 0),
    "mean_16_partial": ({"distance": 16, "ends": "partial"}, "mean", 0),
    "mean_3": ({"distance": 3}, "mean", 0),
    "sum_2_right": ({"distance": 2, "align": "right"}, "sum", 0),
    "mean_8_4": ({"distance": 8, "step": 4}, "mean", 0),
    "sum_20_10": ({"distance": 20, "step": 10, "ends": "partial"}, "sum", 0),
    "mean_12_5_drop": ({"distance": 12, "step": 5, "ends": "drop"}, "mean", 0),
    "max_16": ({"distance": 16}, "max", 0),
    "min_16_partial": ({"distance": 16, "ends": "partial"}, "min", 0),
    "max_20_4_partial": ({"distance": 20, "step": 4, "ends": "partial"}, "max", 0),
    "max_20_10": ({"distance": 20, "step": 10}, "max", 0),
    "min_5_12": ({"distance": 5, "step": 12, "align": "right"}, "min", 0),
    "max_7_3_drop": ({"distance": 7, "step": 3, "ends": "drop"}, "max", 0),
}


class TestAcrossRows:
    """Window reductions along an axis strided in memory, a row at a time."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("form", ACROSS)
    def test_form(self, form, dtype):
        """The engine runs the form: dascore's values, or within bound."""
        window, name, epsilons = ACROSS[form]

        def call(p):
            return getattr(p.window(samples=True, **window), name)()

        expected = call(rows(dascore, dtype)).data
        got, ran = computed(call, rows(dasrust, dtype))
        assert ran and got.dtype == expected.dtype and got.shape == expected.shape
        if not epsilons:
            np.testing.assert_array_equal(got, expected)
            return
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(got[~finite], expected[~finite])
        scale = np.max(np.abs(rows(dascore, dtype).data))
        bound = epsilons * np.finfo(dtype).eps * scale
        assert np.all(np.abs(got[finite] - expected[finite]) <= bound)

    @pytest.mark.parametrize("form", ["mean_32", "mean_16", "max_16", "max_20_10"])
    def test_in_parts(self, form):
        """A patch large enough to split across the pool gives the same."""
        window, name, epsilons = ACROSS[form]

        def call(p):
            return getattr(p.window(samples=True, **window), name)()

        shape = (200, 700)
        expected = call(rows(dascore, "float32", shape=shape)).data
        got, ran = computed(call, rows(dasrust, "float32", shape=shape))
        assert ran
        scale = np.max(np.abs(rows(dascore, "float32", shape=shape).data))
        bound = epsilons * np.finfo(np.float32).eps * scale
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(got[~finite], expected[~finite])
        assert np.all(np.abs(got[finite] - expected[finite]) <= bound)

    def test_stepped_sum_from_runs_is_numpys(self):
        """A stepped sum whose windows the runs would take stays numpy's."""

        def call(p):
            return p.window(distance=50, step=2, samples=True).mean()

        expected = call(rows(dascore, "float64")).data
        got, ran = computed(call, rows(dasrust, "float64"))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("name", ["mean", "sum"])
    @pytest.mark.parametrize("ends", ["pad", "partial", "drop"])
    def test_stepped_sum_in_another_layout(self, ends, name):
        """
        A stepped sum along distance whose output rows do not lie as its
        data's (a transposed patch, its incomplete windows kept) is numpy's,
        not the lanes' runs; one whose rows do is read whole.
        """
        data = np.full((1001, 2, 2), 1.0001, np.float32).transpose(0, 2, 1)
        dims = ("distance", "time", "other")
        coords = {d: np.arange(float(n)) for d, n in zip(dims, data.shape)}

        def call(p):
            window = p.window(distance=1000, step=50, ends=ends, samples=True)
            return getattr(window, name)()

        expected = call(dascore.Patch(data=data, coords=coords, dims=dims)).data
        got, ran = computed(call, dasrust.Patch(data=data, coords=coords, dims=dims))
        assert ran == (ends == "drop")
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize(
        "name, size", [("max", 3), ("max", 16), ("mean", 16), ("mean", 32)]
    )
    def test_nan_is_numpys(self, name, size):
        """Data holding NaN are numpy's, read whole or from the runs."""

        def call(p):
            return getattr(p.window(distance=size, samples=True), name)()

        data = rows(dascore, "float32").data.copy()
        data[30, 40] = np.nan
        expected = call(rows(dascore, "float32").new(data=data)).data
        got, ran = computed(call, rows(dasrust, "float32").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("step", [10, 1])
    def test_signed_zeros(self, step):
        """A zero extreme of a window holding zeros of both signs is numpy's."""

        def call(p):
            return p.window(distance=16, step=step, samples=True).max()

        data = -np.abs(rows(dascore, "float64").data)
        data[20, 40], data[22, 40] = 0.0, -0.0
        expected = call(rows(dascore, "float64").new(data=data)).data
        got, ran = computed(call, rows(dasrust, "float64").new(data=data))
        assert not ran
        np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))
        data = data.copy()
        data[22, 40] = 0.0
        expected = call(rows(dascore, "float64").new(data=data)).data
        got, ran = computed(call, rows(dasrust, "float64").new(data=data))
        assert ran
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))

    @pytest.mark.parametrize("size, step", [(4, 2), (30, 1)])
    def test_overflow_is_numpys(self, size, step):
        """float32 sums past the dtype are numpy's, its warning included."""

        def call(p):
            return p.window(distance=size, step=step, samples=True).sum()

        data = np.full((60, 300), 2e38, dtype=np.float32)
        theirs = rows(dascore, "float32").new(data=data)
        with pytest.warns(RuntimeWarning, match="overflow"):
            expected = call(theirs).data
        with pytest.warns(RuntimeWarning, match="overflow"):
            got, ran = computed(call, rows(dasrust, "float32").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)
