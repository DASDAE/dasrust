"""
Windows on the daso3 backend: an operation run in each window and blended,
`apply`, the window reductions and `rolling` give what dascore's numpy
backend gives, their data daso3 arrays; the forms the engine computes, bit
for bit or within their stated bounds.
"""

import dascore
import numpy as np
import pytest
from dascore.utils.identity import operation_context

import daso3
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
    fn(dc) as `on_backend`'s, daso3's data held within `epsilons` of the
    data's dtype times their largest magnitude of dascore's, and then
    compared as dascore's.
    """

    def run(dc):
        patch = make(dc)
        if dc is not daso3:
            return call(patch)
        out = checked(call(patch.set_backend("daso3")))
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
    """Each window form on the daso3 backend, as on dascore's numpy one."""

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
        got, ran = computed(call, signal(daso3, 300, dtype))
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
        got, ran = computed(call, signal(daso3, 300, "float64").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, call(theirs).data)

    def test_outer_axis_is_numpys(self):
        """A blend along an axis that is not innermost runs dascore's kernel."""

        def call(p):
            return p.window(distance=4, samples=True).demean("distance")

        expected = call(signal(dascore, 300, "float64")).data
        got, ran = computed(call, signal(daso3, 300, "float64"))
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
        got, ran = computed(call, signal(daso3, 1001, dtype))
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
        got, ran = computed(call, signal(daso3, 300, "float32").new(data=data))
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
        ours = signal(daso3, 300, "float64")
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
        got, ran = computed(call, signal(daso3, 300, "float64"))
        assert not ran
        np.testing.assert_array_equal(got, expected)
