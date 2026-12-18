"""
The counterpart review's findings on K3 (`.scratch/review-k3`), each a case
that failed before its fix.
"""

import dascore
import numpy as np
import pytest

import dasrust
from proc.test_backend_gate import bounded
from test_chains import lazy, path  # noqa: F401
from test_spectral import FFT_EPSILONS


def patch(dc, data, step=0.01):
    """A one-channel patch of `data` along time."""
    coords = {"distance": np.arange(1.0), "time": np.arange(data.size) * step}
    return dc.Patch(data=data[None, :], coords=coords, dims=("distance", "time"))


def within(got, expected):
    """Each sample within the FFT bound of dascore's, by its lane's scale."""
    eps = np.finfo(np.real(expected).dtype).eps
    scale = np.max(np.abs(expected), axis=-1, keepdims=True)
    bound = FFT_EPSILONS * max(1.0, np.log2(expected.shape[-1])) * eps * scale
    return np.all(np.abs(got - expected) <= bound)


class TestComplexFilter:
    """A filter of complex data is scipy's, never chained as the engine's."""

    def test_lazy_analytic_signal_filtered(self, path):  # noqa: F811
        """The analytic signal filtered: complex128, as eager gives it."""

        def call(p):
            return p.hilbert("time").pass_filter(time=(2, 50))

        values = np.asarray(call(lazy(path)).data)
        eager = np.asarray(call(dasrust.read(path)[0].set_backend("dasrust")).data)
        assert values.dtype == eager.dtype == np.complex128
        np.testing.assert_array_equal(values, eager)


class TestSmallValues:
    """Values near the floats' floor stay within the bound of scipy's."""

    def test_envelope_of_tiny_samples(self):
        """A sum of squares below the normal floats takes `hypot`."""
        data = (np.arange(8) % 2 + 1).astype(np.float32) * np.float32(1e-22)
        expected = patch(dascore, data).envelope("time").data
        got = np.asarray(
            patch(dasrust, data).set_backend("dasrust").envelope("time").data
        )
        assert within(got, expected)

    @pytest.mark.parametrize(
        ("value", "dtype"), [(1e-30, "float32"), (1e-300, "float64")]
    )
    def test_spectrum_scaled_after(self, value, dtype):
        """The step scales the spectrum, so a tiny sum is not lost first."""
        data = np.full(8, value, dtype=dtype)
        theirs = patch(dascore, data, step=1e-16 if dtype == "float32" else 1e-24)
        ours = patch(dasrust, data, step=1e-16 if dtype == "float32" else 1e-24)
        expected = theirs.dft("time", pad=False).data
        got = np.asarray(ours.set_backend("dasrust").dft("time", pad=False).data)
        assert np.abs(expected).max() > 0
        assert within(got, expected)


class TestGateBound:
    """The gate holds each transformed lane to its own scale."""

    def test_small_lane_beside_a_large_one(self):
        """A lane of ones beside one of 1e12 cannot hide an error of 1e-4."""
        data = np.ones((2, 8), dtype=np.complex128)
        data[0] = 1e12
        coords = {"distance": np.arange(2.0), "time": np.arange(8) * 0.01}
        reference = dascore.Patch(data=data, coords=coords, dims=("distance", "time"))
        off = data.copy()
        off[1, 3] += 1e-4
        out = dascore.Patch(data=off, coords=coords, dims=("distance", "time"))
        with pytest.raises(AssertionError):
            bounded(out, reference, "fft-time", reference)
