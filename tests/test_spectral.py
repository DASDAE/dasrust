"""
Transforms in the engine (realfft and rustfft): dft and idft of one axis,
hilbert and envelope. dascore plans each, its Pad included; the engine
transforms each lane. rustfft orders its butterflies otherwise than scipy's
pocketfft, so the results are within a stated bound, not bit for bit.
"""

import dascore
import numpy as np
import pytest

import dasrust
from test_kernels import VIEWS, computed, signal

# Each sample within this many epsilons of the dtype, times log2 of the
# transform's length, times the largest magnitude in its lane of dascore's
# result.
FFT_EPSILONS = 4

TRANSFORMS = {
    "hilbert": lambda p: p.hilbert("time"),
    "envelope": lambda p: p.envelope("time"),
    "dft": lambda p: p.dft("time"),
    "dft_real": lambda p: p.dft("time", real=True),
    "dft_unpadded": lambda p: p.dft("time", real=True, pad=False),
    "dft_distance": lambda p: p.dft("distance"),
    "idft": lambda p: p.dft("time").idft(),
    "idft_real": lambda p: p.dft("time", real=True).idft(),
    "idft_unpadded": lambda p: p.dft("time", pad=False).idft(),
}


def scipys(name, dtype, axis, ndim):
    """
    Whether the engine leaves the transform to scipy: a float32 spectrum
    one-sided, or along any axis but the last (scipy's quicker there).
    """
    one_sided = name in ("dft_real", "dft_unpadded")
    return (
        dtype == "float32"
        and name.startswith("dft")
        and (one_sided or axis != ndim - 1)
    )


def within(got, expected, axis, length):
    """Whether each sample is within the bound of dascore's."""
    eps = np.finfo(np.real(expected).dtype).eps
    scale = np.max(np.abs(expected), axis=axis, keepdims=True)
    bound = FFT_EPSILONS * max(np.log2(length), 1) * eps * scale
    return np.all(np.abs(got - expected) <= bound)


class TestTransforms:
    """The engine's transforms are within the bound of dascore's."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("length", [1, 2, 9, 300, 1001])
    @pytest.mark.parametrize("name", TRANSFORMS)
    def test_within_bound(self, name, length, dtype, view):
        """The dtype, shape and coordinates dascore gives; values within the bound."""
        call, shape = TRANSFORMS[name], VIEWS[view]
        if view == "selected" and length < 3:
            pytest.skip("nothing left to select")
        theirs = shape(signal(dascore, length, dtype))
        try:
            expected = call(theirs)
        except Exception as error:
            with pytest.raises(type(error)):
                computed(call, shape(signal(dasrust, length, dtype)))
            return
        ours = shape(signal(dasrust, length, dtype))
        got, ran = computed(call, ours)
        dim = "distance" if name == "dft_distance" else "time"
        axis = theirs.get_axis(dim)
        assert ran != scipys(name, dtype, axis, theirs.ndim)
        assert got.dtype == expected.dtype and got.shape == expected.shape
        # the metadata are dascore's, as dasrust's numpy backend gives them
        out, numpys = call(ours.set_backend("dasrust")), call(ours)
        assert out.coords == numpys.coords and out.dims == numpys.dims
        assert within(got, expected.data, axis, theirs.shape[axis])
