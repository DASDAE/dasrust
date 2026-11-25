"""
The gate subset on daso3's array backend: each gate function, run on a
patch put on the `daso3` backend, gives what dascore's numpy backend gives,
its data a daso3 array read alike through numpy and through Arrow: bit for
bit, except a linear detrend and the transforms, held to their stated bounds.
"""

import dascore
import numpy as np
import pyarrow as pa
import pytest
from dascore.utils.identity import operation_context

import daso3
from boundary import both
from proc.signal_cases import build_signal, signal_case
from proc.test_gate import CASES, SEEDS
from test_kernels import DETREND_EPSILONS
from test_spectral import FFT_EPSILONS

# The forms whose engine kernel is held to a bound rather than to dascore's
# bits: a linear detrend (test_kernels.py states why), and the transforms
# (test_spectral.py), in epsilons times log2 of the longest axis.
DETRENDS = frozenset({("detrend", "linear"), ("detrend", "other")})
TRANSFORMS = frozenset({"dft", "idft", "hilbert", "envelope"})


def bound_of(name, form):
    """The kind of bound a form is held to, None for dascore's bits."""
    if (name, form) in DETRENDS:
        return "detrend"
    return "fft" if name in TRANSFORMS else None


def read_by_arrow(data) -> np.ndarray | None:
    """The values Arrow reads, or None where Arrow has no type for them."""
    try:
        array = pa.array(data)
    except TypeError:
        return None
    if isinstance(array, pa.FixedShapeTensorArray):
        return array.to_numpy_ndarray()
    return array.to_numpy(zero_copy_only=False).reshape(data.shape)


def checked(out):
    """daso3's result, its arrays checked, as a patch of no backend."""
    if not isinstance(out, dascore.Patch):
        return out
    assert type(out.data) is daso3.Array
    assert out.backend.name == "daso3"
    values = np.asarray(out.data)
    assert not values.flags.writeable
    by_arrow = read_by_arrow(out.data)
    if by_arrow is not None:
        np.testing.assert_array_equal(by_arrow, values)
    else:
        assert values.dtype.kind in "cOV"
    return out.set_backend(None)


def bounded(out, reference, kind):
    """The engine's result, within the bound of numpy's, holding numpy's data."""
    got, expected = np.asarray(out.data), np.asarray(reference.data)
    finite = np.isfinite(expected)
    scale = np.max(np.abs(expected[finite]), initial=0.0)
    epsilons = DETREND_EPSILONS
    if kind == "fft":
        epsilons = FFT_EPSILONS * max(1.0, np.log2(max(expected.shape)))
    bound = epsilons * np.finfo(expected.dtype).eps * scale
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got[~finite], expected[~finite])
    assert np.all(np.abs(got[finite] - expected[finite]) <= bound)
    # inside an operation, so the attrs still describe the data
    with operation_context():
        return out.update(data=reference.data)


def on_backend(call, make, bound=None):
    """
    fn(dc) running `call` on `make(dc)`, put on the daso3 backend for daso3;
    with a `bound`, daso3's data are held to that bound of numpy's and then
    compared as numpy's.
    """

    def run(dc):
        patch = make(dc)
        if dc is not daso3:
            return call(patch)
        out = checked(call(patch.set_backend("daso3")))
        return bounded(out, call(patch), bound) if bound else out

    return run


class TestBackendGate:
    """Each gate function, in each of its forms, on the daso3 backend."""

    @pytest.mark.parametrize("number", SEEDS)
    @pytest.mark.parametrize(("name", "form", "call"), CASES)
    def test_form(self, name, form, call, number):
        """One form of one gate function on one generated patch."""
        case = signal_case(number)
        bound = bound_of(name, form)
        both(on_backend(call, lambda dc: build_signal(dc, case), bound))

    @pytest.mark.parametrize(("name", "form", "call"), CASES)
    def test_example(self, name, form, call):
        """One form of one gate function on the example patch."""
        bound = bound_of(name, form)
        both(on_backend(call, lambda dc: dc.get_example_patch(), bound))
