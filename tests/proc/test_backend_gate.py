"""
The gate subset on dasrust's array backend: each gate function, run on a
patch put on the `dasrust` backend, gives what dascore's numpy backend gives,
its data a dasrust array read alike through numpy and through Arrow: bit for
bit, except a linear detrend and the transforms, held to their stated bounds.
"""

import warnings

import dascore
import numpy as np
import pyarrow as pa
import pytest
from dascore.extensions import operation_context

import dasrust
from boundary import both
from proc.signal_cases import build_signal, signal_case
from proc.test_gate import CASES, SEEDS
from test_kernels import DETREND_EPSILONS
from test_spectral import FFT_EPSILONS

# The forms whose engine kernel is held to a bound rather than to dascore's
# bits: a linear detrend (test_kernels.py states why), and the transforms
# and resampling (test_spectral.py, test_resampling.py), each lane along the
# transformed axis by its own largest magnitude and length.
DETRENDS = frozenset({("detrend", "linear"), ("detrend", "other")})
TRANSFORMS = frozenset({"dft", "idft", "hilbert", "envelope"})


def bound_of(name, form):
    """The kind of bound a form is held to, None for dascore's bits."""
    if (name, form) in DETRENDS:
        return "detrend"
    if name in TRANSFORMS:
        return "fft-other" if form == "other" else "fft-time"
    if name == "resample":
        return "resample-other" if form == "distance" else "resample-time"
    return None


def transformed_axis(patch, kind):
    """The axis a transform form worked along: time, or the other one."""
    names = [d.removeprefix("ft_") for d in patch.dims]
    other = next((d for d in names if d != "time"), "time")
    return names.index("time" if kind.endswith("time") else other)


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
    """DASRust's result, its arrays checked, as a patch of no backend."""
    if not isinstance(out, dascore.Patch):
        return out
    assert type(out.data) is dasrust.Array
    assert out.backend.name == "dasrust"
    values = np.asarray(out.data)
    assert not values.flags.writeable
    by_arrow = read_by_arrow(out.data)
    if by_arrow is not None:
        np.testing.assert_array_equal(by_arrow, values)
    else:
        assert values.dtype.kind in "cOV"
    return out.set_backend(None)


def bounded(out, reference, kind, given):
    """
    The engine's result, within the bound of numpy's, holding numpy's data;
    a resampling's by the data `given`'s float and lane magnitudes too.
    """
    got, expected = np.asarray(out.data), np.asarray(reference.data)
    finite = np.isfinite(expected)
    magnitudes = np.where(finite, np.abs(expected), 0)
    scale, epsilons = np.max(magnitudes, initial=0.0), DETREND_EPSILONS
    eps = np.finfo(expected.dtype).eps
    if kind.startswith(("fft", "resample")):
        axis = transformed_axis(reference, kind)
        scale = np.max(magnitudes, axis=axis, keepdims=True, initial=0.0)
        length = expected.shape[axis]
        if kind.startswith("resample"):
            data = np.asarray(given.data)
            lanes = np.max(np.abs(data), axis=axis, keepdims=True, initial=0.0)
            scale, eps = np.maximum(scale, lanes), np.finfo(data.dtype).eps
            length = max(length, data.shape[axis])
        epsilons = FFT_EPSILONS * max(1.0, np.log2(length))
    bound = epsilons * eps * scale
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got[~finite], expected[~finite])
    within = np.abs(got - expected) <= bound
    assert np.all(within[finite])
    # inside an operation, so the attrs still describe the data
    with operation_context():
        return out.update(data=reference.data)


def on_backend(call, make, bound=None):
    """
    fn(dc) running `call` on `make(dc)`, put on the dasrust backend for dasrust;
    with a `bound`, dasrust's data are held to that bound of numpy's and then
    compared as numpy's.
    """

    def run(dc):
        patch = make(dc)
        if dc is not dasrust:
            return call(patch)
        out = checked(call(patch.set_backend("dasrust")))
        if not bound:
            return out
        # numpy's reference, its warnings given once already, by the call above
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = call(patch)
        return bounded(out, reference, bound, patch)

    return run


class TestBackendGate:
    """Each gate function, in each of its forms, on the dasrust backend."""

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
