"""
The gate subset on daso3's array backend: each gate function, run on a
patch put on the `daso3` backend, gives what dascore's numpy backend gives,
its data a daso3 array read alike through numpy and through Arrow.
"""

import dascore
import numpy as np
import pyarrow as pa
import pytest

import daso3
from boundary import both
from proc.signal_cases import build_signal, signal_case
from proc.test_gate import CASES, SEEDS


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


def on_backend(call, make):
    """fn(dc) running `call` on `make(dc)`, put on the daso3 backend for daso3."""

    def run(dc):
        patch = make(dc)
        if dc is not daso3:
            return call(patch)
        return checked(call(patch.set_backend("daso3")))

    return run


class TestBackendGate:
    """Each gate function, in each of its forms, on the daso3 backend."""

    @pytest.mark.parametrize("number", SEEDS)
    @pytest.mark.parametrize(("name", "form", "call"), CASES)
    def test_form(self, name, form, call, number):
        """One form of one gate function on one generated patch."""
        case = signal_case(number)
        both(on_backend(call, lambda dc: build_signal(dc, case)))

    @pytest.mark.parametrize(("name", "form", "call"), CASES)
    def test_example(self, name, form, call):
        """One form of one gate function on the example patch."""
        both(on_backend(call, lambda dc: dc.get_example_patch()))
