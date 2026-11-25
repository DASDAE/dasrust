"""
The `daso3` array backend: what it holds, which kernels run, and which
arrays mix.
"""

import warnings

import numpy as np
import pytest
from dascore.backends import get_backend
from dascore.core.processor import PatchProcessor
from dascore.exceptions import IncompatiblePatchError
from dascore.proc.detrend import Detrend
from dascore.warnings import NumpyFallbackWarning

import daso3


class Whole(PatchProcessor):
    """An operation which states no contract, so reads lazy data whole."""

    name = None

    def numpy_kernel(self, data):
        """Return the data doubled."""
        return data * 2


class TestTheBackend:
    """`daso3` is a registered backend whose arrays are daso3's."""

    def test_registered(self):
        """The name finds the backend, and it makes daso3 arrays."""
        backend = get_backend("daso3")
        assert str(backend) == "daso3" and backend.array_type is daso3.Array
        assert type(backend.from_array(np.ones(3))) is daso3.Array

    def test_patch_on_it(self):
        """A patch put on it holds a daso3 array of the same values."""
        patch = daso3.get_example_patch()
        out = patch.set_backend("daso3")
        assert type(out.data) is daso3.Array and out.backend == get_backend("daso3")
        assert out.attrs.data_id == patch.attrs.data_id
        np.testing.assert_array_equal(np.asarray(out.data), patch.data)

    def test_every_operation_of_dascores_has_its_kernel(self):
        """Each of dascore's operations runs a daso3 kernel, converting nothing."""
        kernel = Detrend.kernel_for("daso3", "daso3")
        assert kernel is not None and not hasattr(kernel, "_converts")
        patch = daso3.get_example_patch().set_backend("daso3")
        with warnings.catch_warnings():
            warnings.simplefilter("error", NumpyFallbackWarning)
            out = patch.detrend("time").taper(time=0.05).mean("distance")
        assert type(out.data) is daso3.Array

    def test_an_operation_from_elsewhere_falls_back(self):
        """An operation outside dascore converts as the setting says."""
        patch = daso3.get_example_patch().set_backend("daso3")
        with pytest.warns(NumpyFallbackWarning, match="has no daso3"):
            out = Whole()(patch)
        assert type(out.data) is daso3.Array

    def test_arrays_of_another_library_are_not_joined(self):
        """A merge of daso3 data and numpy data is refused, as dascore refuses."""
        patch = daso3.get_example_patch()
        after = patch.get_coord("time").max() + patch.get_coord("time").step
        later = patch.update_coords(time_min=after)
        spool = daso3.spool([patch.set_backend("daso3"), later])
        with pytest.raises(IncompatiblePatchError, match="daso3, numpy"):
            spool.chunk(time=None)[0]

    def test_arithmetic_takes_numpy_in(self):
        """A numpy patch of no backend is taken in by arithmetic, as dascore's is."""
        patch = daso3.get_example_patch()
        out = patch.set_backend("daso3") + patch
        assert type(out.data) is daso3.Array and out.backend.name == "daso3"
