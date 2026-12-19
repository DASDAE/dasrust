"""
The kernels area review's findings (`.scratch/review-astra-1/kernels.md`,
R2a), each a case that failed before its fix, and the open cases of the
data's ownership contract as they stand.
"""

import subprocess
import sys
import textwrap

import dascore
import numpy as np
import pyarrow as pa
import pytest
from numpy.lib.stride_tricks import sliding_window_view

import dasrust
from dasrust.lazy.array import LazyArray
from test_spectral_analyses import numpys


class TestDataOwnership:
    """Data a writer can be found for are copied; the rest are the caller's
    not to write while dasrust reads them (docs/design/kernels.md §1).
    """

    def test_a_sliding_window_of_a_writable_array_is_copied(self):
        """The DummyArray behind the window is followed to its base."""
        base = np.arange(6.0)
        array = dasrust.Array(sliding_window_view(base, 2))
        base[0] = 77.0
        assert np.asarray(array)[0, 0] == 0.0

    def test_an_alias_made_before_the_freeze_still_writes(self):
        """Open: a view made writable before dasrust froze its base."""
        base = np.arange(4.0)
        alias = base.view()
        array = dasrust.Array(base)
        alias[0] = 99.0
        assert np.asarray(array)[0] == 99.0

    def test_a_writable_sibling_still_writes(self):
        """Open: a writable view of a base frozen since."""
        base = np.arange(4.0)
        sibling = base[:]
        base.flags.writeable = False
        array = dasrust.Array(base[:2])
        sibling[0] = 55.0
        assert np.asarray(array)[0] == 55.0

    def test_a_flag_set_back_still_writes(self):
        """Open: an owning array made writable again after it was frozen."""
        base = np.arange(4.0)
        array = dasrust.Array(base)
        base.flags.writeable = True
        base[0] = 7.0
        assert np.asarray(array)[0] == 7.0


class TestKernels:
    """The kernels area's findings."""

    def test_a_complex_recipe_chains_on_its_own_dtype(self):
        """A complex recipe's real result reads the complex values."""

        def call(dc, data):
            coords = {"distance": [0.0], "ft_time": [0.0, 1.0]}
            patch = dc.Patch(data=data, coords=coords, dims=("distance", "ft_time"))
            return patch.set_backend("lazy[dasrust]").spectral_peak_amplitude("ft_time")

        data = np.array([[3 + 4j, 0j]], dtype="c16")
        expected = np.asarray(call(dascore, data).data)
        got = np.asarray(call(dasrust, LazyArray(data)).data)
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)

    def test_a_normalized_energy_past_the_float_is_numpys(self):
        """Spectra whose energy overflows are numpy's, which keeps the step."""
        data = np.zeros((2, 8))
        data[:, 3] = 1e154
        call = lambda p: p.correlate(distance=0, samples=True, normalize=True)  # noqa: E731
        numpys(call, data)

    @pytest.mark.parametrize(("step", "peak"), [(1e150, 1e5), (1e-200, 1.0)])
    def test_a_normalized_energy_dascore_cannot_hold_is_numpys(self, step, peak):
        """Spectra times a step whose powers leave the normal floats are
        numpy's, which keeps the step (the counterpart review).
        """
        data = np.zeros((2, 8))
        data[:, 3] = peak
        call = lambda p: p.correlate(distance=0, samples=True, normalize=True)  # noqa: E731
        numpys(call, data, step=step)

    def test_kurtosis_without_numba_is_dascores(self):
        """Without numba, dascore's own kernels run, and warn."""
        script = textwrap.dedent(
            """
            import sys
            sys.modules["numba"] = None
            import warnings
            import numpy as np
            import dascore, dasrust

            def kurtosis(dc, recursive):
                data = (1e8 + np.arange(8, dtype=float))[None, :]
                coords = {"distance": [0.0], "time": np.arange(8.0)}
                patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
                if dc is dasrust:
                    patch = patch.set_backend("dasrust")
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    out = patch.kurtosis(time=3, samples=True, recursive=recursive)
                return np.asarray(out.data), [type(w.message) for w in caught]

            for recursive in (False, True):
                (theirs, said), (ours, told) = (
                    kurtosis(dc, recursive) for dc in (dascore, dasrust)
                )
                assert said == told, (said, told)
                np.testing.assert_array_equal(ours, theirs)
            """
        )
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_a_misaligned_array_exports_to_arrow(self):
        """Misaligned read-only bytes are copied aligned for Arrow."""
        raw = np.zeros(33, dtype=np.uint8)
        raw.flags.writeable = False
        values = raw[1:].view(np.float64)
        assert pa.array(dasrust.Array(values)).equals(pa.array(np.zeros(4)))
