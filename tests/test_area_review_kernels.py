"""
The kernels area review's findings (`.scratch/review-astra-1/kernels.md`,
R2a), each a case that failed before its fix, and the open cases of the
data's ownership contract as they stand.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import daso3


class TestDataOwnership:
    """Data a writer can be found for are copied; the rest are the caller's
    not to write while daso3 reads them (docs/design/kernels.md §1).
    """

    def test_a_sliding_window_of_a_writable_array_is_copied(self):
        """The DummyArray behind the window is followed to its base."""
        base = np.arange(6.0)
        array = daso3.Array(sliding_window_view(base, 2))
        base[0] = 77.0
        assert np.asarray(array)[0, 0] == 0.0

    def test_an_alias_made_before_the_freeze_still_writes(self):
        """Open: a view made writable before daso3 froze its base."""
        base = np.arange(4.0)
        alias = base.view()
        array = daso3.Array(base)
        alias[0] = 99.0
        assert np.asarray(array)[0] == 99.0

    def test_a_writable_sibling_still_writes(self):
        """Open: a writable view of a base frozen since."""
        base = np.arange(4.0)
        sibling = base[:]
        base.flags.writeable = False
        array = daso3.Array(base[:2])
        sibling[0] = 55.0
        assert np.asarray(array)[0] == 55.0

    def test_a_flag_set_back_still_writes(self):
        """Open: an owning array made writable again after it was frozen."""
        base = np.arange(4.0)
        array = daso3.Array(base)
        base.flags.writeable = True
        base[0] = 7.0
        assert np.asarray(array)[0] == 7.0
