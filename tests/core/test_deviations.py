"""The deliberate differences from dascore listed in docs/deviations.md."""

import numpy as np

import daso3


class TestEmpty:
    """empty() of a 0-d coordinate."""

    def test_scalar_coord_empties_to_a_blank(self):
        """A 0-d blank, where dascore keeps an uninitialized label."""
        coord = daso3.core.get_coord(data=np.array(5.0))
        out = coord.empty()
        assert out._partial and out.shape == () and out.dtype == np.float64
