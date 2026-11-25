"""
Boundary tests for the bugs dascore's own suite found with daso3 in its
place (H1b): each compares daso3 with dascore at the pin.
"""

import numpy as np
import pytest

from boundary import both


class TestOneElementArrays:
    """A one-element array given for a start, stop or step is its one value."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"shape": 601, "start": np.array([0]), "step": 1},
            {"start": np.array([0.0]), "stop": 10.0, "step": 2.0},
            {"start": 0.0, "stop": np.array([[10.0]]), "step": 2.0},
            {"start": 0.0, "stop": 10.0, "step": np.array([2.0])},
            {"start": np.array([np.float32(0)]), "stop": 10.0, "step": 2.0},
            {"start": np.array([0.0], dtype=object), "stop": 10.0, "step": 2.0},
        ],
    )
    def test_unboxed(self, kwargs):
        """Each builds what its value builds, without crashing."""
        both(lambda dc: dc.get_coord(**kwargs))
