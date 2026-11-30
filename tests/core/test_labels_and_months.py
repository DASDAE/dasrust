"""
The fixes dascore dev took at d2e308ab1 that daso3 follows, each against
dascore: labels taken by position kept as labels.
"""

import numpy as np
import pytest

from boundary import both


class TestObjectTakes:
    """Mixed object labels taken by position."""

    @pytest.mark.parametrize("key", [[0, 2], [0, 1], np.array([0, 2])])
    def test_the_labels_taken(self, key):
        """The coordinate of the labels taken, by a list or an array."""
        labels = np.array([1, "a", None], dtype=object)
        both(lambda dc: dc.get_coord(data=labels)[key])

    def test_booleans_stay_labels(self):
        """Evenly spaced booleans sliced stay labels."""
        labels = np.array([False, True, True])
        both(lambda dc: dc.get_coord(data=labels)[:2])
