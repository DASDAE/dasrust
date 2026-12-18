"""
The fixes dascore dev took at d2e308ab1 that dasrust follows, each against
dascore: object labels taken by position kept as labels, and descending
months selected at a bound of two months.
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


class TestCalendarBounds:
    """Month labels selected at a bound of two months."""

    @pytest.mark.parametrize("order", [1, -1], ids=["ascending", "descending"])
    def test_the_label_at_the_bound(self, order):
        """The label equal to the bound is kept, either way sorted."""
        labels = np.array([0, 2, 4], dtype="timedelta64[M]")[::order]
        bound = np.timedelta64(1, "2M")
        both(lambda dc: dc.get_coord(data=labels).select((bound, bound)))
