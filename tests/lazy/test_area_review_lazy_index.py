"""
The lazy arrays and index area review's findings
(`.scratch/review-astra-1/lazy-index.md`, R2a), each a case that failed
before its fix.
"""

import numpy as np
from dascore.core.coords import Labels

import daso3


class TestLabelOwnership:
    """Labels are borrowed only where the engine owns them, and else copied
    (docs/design/coordinates.md §5).
    """

    def test_a_coordinate_copies_a_view_of_writable_labels(self):
        """A read-only view of a writable base is copied into the store."""
        base = np.arange(10.0)
        view = base.view()
        view.flags.writeable = False
        coord = daso3.get_coord(runs=[Labels("x", 10)], sources={"x": view})
        base[0] = 42.0
        assert coord.values[0] == 0.0

    def test_a_coordinate_copies_frozen_labels_another_holds(self):
        """Labels another reference holds can be made writable again."""
        labels = np.arange(10.0)
        labels.flags.writeable = False
        coord = daso3.get_coord(runs=[Labels("x", 10)], sources={"x": labels})
        labels.flags.writeable = True
        labels[0] = 5.0
        assert coord.values[0] == 0.0

    def test_a_coordinates_own_labels_are_borrowed(self):
        """Labels the engine holds are read in place, not copied."""
        coord = daso3.get_coord(data=np.array([3.0, 1.0, 2.0]))
        again = daso3.get_coord(runs=coord.runs, sources=coord.sources)
        assert np.shares_memory(again.values, coord.values)
