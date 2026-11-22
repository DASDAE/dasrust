"""Findings of the R reviews, kept as regressions."""

import numpy as np
import pytest
from dascore.core.coords import concat_coords as dascore_concat

import daso3
from boundary import both


def _labels(dc):
    """Unevenly spaced labels: one run read from a window of its store."""
    return dc.get_coord(data=np.array([1.0, 3.0, 7.0, 8.0, 20.0]))[1:4]


def _runs(dc):
    """A grid run, then a labels run."""
    concat = daso3.concat_coords if dc is daso3 else dascore_concat
    first = dc.get_coord(start=-10.0, stop=-7.0, step=1.0)
    return concat(first, dc.get_coord(data=np.array([1.0, 3.0, 7.0])))


class TestIndexValues:
    """`_get_index_values` reads only the coordinate's own labels."""

    @pytest.mark.parametrize("make", [_labels, _runs])
    @pytest.mark.parametrize("indices", [[0, -1], [2], [5], [6], [-7], [2, 9]])
    def test_as_numpy_indexes(self, make, indices):
        """In range a label, past the labels numpy's IndexError."""
        both(lambda dc: make(dc)._get_index_values(np.asarray(indices)))
