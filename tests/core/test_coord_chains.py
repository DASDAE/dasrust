"""Seeded chains of coordinate operations match between dascore and dasrust."""

import numpy as np
import pytest

from boundary import both
from core.coord_chains import chain, run_chain


class TestChains:
    """Every seeded chain gives the same results, errors and warnings."""

    def test_seeded(self, seed):
        """One construction and up to five operations, through both libraries."""
        spec, steps = chain(seed)
        both(run_chain, spec, steps)


def _grid(dc, start, stop, step, piece=slice(None)):
    return dc.core.get_coord(start=start, stop=stop, step=step)[piece]


class TestAlign:
    """align_to of exact grids, which dasrust intersects from their terms."""

    @pytest.mark.parametrize(
        "pair",
        [
            ((0, 100, 1), (10, 50, 1)),
            ((0, 100, 2), (10, 500, 2)),
            ((0, 100, 2), (11, 500, 2)),
            ((100, 0, -3), (97, -50, -3)),
            ((0, 10, 1), (9, 20, 1)),
            ((0, 10, 1), (10, 20, 1)),
            ((0, 100, 1), (0, 100, 1, slice(5, None))),
            ((0, 10**4, 7), (35, 10**5, 7, slice(3, None, 2))),
        ],
    )
    def test_grids(self, pair):
        """Shifted, sliced, descending, touching and disjoint grids."""
        both(lambda dc: _grid(dc, *pair[0]).align_to(_grid(dc, *pair[1])))

    def test_fractional_time_grids(self):
        """Time grids at 1024 Hz, one a slice of a longer one."""
        start = np.datetime64("2020-01-01")

        def align(dc):
            one = dc.core.get_coord(start=start, step=(1, 1024), shape=(2048,))
            two = dc.core.get_coord(start=start, step=(1, 1024), shape=(4096,))
            return one.align_to(two[100:3000])

        both(align)
