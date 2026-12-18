"""Seeded chains of coordinate manager operations match between dascore and dasrust."""

import pytest

from boundary import both
from core.coord_cases import manager_chain, run_manager_chain


class TestManagerChains:
    """Every seeded manager chain gives the same results, errors and warnings."""

    def test_seeded(self, seed):
        """One manager case and up to five operations, through both libraries."""
        case, steps = manager_chain(seed)
        both(run_manager_chain, case, steps)


# manager chain seeds past the default run that once failed, kept as regressions
REGRESSIONS = [3443, 4863, 6021, 6227, 6306, 7347, 7692, 8994, 10528, 10951]


class TestManagerRegressions:
    """Once-failing manager seeds still match."""

    @pytest.mark.parametrize("case", REGRESSIONS)
    def test_chain(self, case):
        """A manager chain seed that once differed."""
        spec, steps = manager_chain(case)
        both(run_manager_chain, spec, steps)
