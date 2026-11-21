"""Seeded chains of coordinate manager operations match between dascore and daso3."""

from boundary import both
from core.coord_cases import manager_chain, run_manager_chain


class TestManagerChains:
    """Every seeded manager chain gives the same results, errors and warnings."""

    def test_seeded(self, seed):
        """One manager case and up to five operations, through both libraries."""
        case, steps = manager_chain(seed)
        both(run_manager_chain, case, steps)
