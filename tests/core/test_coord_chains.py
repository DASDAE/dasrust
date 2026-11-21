"""Seeded chains of coordinate operations match between dascore and daso3."""

from boundary import both
from core.coord_chains import chain, run_chain


class TestChains:
    """Every seeded chain gives the same results, errors and warnings."""

    def test_seeded(self, seed):
        """One construction and up to five operations, through both libraries."""
        spec, steps = chain(seed)
        both(run_chain, spec, steps)
