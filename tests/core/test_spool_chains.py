"""Seeded chains of spool operations match between dascore and daso3."""

from boundary import both
from core.spool_cases import run_spool_chain, spool_chain


class TestSpoolChains:
    """Every seeded spool chain gives the same results, errors and warnings."""

    def test_seeded(self, seed, tmp_path):
        """One spool case and up to six spool operations, through both."""
        case, steps = spool_chain(seed)
        both(run_spool_chain, case, steps, tmp_path)
