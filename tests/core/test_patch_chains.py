"""Seeded chains of patch-core operations match between dascore and daso3."""

from boundary import both
from core.patch_cases import patch_chain, run_patch_chain


class TestPatchChains:
    """Every seeded patch chain gives the same results, errors and warnings."""

    def test_seeded(self, seed):
        """One patch case and up to five patch-core operations, through both."""
        case, steps = patch_chain(seed)
        both(run_patch_chain, case, steps)
