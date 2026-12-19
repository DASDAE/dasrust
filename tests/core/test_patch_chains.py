"""Seeded chains of patch-core operations match between dascore and dasrust."""

import pytest

from boundary import both
from core.patch_cases import patch_chain, run_patch_chain


class TestPatchChains:
    """Every seeded patch chain gives the same results, errors and warnings."""

    def test_seeded(self, seed):
        """One patch case and up to five patch-core operations, through both."""
        case, steps = patch_chain(seed)
        both(run_patch_chain, case, steps)

    def test_seeded_lazy(self, seed):
        """The same chains with dasrust's data lazy until something reads them."""
        case, steps = patch_chain(seed)
        both(run_patch_chain, case, steps, lazy=True)


# patch chain seeds past the default run that once failed, kept as regressions
REGRESSIONS = [67387]


class TestPatchRegressions:
    """Once-failing patch seeds still match."""

    @pytest.mark.parametrize("case", REGRESSIONS)
    def test_chain(self, case):
        """A patch chain seed that once differed."""
        spec, steps = patch_chain(case)
        both(run_patch_chain, spec, steps)
