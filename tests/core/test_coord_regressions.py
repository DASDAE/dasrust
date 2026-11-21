"""Chain seeds past the default run that once failed, kept as regressions."""

import pytest

from boundary import both
from core.coord_chains import chain, run_chain

# each found by a wider run, fixed, and kept here (seeds under 2,000 run anyway)
CHAINS = [2839, 3311, 6151, 11151, 16108, 19554, 19881, 21668, 27752]


class TestRegressions:
    """Once-failing seeds still match."""

    @pytest.mark.parametrize("case", CHAINS)
    def test_chain(self, case):
        """A chain seed that once differed."""
        spec, steps = chain(case)
        both(run_chain, spec, steps)
