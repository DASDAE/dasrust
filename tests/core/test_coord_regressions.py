"""Chain seeds past the default run that once failed, kept as regressions."""

import pytest

from boundary import both
from core.coord_chains import chain, run_chain

# each found by a wider run, fixed, and kept here (seeds under 2,000 run anyway)
CHAINS = [
    *(2211, 2730, 2839, 3311, 4161, 4228, 6151, 6251, 6497, 6678, 11151, 12083),
    *(12947, 13323, 14160, 16108, 16487, 16817, 17076, 17893, 18857, 19554),
    *(19311, 19881, 21169, 21668, 27752, 28274, 79489, 86409),
]


class TestRegressions:
    """Once-failing seeds still match."""

    @pytest.mark.parametrize("case", CHAINS)
    def test_chain(self, case):
        """A chain seed that once differed."""
        spec, steps = chain(case)
        both(run_chain, spec, steps)
