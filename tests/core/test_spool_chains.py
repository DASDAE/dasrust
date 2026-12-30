"""Seeded chains of spool operations match between dascore and dasrust."""

import pytest

from boundary import both
from core.spool_cases import (
    STATED_AS_LOADED,
    run_spool_chain,
    run_update_chain,
    spool_chain,
    update_chain,
)


class TestSpoolChains:
    """Every seeded spool chain gives the same results, errors and warnings."""

    def test_seeded(self, spool_seed, tmp_path):
        """One spool case and up to six spool operations, through both."""
        case, steps = spool_chain(spool_seed)
        unlike = STATED_AS_LOADED.get(spool_seed)
        both(run_spool_chain, case, steps, tmp_path, unlike, reads=True)


# Seeds of the update chains, a fifth of the default spool chains.
UPDATE_SEEDS = range(200)


class TestSpoolUpdateChains:
    """Chains editing a directory and updating its spool match dascore's."""

    @pytest.mark.parametrize("number", UPDATE_SEEDS)
    def test_seeded(self, number, tmp_path):
        """A directory case, file edits and updates among its operations."""
        case, steps = update_chain(number)
        both(run_update_chain, case, steps, tmp_path)
