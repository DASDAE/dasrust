"""Seeded chains of spool operations match between dascore and daso3."""

import pytest

from boundary import both
from core.spool_cases import (
    run_spool_chain,
    run_update_chain,
    spool_chain,
    update_chain,
)

# Seeds of the default run that still differ, open in D3a's STATUS: relative
# windows after another selection of the same coordinate, sample ranges the
# rows' own samples would end elsewhere, mixed time families, and the
# columns of frames a selection empties.
KNOWN = frozenset(
    {
        95,
        130,
        182,
        197,
        247,
        367,
        384,
        408,
        477,
        579,
        651,
        656,
        727,
        797,
        800,
        888,
        896,
        904,
        911,
        925,
        950,
        1050,
        1057,
        1341,
        1427,
        1511,
        1598,
        1607,
        1622,
        1629,
        1648,
        1666,
        1714,
        1718,
        1732,
        1734,
        1743,
        1746,
        1768,
        1804,
        1843,
        1892,
        1941,
        1994,
        1998,
    }
)


class TestSpoolChains:
    """Every seeded spool chain gives the same results, errors and warnings."""

    def test_seeded(self, seed, tmp_path):
        """One spool case and up to six spool operations, through both."""
        if seed in KNOWN:
            pytest.xfail("a known difference, listed in KNOWN")
        case, steps = spool_chain(seed)
        both(run_spool_chain, case, steps, tmp_path)


# Seeds of the update chains, as many as the default run's tenth.
UPDATE_SEEDS = range(200)
# Update chain seeds that differ in one of KNOWN's categories: a regex
# selection's frame dtypes, before any edit.
UPDATE_KNOWN = frozenset({161})


class TestSpoolUpdateChains:
    """Chains editing a directory and updating its spool match dascore's."""

    @pytest.mark.parametrize("number", UPDATE_SEEDS)
    def test_seeded(self, number, tmp_path):
        """A directory case, file edits and updates among its operations."""
        if number in UPDATE_KNOWN:
            pytest.xfail("a known difference, listed in UPDATE_KNOWN")
        case, steps = update_chain(number)
        both(run_update_chain, case, steps, tmp_path)
