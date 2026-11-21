"""Seeded chains of spool operations match between dascore and daso3."""

import pytest

from boundary import both
from core.spool_cases import (
    run_spool_chain,
    run_update_chain,
    spool_chain,
    update_chain,
)

# Seeds whose chains still differ from dascore's, with the cause; see
# .scratch/STATUS-d3b.md. Each must still fail, so a fix shows here.
KNOWN: dict[int, str] = {
    64: "the attr columns of a plan's outputs come out in another order",
    226: "the attr columns of a plan's outputs come out in another order",
    374: "the attr columns of a plan's outputs come out in another order",
    589: "the attr columns of a plan's outputs come out in another order",
    756: "the attr columns of a plan's outputs come out in another order",
    985: "the attr columns of a plan's outputs come out in another order",
    1647: "the attr columns of a plan's outputs come out in another order",
    1650: "the attr columns of a plan's outputs come out in another order",
    127: "an assembled output's data_id differs",
    424: "an assembled output's data_id differs",
    1002: "an assembled output's data_id differs",
    1044: "an assembled output's data_id differs",
    1533: "an assembled output's data_id differs",
    1899: "an assembled output's data_id differs",
    454: "a plan over a plan's outputs gives other outputs",
    745: "a plan over a plan's outputs gives other outputs",
    746: "a plan over a plan's outputs gives other outputs",
    829: "a plan over a plan's outputs gives other outputs",
    1060: "a plan over a plan's outputs gives other outputs",
    1874: "a plan over a plan's outputs gives other outputs",
    1999: "a plan over a plan's outputs gives other outputs",
    240: "dascore refuses a value selection on a coordinate without labels at load",
    516: "concatenating a union mixing durations and numbers raises TypeError",
    594: "a coverage envelope after a union and two chunks",
    1493: "an output's dtype after a union, chunk and concatenation",
    1824: "a units column after a union of an identity-planned view",
}


class TestSpoolChains:
    """Every seeded spool chain gives the same results, errors and warnings."""

    def test_seeded(self, seed, tmp_path, request):
        """One spool case and up to six spool operations, through both."""
        if seed in KNOWN:
            request.applymarker(pytest.mark.xfail(reason=KNOWN[seed], strict=True))
        case, steps = spool_chain(seed)
        both(run_spool_chain, case, steps, tmp_path)


# Seeds of the update chains, as many as the default run's tenth.
UPDATE_SEEDS = range(200)


class TestSpoolUpdateChains:
    """Chains editing a directory and updating its spool match dascore's."""

    @pytest.mark.parametrize("number", UPDATE_SEEDS)
    def test_seeded(self, number, tmp_path):
        """A directory case, file edits and updates among its operations."""
        case, steps = update_chain(number)
        both(run_update_chain, case, steps, tmp_path)
