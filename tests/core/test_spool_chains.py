"""Seeded chains of spool operations match between dascore and dasrust."""

import pytest

from boundary import both
from core import spool_cases
from core.spool_cases import (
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
        both(run_spool_chain, case, steps, tmp_path)


def _uneven(seed, start=0):
    """A case of one patch of six times with no step."""
    counts = {"distance": 1, "time": 6}
    patch = {"dims": ("distance", "time"), "counts": counts, "dtype": "f8"}
    patch |= {"time": ("float", start, seed), "distance": (1.0, None, 0.0)}
    return {"patches": [{**patch, "attrs": {}}], "where": "memory"}


class TestCutTimes:
    """A chain leaves the ends and step of times out only where a selection
    cut them (docs/deviations.md).
    """

    @staticmethod
    def ends(*steps):
        """The ends of times a chain on 0.3, 0.6, 0.8, 1.0, 1.1, 1.2 compares."""
        steps = [(name, args, {}) for name, args in steps]
        contents = both(run_spool_chain, _uneven(0), steps).value[-1][1]
        ends = contents[["time_min", "time_max"]].round(6)
        return [tuple(x) for x in ends.astype(object).where(ends.notna(), None).values]

    @pytest.mark.parametrize("time", [(None, None), (0, 2)])
    def test_nothing_cut(self, time):
        """A range that holds every label leaves nothing out."""
        steps = ("select", {"time": time}), ("concatenate", {"distance": None})
        assert self.ends(*steps) == [(0.3, 1.2)]

    def test_union(self, monkeypatch):
        """The row a union brings in is compared beside a cut one."""
        monkeypatch.setattr(spool_cases, "spool_case", lambda _: _uneven(2, 5))
        steps = ("select", {"time": (None, 0.9)}), ("union", 0)
        assert self.ends(*steps) == [(0.3, 0.9), (5.2, 6.3)]
        steps = (*steps, ("concatenate", {"rank": None}))
        assert self.ends(*steps) == [(None, None), (5.2, 6.3)]


# Seeds of the update chains, a fifth of the default spool chains.
UPDATE_SEEDS = range(200)


class TestSpoolUpdateChains:
    """Chains editing a directory and updating its spool match dascore's."""

    @pytest.mark.parametrize("number", UPDATE_SEEDS)
    def test_seeded(self, number, tmp_path):
        """A directory case, file edits and updates among its operations."""
        case, steps = update_chain(number)
        both(run_update_chain, case, steps, tmp_path)
