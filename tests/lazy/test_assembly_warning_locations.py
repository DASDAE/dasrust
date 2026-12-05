"""Assembly warnings belong to public callers, including their suppression keys."""

import warnings

import numpy as np
import pytest
from dascore._lazy.array import LazyArray
from dascore._lazy.recipe import Recipe
from dascore.config import config_context
from dascore.core.source import ArraySource
from dascore.warnings import NumpyFallbackWarning

from boundary import both


def _joined(dc, route):
    patches = []
    for index in range(2):
        value = float(index) if index and route != "new_axis" else index
        data = LazyArray(Recipe.from_source(ArraySource.full((4,), value)))
        start = 0 if route == "new_axis" else 4 * index
        coords = {"x": np.arange(4.0) + start}
        patches.append(dc.Patch(data=data, coords=coords, dims=("x",)))
    spool = dc.spool(patches)
    if route == "new_axis":
        return spool.concatenate(member=None, conflict="drop")
    if route == "concat":
        return spool.concatenate(x=None, conflict="drop")
    return spool.chunk(x=None, conflict="drop")


def _first(spool):
    return spool[0]


def _second(spool):
    return spool[0]


class TestAssemblyWarningLocations:
    """Foreign lazy joins retain caller locations and per-location filtering."""

    @pytest.mark.parametrize("route", ["new_axis", "concat", "merge"])
    @pytest.mark.parametrize("policy", ["default", "always"])
    def test_fallback_warning_locations(self, route, policy):
        """Repeated calls suppress only the same caller's fallback warning."""

        def run(dc):
            spool = _joined(dc, route)
            with config_context(numpy_fallback="warn"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter(policy, NumpyFallbackWarning)
                    for caller in (_first, _second, _first):
                        patch = caller(spool)
            found = [w for w in caught if w.category is NumpyFallbackWarning]
            assert all(w.filename == __file__ for w in found)
            assert len({w.lineno for w in found}) == 2
            return patch

        assert both(run).error is None
