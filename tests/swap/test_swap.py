"""The swap that runs dascore's suite on dasrust is real, and only where meant."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

SUITE_TEST = """
import importlib
import sys

import dasrust
import dascore as dc
from dascore.core import inventory
from dascore.core.coords import CoordString
from dascore.core.spool import Spool
from dascore.examples import get_example_patch
from dascore.xarray import spool_to_xarray
from dascore.utils.misc import register_func


def test_dascore_names_resolve_to_dasrust():
    spool = dc.spool(get_example_patch())
    assert dc is dasrust
    assert Spool is dasrust.Spool
    assert CoordString is dasrust.CoordString
    assert dc.core.coords.concat_coords is dasrust.concat_coords
    assert spool_to_xarray is dasrust.xarray.spool_to_xarray
    assert dc._lazy is dasrust.lazy
    assert dc._lazy.recipe is importlib.import_module("dascore._lazy.recipe")
    assert type(spool) is dasrust.Spool
    assert type(spool[0]) is dasrust.Patch


def test_names_outside_the_slice_stay_dascores():
    assert register_func is sys.modules["dascore.utils.misc"].register_func
    assert inventory is sys.modules["dascore.core.inventory"]


def test_dascore_itself_is_untouched():
    assert sys.modules["dascore"].Patch is not dasrust.Patch
"""


class TestSwap:
    """A suite run with the plugin meets dasrust where it imports dascore."""

    @pytest.fixture
    def suite(self, pytester, monkeypatch):
        """A one-file suite importing dascore, with the plugin importable."""
        monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
        pytester.makepyprojecttoml("[tool.pytest.ini_options]\n")
        pytester.makepyfile(test_suite=SUITE_TEST)
        return pytester

    def test_suite_meets_dasrust(self, suite):
        """Under the plugin, the suite's dascore names are dasrust's."""
        result = suite.runpytest_subprocess("-p", "dasrust_swap")
        result.assert_outcomes(passed=3)
        result.stdout.fnmatch_lines(["dasrust_swap: dasrust's *Patch*Spool*spool*"])

    def test_without_plugin_dascore_stays(self, suite):
        """Without it, the same suite meets dascore."""
        result = suite.runpytest_subprocess()
        result.assert_outcomes(passed=2, failed=1)
