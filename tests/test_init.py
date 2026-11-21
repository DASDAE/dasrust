"""Tests for daso3's namespace forwarding to dascore."""

import importlib.metadata
import sys

import dascore
import pytest

import daso3


class TestForwarding:
    """Names daso3 doesn't define come from dascore."""

    @pytest.mark.parametrize("name", ["Patch", "spool", "get_example_patch", "proc"])
    def test_attribute_is_dascores(self, name):
        """A top-level name is dascore's own object."""
        assert getattr(daso3, name) is getattr(dascore, name)

    def test_units_submodule(self):
        """A submodule forwards, including through from-import."""
        from daso3 import units  # noqa: PLC0415 (the import is what is tested)

        assert units is dascore.units

    def test_unimported_submodule(self):
        """A submodule dascore doesn't import up front is imported on access."""
        assert daso3.cli is sys.modules["dascore.cli"]

    def test_missing_name_raises(self):
        """A name neither defines is an AttributeError naming daso3."""
        with pytest.raises(AttributeError, match="module 'daso3' has no attribute"):
            daso3.not_a_name

    def test_dir_lists_both(self):
        """dir() lists daso3's own names and dascore's."""
        names = dir(daso3)
        assert {"__version__", "Patch", "spool", "proc"} <= set(names)


class TestVersion:
    """The version comes from the engine."""

    def test_version_matches_package(self):
        """The engine's version is the installed package's, not dascore's."""
        assert daso3.__version__ == importlib.metadata.version("daso3")
