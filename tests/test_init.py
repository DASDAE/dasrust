"""Tests for daso3's namespace forwarding to dascore."""

import importlib
import importlib.abc
import importlib.metadata
import sys

import dascore
import pytest

import daso3


class TestForwarding:
    """dascore's public names daso3 doesn't define come from dascore."""

    @pytest.mark.parametrize("name", ["scan_payloads", "proc", "PatchAttrs"])
    def test_attribute_is_dascores(self, name):
        """A top-level name is dascore's own object."""
        assert getattr(daso3, name) is getattr(dascore, name)

    def test_units_submodule(self):
        """A submodule forwards, including through from-import."""
        from daso3 import units  # noqa: PLC0415 (the import is what is tested)

        assert units is dascore.units

    def test_unimported_submodule(self):
        """A submodule dascore doesn't import up front is imported on access."""
        assert daso3.viz is sys.modules["dascore.viz"]

    def test_missing_name_raises(self):
        """A name neither defines is an AttributeError naming daso3."""
        with pytest.raises(AttributeError, match="module 'daso3' has no attribute"):
            daso3.not_a_name

    def test_dir_lists_both(self):
        """dir() lists daso3's own names and dascore's."""
        names = dir(daso3)
        assert {"__version__", "Patch", "spool", "proc"} <= set(names)

    @pytest.mark.parametrize("name", ["FiberIO", "ArraySource", "read"])
    def test_io_name_is_dascores(self, name):
        """A public `dascore.io` name daso3 doesn't define is dascore's."""
        assert getattr(daso3.io, name) is getattr(dascore.io, name)

    @pytest.mark.parametrize(
        "module, name",
        [
            ("daso3", "backends"),
            ("daso3", "cli"),
            ("daso3", "compat"),
            ("daso3", "version"),
            ("daso3.core", "inventory"),
            ("daso3.core", "_spool_inventory"),
            ("daso3.lazy", "chain"),
            ("daso3.io", "core"),
            ("daso3.core.coords", "BaseCoord"),
            ("daso3.examples", "_TUNNEL_A"),
            ("daso3.examples", "compose_docstring"),
            ("daso3.xarray.index", "label_indexer"),
            ("daso3.xarray.accessor", "PatchWindow"),
        ],
    )
    def test_non_public_name_raises(self, module, name):
        """A name dascore does not publish is not forwarded (docs/deviations.md)."""
        if module.startswith("daso3.xarray."):
            pytest.importorskip("xarray")
        found = importlib.import_module(module)
        with pytest.raises(AttributeError, match=f"module '{module}' has no attr"):
            getattr(found, name)

    def test_xarray_submodule_is_daso3s(self, monkeypatch):
        """`dc.xarray.index` is daso3's module, imported on first access."""
        pytest.importorskip("xarray")
        monkeypatch.delattr(daso3.xarray, "index", raising=False)
        assert daso3.xarray.index.CoordIndex.__module__ == "daso3.xarray.index"

    @pytest.mark.parametrize("space", [daso3.lazy, daso3.xarray])
    def test_missing_submodule_raises(self, space):
        """A submodule neither package has is an AttributeError naming daso3's."""
        with pytest.raises(AttributeError, match=f"'{space.__name__}' has no attr"):
            space.not_a_module

    @pytest.mark.parametrize(
        "space, module",
        [
            (daso3, "dascore.viz"),
            (daso3.xarray, "daso3.xarray.probe"),
        ],
    )
    def test_missing_dependency_raises(self, monkeypatch, space, module):
        """A submodule failing on a dependency raises that, not AttributeError."""
        name = module.rsplit(".", 1)[-1]
        monkeypatch.delitem(sys.modules, module, raising=False)
        monkeypatch.delattr(dascore, name, raising=False)
        finder = _MissingDependency(module)
        monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
        with pytest.raises(ModuleNotFoundError, match="'absent'"):
            getattr(space, name)


class _MissingDependency(importlib.abc.MetaPathFinder):
    """An import finder for which one module fails on a missing dependency."""

    def __init__(self, name):
        self.name = name

    def find_spec(self, fullname, path, target=None):
        """Fail the one module as an absent dependency fails its import."""
        if fullname == self.name:
            raise ModuleNotFoundError("No module named 'absent'", name="absent")


class TestVersion:
    """The version comes from the engine."""

    def test_version_matches_package(self):
        """The engine's version is the installed package's, not dascore's."""
        assert daso3.__version__ == importlib.metadata.version("daso3")
