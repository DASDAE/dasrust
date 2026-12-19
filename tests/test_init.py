"""Tests for dasrust's namespace forwarding to dascore."""

import importlib
import importlib.abc
import importlib.metadata
import sys

import dascore
import pytest

import dasrust


class TestForwarding:
    """dascore's public names dasrust doesn't define come from dascore."""

    @pytest.mark.parametrize("name", ["scan_payloads", "proc", "PatchAttrs"])
    def test_attribute_is_dascores(self, name):
        """A top-level name is dascore's own object."""
        assert getattr(dasrust, name) is getattr(dascore, name)

    def test_units_submodule(self):
        """A submodule forwards, including through from-import."""
        from dasrust import units  # noqa: PLC0415 (the import is what is tested)

        assert units is dascore.units

    def test_unimported_submodule(self):
        """A submodule dascore doesn't import up front is imported on access."""
        assert dasrust.viz is sys.modules["dascore.viz"]

    def test_missing_name_raises(self):
        """A name neither defines is an AttributeError naming dasrust."""
        with pytest.raises(AttributeError, match="module 'dasrust' has no attribute"):
            dasrust.not_a_name

    def test_dir_lists_both(self):
        """dir() lists dasrust's own names and dascore's."""
        names = dir(dasrust)
        assert {"__version__", "Patch", "spool", "proc"} <= set(names)

    @pytest.mark.parametrize("name", ["FiberIO", "ArraySource", "read"])
    def test_io_name_is_dascores(self, name):
        """A public `dascore.io` name dasrust doesn't define is dascore's."""
        assert getattr(dasrust.io, name) is getattr(dascore.io, name)

    @pytest.mark.parametrize(
        "module, name",
        [
            ("dasrust", "backends"),
            ("dasrust", "cli"),
            ("dasrust", "compat"),
            ("dasrust", "version"),
            ("dasrust.core", "inventory"),
            ("dasrust.core", "_spool_inventory"),
            ("dasrust.lazy", "chain"),
            ("dasrust.io", "core"),
            ("dasrust.core.coords", "BaseCoord"),
            ("dasrust.examples", "_TUNNEL_A"),
            ("dasrust.examples", "compose_docstring"),
            ("dasrust.xarray.index", "label_indexer"),
            ("dasrust.xarray.accessor", "PatchWindow"),
        ],
    )
    def test_non_public_name_raises(self, module, name):
        """A name dascore does not publish is not forwarded (docs/deviations.md)."""
        if module.startswith("dasrust.xarray."):
            pytest.importorskip("xarray")
        found = importlib.import_module(module)
        with pytest.raises(AttributeError, match=f"module '{module}' has no attr"):
            getattr(found, name)

    def test_xarray_submodule_is_dasrusts(self, monkeypatch):
        """`dc.xarray.index` is dasrust's module, imported on first access."""
        pytest.importorskip("xarray")
        monkeypatch.delattr(dasrust.xarray, "index", raising=False)
        assert dasrust.xarray.index.CoordIndex.__module__ == "dasrust.xarray.index"

    @pytest.mark.parametrize("space", [dasrust.lazy, dasrust.xarray])
    def test_missing_submodule_raises(self, space):
        """A submodule neither package has is an AttributeError naming dasrust's."""
        with pytest.raises(AttributeError, match=f"'{space.__name__}' has no attr"):
            space.not_a_module

    @pytest.mark.parametrize(
        "space, module",
        [
            (dasrust, "dascore.viz"),
            (dasrust.xarray, "dasrust.xarray.probe"),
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
        assert dasrust.__version__ == importlib.metadata.version("dasrust")
