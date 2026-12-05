"""Tests for daso3's namespace forwarding to dascore."""

import importlib
import importlib.abc
import importlib.metadata
import sys

import dascore
import pytest

import daso3


class TestForwarding:
    """Names daso3 doesn't define come from dascore."""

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
        assert daso3.cli is sys.modules["dascore.cli"]

    def test_inventory_core_extra(self):
        """The pinned inventory suite can import its explicitly borrowed module."""
        from daso3.core import _spool_inventory  # noqa: PLC0415

        assert _spool_inventory is importlib.import_module(
            "dascore.core._spool_inventory"
        )

    def test_missing_name_raises(self):
        """A name neither defines is an AttributeError naming daso3."""
        with pytest.raises(AttributeError, match="module 'daso3' has no attribute"):
            daso3.not_a_name

    def test_dir_lists_both(self):
        """dir() lists daso3's own names and dascore's."""
        names = dir(daso3)
        assert {"__version__", "Patch", "spool", "proc"} <= set(names)

    @pytest.mark.parametrize(
        "ours, theirs, name",
        [
            ("daso3.io", "dascore.io", "FiberIO"),
            ("daso3.xarray.accessor", "dascore.xarray.accessor", "PatchWindow"),
            ("daso3.xarray.index", "dascore.xarray.index", "label_indexer"),
        ],
    )
    def test_module_forwards(self, ours, theirs, name):
        """A name a daso3 module doesn't define is its dascore module's."""
        pytest.importorskip("xarray")
        module = importlib.import_module(ours)
        assert getattr(module, name) is getattr(importlib.import_module(theirs), name)

    def test_lazy_submodule_is_dascores(self):
        """A `dc.lazy` submodule daso3 doesn't define is dascore's."""
        assert daso3.lazy.chain is importlib.import_module("dascore._lazy.chain")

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
            (daso3, "dascore.cli"),
            (daso3.lazy, "dascore._lazy.chain"),
            (daso3.xarray, "daso3.xarray.probe"),
        ],
    )
    def test_missing_dependency_raises(self, monkeypatch, space, module):
        """A submodule failing on a dependency raises that, not AttributeError."""
        name = module.rsplit(".", 1)[-1]
        monkeypatch.delitem(sys.modules, module, raising=False)
        monkeypatch.delattr(
            dascore if space is daso3 else dascore._lazy, name, raising=False
        )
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
