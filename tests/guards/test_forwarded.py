"""Forwarding is explicit, classified, and only of dascore's public names."""

import functools
import importlib
import importlib.util
from pathlib import Path
from types import ModuleType

import dascore
import pytest

import daso3
from daso3 import _borrowed

NAMESPACES = {"top": (daso3, dascore), "io": (daso3.io, dascore.io)}


def _listed(filename):
    lines = Path(__file__).with_name(filename).read_text().splitlines()
    return {line for line in lines if line and not line.startswith("#")}


FROZEN = _listed("dascore_public.txt")
PUBLIC = FROZEN | _listed("dascore_extensions.txt")


def _members(names, module):
    """The names one level below a dascore module, among the given names."""
    prefix = f"{module.__name__}."
    return {x.removeprefix(prefix).split(".")[0] for x in names if x.startswith(prefix)}


def _spelling(name):
    """A public name's path from dascore to its first member not a module."""
    value, path = dascore, []
    for part in name.split(".")[1:]:
        value = getattr(value, part)
        path.append(part)
        if not isinstance(value, ModuleType):
            break
    return tuple(path)


class TestForwarded:
    """The public lists and the table determine the namespace."""

    @pytest.mark.parametrize("space", sorted(NAMESPACES))
    def test_listed_names_are_dascores(self, space):
        """Forwarded members keep identity; own ones are daso3's."""
        ours, theirs = NAMESPACES[space]
        for name, entry in _borrowed.TABLE["forward"][space].items():
            assert entry["kind"] in {"own", "pure", "producer"}
            assert (entry["kind"] == "own") == (name in vars(ours))
            if entry["kind"] == "own":
                continue
            expected = getattr(theirs, name, None)
            if expected is None:
                expected = importlib.import_module(f"{theirs.__name__}.{name}")
            assert getattr(ours, name) is expected

    def test_missing_own_name_is_caught(self, monkeypatch):
        """Losing an implementation must not silently forward a foreign producer."""
        monkeypatch.delattr(daso3, "read")
        with pytest.raises(AssertionError):
            self.test_listed_names_are_dascores("top")

    @pytest.mark.parametrize("space", sorted(NAMESPACES))
    def test_only_public_names(self, space):
        """A namespace lists every frozen name of its module and only public ones."""
        listed = _borrowed.TABLE["forward"][space].keys()
        theirs = NAMESPACES[space][1]
        assert _members(FROZEN, theirs) <= listed
        assert listed <= _members(PUBLIC, theirs)
        assert _borrowed.TABLE["forward"].keys() == NAMESPACES.keys()

    def test_public_spellings_resolve(self):
        """Each frozen name is reached from daso3 as from dascore."""
        missing = []
        for path in sorted({_spelling(name) for name in FROZEN}):
            try:
                functools.reduce(getattr, path, daso3)
            except AttributeError:
                missing.append(".".join(path))
        assert not missing, missing

    def test_swap_answers_only_what_daso3_does_not(self):
        """Each name the swap plugin answers is dascore's and not daso3's."""
        pytest.importorskip("xarray")
        path = Path(__file__).parents[1] / "swap" / "daso3_swap.py"
        spec = importlib.util.spec_from_file_location("daso3_swap_listed", path)
        plugin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plugin)
        for (*_, names), (module, _, forward) in zip(
            plugin.FORWARDED, plugin.FORWARDS, strict=True
        ):
            for name in names:
                forward(name)
                with pytest.raises(AttributeError):
                    getattr(module, name)

    def test_private_and_unlisted_modules_are_hidden(self):
        """Previously open-ended forwarding cannot expose a new private name."""
        for name in ("_missing", "__last_version__", "compat_unlisted"):
            with pytest.raises(AttributeError, match="module 'daso3'"):
                getattr(daso3, name)
            assert name not in dir(daso3)
