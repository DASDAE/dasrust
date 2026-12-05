"""Forwarding is explicit and classified in the runtime boundary table."""

import importlib
from pathlib import Path

import dascore
import pytest

import daso3
from daso3 import _borrowed

NAMESPACES = {"top": (daso3, dascore), "core": (daso3.core, dascore.core)}


class TestForwarded:
    """The public snapshot and explicit extras determine the namespace."""

    @pytest.mark.parametrize("space", sorted(NAMESPACES))
    def test_listed_names_are_dascores(self, space):
        """Forwarded members keep identity; every extra states its reason."""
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

    def test_public_names_and_extras(self):
        """The snapshot is complete and every extra explains its compatibility use."""
        public = {
            line.split(".")[1]
            for line in Path(__file__)
            .with_name("dascore_public.txt")
            .read_text()
            .splitlines()
            if line and not line.startswith("#")
        }
        forwarded = _borrowed.TABLE["forward"]["top"]
        assert public <= forwarded.keys()
        assert {
            name for name, entry in forwarded.items() if entry.get("reason")
        } == forwarded.keys() - public

    def test_private_and_unlisted_modules_are_hidden(self):
        """Previously open-ended forwarding cannot expose a new private name."""
        for name in ("_missing", "__last_version__", "compat_unlisted"):
            with pytest.raises(AttributeError, match="module 'daso3'"):
                getattr(daso3, name)
            assert name not in dir(daso3)
