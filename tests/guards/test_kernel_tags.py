"""Processor method tags identify exactly one built-in kernel owner."""

import importlib
import re
import warnings
from collections import defaultdict

import dascore
import numpy as np
import pytest
from dascore.proc.basic import Demean
from dascore.proc.window import Windowed
from dascore.warnings import NumpyFallbackWarning

import dasrust
from guards.test_borrowed import ROOT, _declaration_span

KERNELS = "crates/dasrust-py/src/array/kernels.rs"
BRIDGES = "crates/dasrust-py/src/array/bridge.rs"


def _declaration(path, name):
    """Read one Rust table, keeping the guard tied to actual dispatch keys."""
    text = (ROOT / path).read_text(encoding="utf-8")
    start, stop = _declaration_span(text, name)
    return text[start:stop]


def _builtins():
    """Find processor classes once each, including indirect subclasses."""
    found = set()
    pending = list(dascore.PatchProcessor.__subclasses__())
    while pending:
        cls = pending.pop()
        if cls in found:
            continue
        found.add(cls)
        pending.extend(cls.__subclasses__())
    return {cls for cls in found if cls.__module__.partition(".")[0] == "dascore"}


@pytest.fixture
def builtin_tags():
    """Require unique names that are assigned on each defining class."""
    tags = defaultdict(set)
    for cls in _builtins():
        assert "name" in vars(cls), cls
        if cls.name is not None:
            tags[cls.name].add(cls)
    assert tags
    assert all(len(classes) == 1 for classes in tags.values()), tags
    return tags


class TestKernelTags:
    """Each table key has exactly one owner at the dependency pin."""

    @pytest.mark.parametrize("path, table", [(KERNELS, "OPS"), (BRIDGES, "VIEWS")])
    def test_tags_exist(self, path, table, builtin_tags):
        """Every dispatch tag exists, and a table does not repeat one."""
        tags = re.findall(r'"([^"\n]+)"', _declaration(path, table))
        assert tags
        assert len(tags) == len(set(tags)), tags
        assert set(tags) <= builtin_tags.keys(), set(tags) - builtin_tags.keys()

    def test_only_untagged_processors_keep_paths(self):
        """The two window processors and internal query keep explicit paths."""
        paths = []
        for path, table in [(KERNELS, "PATH_OPS"), (BRIDGES, "PATH_VIEWS")]:
            paths.extend(
                re.findall(
                    r'\(\s*"([^"\n]+)",\s*"([^"\n]+)"',
                    _declaration(path, table),
                )
            )
        assert len(paths) == 3
        assert {name for _, name in paths} == {"Windowed", "WindowReduce", "_Query"}
        for module, name in paths:
            cls = getattr(importlib.import_module(module), name)
            assert cls in _builtins()
            assert vars(cls)["name"] is None

    def test_foreign_tag_cannot_take_a_window_kernel(self, monkeypatch):
        """A nested foreign operation runs its own kernel despite a known tag."""
        calls = []

        class ForeignDemean(Demean):
            """A plugin operation whose own kernel must retain control."""

            name = None
            position_free = True

            def numpy_kernel(self, data, **plan):
                """Produce values plainly distinct from the native demean."""
                calls.append(data.shape)
                return data + 7

        monkeypatch.setattr(ForeignDemean, "name", "demean")
        window = {"time": 4, "samples": True}
        operation = Windowed(operation=ForeignDemean(dim="time"), **window)
        values = np.arange(16.0)
        coords = {"time": np.arange(16.0)}
        expected = operation(
            dascore.Patch(data=values, coords=coords, dims=("time",))
        ).data
        calls.clear()
        patch = dasrust.Patch(data=values, coords=coords, dims=("time",))
        native = Windowed(operation=Demean(dim="time"), **window)
        before = dasrust._engine.kernel_counts()["computed"]
        np.asarray(native(patch.set_backend("dasrust")).data)
        assert dasrust._engine.kernel_counts()["computed"] > before
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NumpyFallbackWarning)
            actual = operation(patch.set_backend("dasrust")).data
        assert calls
        np.testing.assert_array_equal(np.asarray(actual), expected)
