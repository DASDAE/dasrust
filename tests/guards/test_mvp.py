"""
The MVP list's coordinate and manager names are dasrust's own.

The test reads `docs/mvp_api.md`: each name it lists as implemented must
exist on dasrust's class, defined by dasrust rather than inherited from
dascore. Run methods belong to dascore's dataclasses, which dasrust's view
builds, so they are checked on the runs a coordinate gives. A patch-core
name dasrust inherits from dascore must be an operation of the patch chains
(or a property they compare), which verify it at the boundary. Each
spool verb and protocol name is dasrust's own and no stub.
"""

import re
from pathlib import Path

import pytest

import dasrust
from core.patch_cases import PATCH_BY_NAME, PROPERTIES

MVP = (Path(__file__).parents[2] / "docs" / "mvp_api.md").read_text(encoding="utf-8")


def _line(prefix: str) -> list[str]:
    """The backticked names of the MVP line starting with prefix."""
    lines = [x for x in MVP.splitlines() if x.startswith(f"- {prefix}")]
    assert len(lines) == 1, prefix
    return re.findall(r"`([A-Za-z_][\w.]*)`", lines[0])


def _own(cls, name: str) -> bool:
    """Whether a dasrust class in cls's MRO defines name first."""
    for klass in cls.__mro__:
        if name in vars(klass):
            return klass.__module__.startswith("dasrust")
    return False


RUNS = [n for n in _line("Run methods") if "." in n]
CLASSES = {
    "Coordinate methods": dasrust.core.NumericCoord,
    "Coordinate properties": dasrust.core.NumericCoord,
    "`CoordManager`:": dasrust.core.CoordManager,
}
NAMES = [
    (prefix, cls, name)
    for prefix, cls in CLASSES.items()
    for name in _line(prefix)
    if name != "CoordManager"
]


class TestMvp:
    """Each implemented name is dasrust's."""

    @pytest.mark.parametrize(("prefix", "cls", "name"), NAMES)
    def test_member(self, prefix, cls, name):
        """A coordinate or manager member is defined by dasrust."""
        assert _own(cls, name), f"{cls.__name__}.{name}"

    @pytest.mark.parametrize("name", ["CoordManager", "get_coord", "get_coord_manager"])
    def test_top_level(self, name):
        """A top-level name is dasrust's object, not a forwarded one."""
        assert name in _line("`CoordManager`, ")
        assert getattr(dasrust, name).__module__.startswith("dasrust")

    @pytest.mark.parametrize("name", [n for n in _line("Types") if n[0].isupper()])
    def test_types(self, name):
        """The coordinate types dasrust lists are its own classes, runs aside."""
        if name in ("Grid", "Labels", "Blank"):
            pytest.skip("runs are dascore's dataclasses, built by the view")
        assert getattr(dasrust.core, name).__module__.startswith("dasrust")

    @pytest.mark.parametrize(
        "name", [n for p in ("Properties: `data`", "Methods: `new`") for n in _line(p)]
    )
    def test_patch_core(self, name):
        """A patch-core name is dasrust's, or the patch chains verify it."""
        assert _own(dasrust.Patch, name) or name in {*PATCH_BY_NAME, *PROPERTIES}

    @pytest.mark.parametrize(
        "name", ["Patch", "PatchMeta", "get_example_patch", "get_example_spool"]
    )
    def test_patch_top_level(self, name):
        """The patch classes and the examples are dasrust's own."""
        assert getattr(dasrust, name).__module__.startswith("dasrust")

    @pytest.mark.parametrize("qualified", RUNS)
    def test_run_methods(self, qualified):
        """The runs dasrust's coordinates give have the run members."""
        kind, name = qualified.split(".")
        coords = {
            "Grid": dasrust.core.get_coord(start=0, stop=10, step=1),
            "Labels": dasrust.core.get_coord(data=[3.0, 1.0, 2.0]),
        }
        run = coords[kind].runs[0]
        assert type(run).__name__ == kind and hasattr(run, name)

    @pytest.mark.parametrize(
        "name",
        [
            *_line("Methods: `select`"),
            "__len__",
            "__iter__",
            "__getitem__",
            "__add__",
        ],
    )
    def test_spool_verb(self, name):
        """A spool verb is dasrust's own, and works rather than refusing."""
        verb = vars(dasrust.Spool).get(name)
        assert verb is not None, name
        assert type(verb).__name__ != "Stub", name
