"""scripts/pin_diff.py names what changed, was renamed or vanished."""

import importlib.util
import tomllib
from pathlib import Path

import dascore
import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "pin_diff.py"
spec = importlib.util.spec_from_file_location("pin_diff", SCRIPT)
pin_diff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pin_diff)

OLD = """
def kept(x):
    return x


def edited(x):
    return x + 1


def moved(x):
    return x * 2


class Holder:
    def gone(self):
        return 3
"""
NEW = """
def kept(x):
    # a comment and a blank line change nothing

    return x


def edited(x):
    return x + 2


def relocated(x):
    return x * 2


class Holder:
    pass
"""


def _tree(root: Path, text: str) -> "pin_diff.Tree":
    (root / "dascore").mkdir(parents=True)
    (root / "dascore" / "mod.py").write_text(text)
    return pin_diff.Tree(str(root), None)


@pytest.fixture
def manifest():
    """The mirror manifest."""
    return tomllib.loads(pin_diff.MANIFEST.read_text())


class TestPinDiff:
    """A work order from two trees."""

    @pytest.fixture
    def trees(self, tmp_path):
        """An old tree and a new one."""
        return _tree(tmp_path / "old", OLD), _tree(tmp_path / "new", NEW)

    def test_work_order(self, trees):
        """Changed, renamed and vanished names each get a line."""
        old, new = trees
        names = ["kept", "edited", "moved", "Holder.gone"]
        manifest = {
            "x.rs": {
                f"dascore.mod.{n}": pin_diff.source_hash(f"dascore.mod.{n}", old)
                for n in names
            }
        }
        lines = pin_diff.diff(old, new, manifest)
        assert lines == [
            "changed   dascore.mod.edited (x.rs)",
            "renamed   dascore.mod.moved -> dascore.mod.relocated (x.rs)",
            "vanished  dascore.mod.Holder.gone (x.rs)",
        ]

    def test_stale_manifest(self, trees):
        """A manifest hash OLD does not have is reported."""
        old, _ = trees
        lines = pin_diff.diff(old, old, {"x.rs": {"dascore.mod.kept": "0" * 32}})
        assert lines == [
            "stale     dascore.mod.kept: the manifest's hash is not OLD's (x.rs)"
        ]

    def test_installed_is_the_pin(self, manifest):
        """Every name the manifest mirrors hashes as the installed dascore's
        source does.
        """
        installed = Path(dascore.__file__).parents[1]
        tree = pin_diff.Tree(str(installed), None)
        assert pin_diff.diff(tree, tree, manifest) == []

    def test_pins_agree(self, manifest):
        """The manifest's pin is the commit pyproject installs."""
        project = tomllib.loads((SCRIPT.parents[1] / "pyproject.toml").read_text())
        project = project["project"]
        wanted = [project["dependencies"], *project["optional-dependencies"].values()]
        named = [x for group in wanted for x in group if x.startswith("dascore")]
        assert named
        assert all(x.endswith(f"@{manifest['pin']['dascore']}") for x in named)
