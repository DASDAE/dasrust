"""Pin moves report changed source files without importing or hashing them."""

import importlib.util
import re
import subprocess
import tomllib
from pathlib import Path

import dascore
import pytest
from packaging.requirements import Requirement
from packaging.version import Version

SCRIPT = Path(__file__).parents[2] / "scripts/pin_changes.py"
spec = importlib.util.spec_from_file_location("pin_changes", SCRIPT)
pin_changes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pin_changes)


class TestPinChanges:
    """A two-commit repository covers followed, borrowed and unrelated files."""

    @pytest.fixture
    def repo(self, tmp_path):
        """Build a small source history with a deletion and a new package."""
        pin_changes.git(tmp_path, "init", "-q")
        for name in (
            "followed.py",
            "borrowed.py",
            "methods.py",
            "gone.py",
            "unrelated.py",
        ):
            path = tmp_path / "dascore" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("old\n")
        self.commit(tmp_path)
        old = pin_changes.git(tmp_path, "rev-parse", "HEAD").strip()
        for path in (tmp_path / "dascore").glob("*.py"):
            path.write_text("new\n")
        (tmp_path / "dascore/gone.py").unlink()
        package = tmp_path / "dascore/package"
        package.mkdir()
        (package / "__init__.py").write_text("new\n")
        self.commit(tmp_path)
        return tmp_path, old

    @staticmethod
    def commit(repo):
        """Commit fixture content without depending on user git settings."""
        pin_changes.git(repo, "add", "dascore")
        pin_changes.git(
            repo,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        )

    def test_changed_files(self, repo):
        """Include file deletion and package modules, excluding unrelated edits."""
        root, old = repo
        record = {"follows": {"area": ["dascore/followed.py", "dascore/gone.py"]}}
        borrowed = {
            "names": {"A": {"name": "dascore.borrowed:name"}},
            "forward": {"top": {"pkg": {"target": "dascore.package:"}}},
            "tables": {"ops": ["dascore.followed.Class", "warnings:"]},
            "methods": {"dascore.methods:Holder": ["member"]},
        }
        result = pin_changes.changes(root, old, "HEAD", record, borrowed)
        for name in (
            "followed.py",
            "borrowed.py",
            "methods.py",
            "gone.py",
            "package/__init__.py",
        ):
            assert f"dascore/{name}" in result
        assert "unrelated" not in result
        assert "5 files changed" in result
        assert pin_changes.changes(root, old, old, record, borrowed) == ""
        with pytest.raises(subprocess.CalledProcessError):
            pin_changes.changes(root, old, "missing", record, borrowed)

    def test_recorded_files_exist(self):
        """The installed pin still contains every recorded source file."""
        record = tomllib.loads(
            (SCRIPT.parents[1] / "docs/follows.toml").read_text(encoding="utf-8")
        )
        root = Path(dascore.__file__).parent.parent
        paths = {path for group in record["follows"].values() for path in group}
        assert not sorted(path for path in paths if not (root / path).is_file())

    def test_dependency_pins_agree(self):
        """Optional reader extras require the runtime dependency's release,
        which is the one the engine states it is written against.
        """
        project = tomllib.loads(
            (SCRIPT.parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        )
        project = project["project"]
        groups = [project["dependencies"], *project["optional-dependencies"].values()]
        named = [Requirement(x) for g in groups for x in g]
        named = [x for x in named if x.name == "dascore"]
        assert all(x.url is None and len(x.specifier) == 1 for x in named)
        assert all(next(iter(x.specifier)).operator == "==" for x in named)
        pins = {Version(next(iter(x.specifier)).version) for x in named}
        gate = SCRIPT.parents[1] / "crates/dasrust-py/src/io/eligible.rs"
        stated = re.search(r'const PIN: &str = "(.+)";', gate.read_text("utf-8"))
        assert pins == {Version(stated[1])}
        pin = pins.pop()
        assert pin.local is None and not pin.is_devrelease
