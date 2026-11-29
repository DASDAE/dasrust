"""
Several processes on one index: each opens it through its own connection,
as notebooks and batch jobs on one data directory do.
"""

import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import dascore
import pytest

import daso3

INDEX = ".dascore_index.sqlite3"

# Opens the spool once a go file appears, and prints its length.
_OPEN = (
    "import os, sys, time, daso3\n"
    "root, go = sys.argv[1:3]\n"
    "print(flush=True)\n"
    "while not os.path.exists(go):\n"
    "    time.sleep(0.001)\n"
    "print(len(daso3.spool(root)))\n"
)


def _folder(path: Path, count: int) -> Path:
    """A folder of small DASDAE files, one patch each."""
    path.mkdir()
    patch = dascore.get_example_patch().select(
        time=(None, 9), distance=(None, 4), samples=True
    )
    for num in range(count):
        patch.update_attrs(tag=f"t{num}").io.write(path / f"{num}.h5", "DASDAE")
    return path


def _read_only(index: Path):
    """A connection that only reads an index."""
    return closing(sqlite3.connect(f"file:{index}?mode=ro", uri=True))


def _set_version(index: Path, change: int):
    """Move an index's stored version, from a process of its own."""
    code = (
        "import sqlite3, sys\n"
        "con = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
        "con.execute('UPDATE meta_data SET index_version = index_version + ?', "
        "(int(sys.argv[2]),))\n"
    )
    subprocess.run([sys.executable, "-c", code, str(index), str(change)], check=True)


class TestOpenAfterUpgrade:
    """An index of an older version, opened by several processes at once."""

    def test_processes_opening_it_at_once(self, tmp_path):
        """Each opens the rebuilt index, and it holds every file once."""
        source = _folder(tmp_path / "source", 3)
        len(daso3.spool(source))
        for round_ in range(2):
            root = Path(shutil.copytree(source, tmp_path / f"r{round_}"))
            _set_version(root / INDEX, -1)
            go = tmp_path / f"go{round_}"
            runs = [
                subprocess.Popen(
                    [sys.executable, "-c", _OPEN, str(root), str(go)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for _ in range(4)
            ]
            for run in runs:
                run.stdout.readline()
            go.touch()
            for run in runs:
                out, err = run.communicate(timeout=120)
                assert run.returncode == 0, err[-2000:]
                assert out.split() == ["3"]
            with _read_only(root / INDEX) as con:
                assert con.execute("SELECT count(*) FROM sources").fetchone() == (3,)

    def test_a_write_after_a_newer_version_rebuilt_it_is_refused(self, tmp_path):
        """A spool left open while another version rebuilds its index in place
        refuses to write into it, naming both versions.
        """
        root = _folder(tmp_path / "data", 2)
        spool = daso3.spool(root).update()
        with _read_only(root / INDEX) as con:
            (ours,) = con.execute("SELECT index_version FROM meta_data").fetchone()
        _set_version(root / INDEX, 1)
        shutil.copy(root / "0.h5", root / "2.h5")
        said = (
            f"rebuilt as index version {ours + 1} by another version of DASCore "
            f"while this one \\(index version {ours}\\) had it open"
        )
        with pytest.raises(dascore.exceptions.InvalidIndexError, match=said):
            spool.update()
