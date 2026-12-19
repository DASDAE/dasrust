"""
Several processes on one index: each opens it through its own connection,
as notebooks and batch jobs on one data directory do.
"""

import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import dascore
import pytest

import dasrust
from boundary import both

INDEX = ".dasrust_index.sqlite3"

# Opens the spool once a go file appears, and prints its length.
_OPEN = (
    "import os, sys, time, dasrust\n"
    "root, go = sys.argv[1:3]\n"
    "print(flush=True)\n"
    "while not os.path.exists(go):\n"
    "    time.sleep(0.001)\n"
    "print(len(dasrust.spool(root)))\n"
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


def _set_version(index: Path, change: int, unread: bool = False):
    """Move an index's stored version, from a process of its own; `unread`,
    as a newer version makes an index older ones cannot read.
    """
    code = (
        "import sqlite3, sys\n"
        "con = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
        "con.execute('UPDATE meta_data SET index_version = index_version + ?', "
        "(int(sys.argv[2]),))\n"
        "if sys.argv[3] == 'unread':\n"
        "    con.execute('UPDATE meta_data SET min_reader_version = index_version')\n"
    )
    said = "unread" if unread else "read"
    subprocess.run(
        [sys.executable, "-c", code, str(index), str(change), said], check=True
    )


# Holds an index open while a library rebuilds it: makes it a version
# older, prints that version, and when told reads the version again.
_HOLD = (
    "import sqlite3, sys\n"
    "con = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
    "con.execute('UPDATE meta_data SET index_version = index_version - 1')\n"
    "print(con.execute('SELECT index_version FROM meta_data').fetchone()[0])\n"
    "sys.stdout.flush()\n"
    "sys.stdin.readline()\n"
    "print(con.execute('SELECT index_version FROM meta_data').fetchone()[0])\n"
)


class TestOpenAfterUpgrade:
    """An index of an older version, opened by several processes at once."""

    def test_an_open_connection_reads_it(self, tmp_path):
        """A connection open on the index while it is rebuilt in place reads
        the rebuilt index.
        """

        def moved(dc):
            folder = _folder(tmp_path / dc.__name__, 1)
            dc.spool(folder).update()
            index = folder / f".{dc.__name__}_index.sqlite3"
            hold = subprocess.Popen(
                [sys.executable, "-c", _HOLD, str(index)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            older = int(hold.stdout.readline())
            count = len(dc.spool(folder))
            seen, _ = hold.communicate("\n", timeout=60)
            return count, int(seen) - older

        assert both(moved).value == (1, 1)

    def test_processes_opening_it_at_once(self, tmp_path):
        """Each opens the rebuilt index, and it holds every file once."""
        source = _folder(tmp_path / "source", 3)
        len(dasrust.spool(source))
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
        """A spool left open while a newer version it cannot read rebuilds its
        index in place refuses to write into it, naming both versions.
        """
        root = _folder(tmp_path / "data", 2)
        spool = dasrust.spool(root).update()
        with _read_only(root / INDEX) as con:
            (ours,) = con.execute("SELECT index_version FROM meta_data").fetchone()
        _set_version(root / INDEX, 1, unread=True)
        shutil.copy(root / "0.h5", root / "2.h5")
        said = (
            f"rebuilt as index version {ours + 1} by another version of dasrust "
            f"while this one \\(index version {ours}\\) had it open"
        )
        with pytest.raises(dascore.exceptions.InvalidIndexError, match=said):
            spool.update()

    def test_a_read_after_a_newer_version_rebuilt_it_is_refused(self, tmp_path):
        """A spool left open while a newer version it cannot read rebuilds its
        index in place refuses to read it too, so a row it holds names no other
        patch.
        """
        root = _folder(tmp_path / "data", 2)
        spool = dasrust.spool(root).update()
        assert len(spool.get_contents()) == 2
        _set_version(root / INDEX, 1, unread=True)
        with pytest.raises(dascore.exceptions.InvalidIndexError, match="rebuilt as"):
            spool.get_contents()


# Holds an index's write lock until told to let it go (or for ten seconds),
# saying when it has it.
_LOCK = (
    "import select, sqlite3, sys\n"
    "con = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
    "con.execute('BEGIN IMMEDIATE')\n"
    "print(flush=True)\n"
    "select.select([sys.stdin], [], [], 10)\n"
    "con.execute('COMMIT')\n"
)


def _while_locked(index: Path, call):
    """Run `call` on a thread while another process holds the write lock of
    `index` for a second: whether `call` was still waiting when the lock went,
    what it raised, and another thread's longest wait between its ticks.
    """
    args = [sys.executable, "-c", _LOCK, str(index)]
    hold = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    hold.stdout.readline()
    gaps, raised, done = [], [], threading.Event()

    def tick():
        last = time.perf_counter()
        while not done.is_set():
            time.sleep(0.005)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    def run():
        try:
            call()
        except Exception as e:
            raised.append(e)

    threads = [threading.Thread(target=tick), threading.Thread(target=run)]
    for thread in threads:
        thread.start()
    time.sleep(1)
    waiting = threads[1].is_alive()
    hold.communicate(b"\n", timeout=60)
    threads[1].join(timeout=60)
    done.set()
    threads[0].join()
    return waiting, raised, max(gaps)


class TestThreads:
    """A process's threads beside another process's writes."""

    def test_an_update_waiting_on_a_lock_lets_other_threads_run(self, tmp_path):
        """While another process holds the write lock, an update waits with the
        interpreter released, as dascore's does, so the process's other
        threads keep running.
        """
        for dc in (dascore, dasrust):
            root = _folder(tmp_path / dc.__name__, 2)
            spool = dc.spool(root).update(progress=None)
            shutil.copy(root / "0.h5", root / "2.h5")
            index = root / f".{dc.__name__}_index.sqlite3"
            waiting, raised, gap = _while_locked(
                index, lambda: spool.update(progress=None)
            )
            assert waiting, f"{dc.__name__}'s update did not wait on the lock"
            assert not raised, dc.__name__
            assert gap < 0.5, dc.__name__
