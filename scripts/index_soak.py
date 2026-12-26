"""
Soak one directory's index with several processes: writers at once, readers
during an update, files arriving during updates, the first opens after an
index-version bump, and updates killed with SIGKILL at many points.

Each scenario runs in real processes, then checks the index file (integrity,
counts against triggers, one row per source, consecutive ordinals) and a
fresh update's contents against a clean single-process update's. check.sh
runs none of this; its quick checks are tests/core/test_concurrency.py. Run
it from the repository, its temp under a scratch folder:

    TMPDIR=$PWD/.scratch/tmp .venv/bin/python scripts/index_soak.py \
        [--lib dasrust|dascore] [--only writers,readers,adding,upgrade,kills] \
        [--files 2500] [--rounds 3]

It prints one line per run, BAD where a check failed, and exits 1 if any did.
"""

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

# what a batch of an update writes, which a reader or a kill may stop between
BATCH = 500

# A worker: imports the library, says it is ready, waits for the go file,
# then runs its action and writes what happened as JSON.
WORKER = r"""
import json, os, sys, time, traceback, warnings
warnings.simplefilter("ignore")
lib, root, action, go, out, stop = sys.argv[1:7]
dc = __import__(lib)
open(out + ".ready", "w").close()
while not os.path.exists(go):
    time.sleep(0.0005)
res = {"ok": True, "seen": []}
try:
    if action == "update":
        res["len"] = len(dc.spool(root).update(progress=None))
    elif action == "loop":
        while not os.path.exists(stop):
            res["seen"].append(len(dc.spool(root).update(progress=None)))
    elif action == "read":
        while not os.path.exists(stop) or len(res["seen"]) < 2:
            spool = dc.spool(root)
            frame = spool.get_contents()
            paths = list(frame["source_path"])
            if len(spool):
                spool[0].data.sum()
                spool[len(spool) - 1].data.sum()
            dups = len(paths) - len(set(paths))
            res["seen"].append([len(frame), dups, int(frame["time_min"].isna().sum())])
except BaseException as e:
    res = {"ok": False, "error": repr(e)[:500], "tb": traceback.format_exc()[-2000:]}
with open(out, "w") as f:
    json.dump(res, f)
"""

CONTENTS = r"""
import pickle, sys, warnings
warnings.simplefilter("ignore")
lib, root, out = sys.argv[1:4]
spool = __import__(lib).spool(root).update(progress=None)
with open(out, "wb") as f:
    pickle.dump((len(spool), spool.get_contents()), f)
"""


class Soak:
    """The runs' shared state: library, temp folder, files and failures."""

    def __init__(self, lib: str, files: int, tmp: Path):
        self.lib, self.files, self.tmp = lib, files, tmp
        self.index = f".{lib}_index.sqlite3"
        self.failed = 0
        self.made: dict[tuple, Path] = {}

    def say(self, tag: str, bad: list, detail: str = ""):
        """One line per run."""
        self.failed += bool(bad)
        flag = "BAD " if bad else ""
        sys.stdout.write(f"{flag}{self.lib} {tag}: {bad or 'ok'} {detail}\n")
        sys.stdout.flush()

    def written(self, n: int, start: int) -> Path:
        """Small DASDAE files, `n` of them a second apart from `start`, in four
        folders, written once and copied for each run.
        """
        key = (n, start)
        if key not in self.made:
            import dascore  # noqa: PLC0415 (only the parent writes files)
            import numpy as np  # noqa: PLC0415

            path = self.tmp / f"files-{n}-{start}"
            patch = dascore.get_example_patch().select(
                distance=(0, 9), time=(0, 99), samples=True
            )
            t0 = np.datetime64("2020-01-01")
            for k in range(start, start + n):
                folder = path / f"d{k % 4}"
                folder.mkdir(parents=True, exist_ok=True)
                moved = patch.update_coords(time_min=t0 + np.timedelta64(k, "s"))
                moved.io.write(folder / f"f{k:05d}.h5", "DASDAE")
            self.made[key] = path
        return self.made[key]

    def copy(self, name: str, n: int, start: int = 0) -> Path:
        """A fresh, unindexed copy of a written set."""
        dest = self.tmp / name
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(self.written(n, start), dest, copy_function=shutil.copyfile)
        return dest

    def add(self, dest: Path, n: int, start: int, pause: float = 0.0):
        """Copy a written set's files into dest, each by a rename, `pause` apart."""
        src = self.written(n, start)
        for f in sorted(src.rglob("*.h5")):
            to = dest / f.relative_to(src)
            to.parent.mkdir(parents=True, exist_ok=True)
            part = to.with_name(".part-" + to.name)
            shutil.copyfile(f, part)
            part.rename(to)
            time.sleep(pause)

    def contents(self, root: Path):
        """A fresh process's update, its length and contents."""
        import pickle  # noqa: PLC0415

        out = root.parent / f"{root.name}.contents.pkl"
        args = [sys.executable, "-c", CONTENTS, self.lib, str(root), str(out)]
        subprocess.run(args, check=True, capture_output=True)
        with open(out, "rb") as f:
            return pickle.load(f)

    def start(self, root: Path, actions: list[str]):
        """Start workers, release them together; their processes and outputs."""
        tag = root.name
        go, stop = self.tmp / f"{tag}.go", self.tmp / f"{tag}.stop"
        go.unlink(missing_ok=True)
        stop.unlink(missing_ok=True)
        runs = []
        for k, action in enumerate(actions):
            out = self.tmp / f"{tag}.{k}.json"
            out.unlink(missing_ok=True)
            Path(f"{out}.ready").unlink(missing_ok=True)
            args = [WORKER, self.lib, str(root), action, str(go), str(out), str(stop)]
            proc = subprocess.Popen(
                [sys.executable, "-c", *args],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            runs.append((proc, out))
        end = time.time() + 300
        for proc, out in runs:
            while not Path(f"{out}.ready").exists():
                if proc.poll() is not None or time.time() > end:
                    raise RuntimeError(f"a worker never got ready: {proc.args[3:6]}")
                time.sleep(0.01)
        go.touch()
        return runs, stop

    @staticmethod
    def results(runs, timeout: float = 600) -> list[dict]:
        """Each worker's outcome."""
        out = []
        for proc, path in runs:
            try:
                _, err = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, err = proc.communicate()
            if path.exists():
                out.append(json.loads(path.read_text()))
            else:
                tail = err.decode()[-500:]
                out.append({"ok": False, "error": f"rc {proc.returncode}: {tail}"})
        return out

    def checked(self, root: Path, want: int, reference=None) -> list[str]:
        """What is wrong with a fresh update's contents after a run, and with
        the index it leaves.
        """
        n, frame = self.contents(root)
        bad = index_problems(root / self.index)
        if n != want or len(frame) != want:
            bad.append(f"len {n}, rows {len(frame)}, want {want}")
        if reference is not None and not same(frame, reference):
            bad.append("contents differ from a clean update's")
        return bad

    def reference(self, root: Path):
        """A clean single-process update's contents of root's files."""
        ref = self.tmp / f"{root.name}-ref"
        shutil.rmtree(ref, ignore_errors=True)
        shutil.copytree(root, ref, ignore=shutil.ignore_patterns(f"{self.index}*"))
        return self.contents(ref)[1]


def same(a, b) -> bool:
    """Whether two contents frames hold the same rows, in the same order."""
    import pandas as pd  # noqa: PLC0415

    try:
        pd.testing.assert_frame_equal(
            a.reset_index(drop=True), b.reset_index(drop=True)
        )
    except AssertionError:
        return False
    return True


def index_problems(path: Path) -> list[str]:
    """The invariants an index file breaks, read through Python's SQLite."""
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as con:

        def one(sql):
            return con.execute(sql).fetchone()[0]

        bad = []
        if (found := one("PRAGMA integrity_check")) != "ok":
            bad.append(f"integrity: {found}")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            bad.append("foreign keys")
        counted, rows = (
            one("SELECT patch_count FROM meta_data"),
            one("SELECT count(*) FROM patches"),
        )
        if counted != rows:
            bad.append(f"patch_count {counted} for {rows} patches")
        sql = "SELECT count(*) - count(DISTINCT source_path) FROM sources"
        if one(sql):
            bad.append("a source held twice")
        # each source numbered by its rank: earliest time, untimed last, path
        sql = (
            "SELECT s.source_path, s.ordinal, min(p.time_min) FROM sources s "
            "LEFT JOIN patches p ON p.source_row = s.source_row GROUP BY s.source_row"
        )
        ranked = sorted(con.execute(sql), key=lambda r: (r[2] is None, r[2] or 0, r[0]))
        if [r[1] for r in ranked] != list(range(len(ranked))):
            bad.append("ordinals not the sources' ranks")
        sql = (
            "SELECT json_array(c.coord_name, c.dtype, d.value_kind, d.units, "
            "d.is_relative), count(*) FROM patch_coords c "
            "JOIN coord_defs d ON d.coord_row = c.coord_row GROUP BY 1"
        )
        counted = dict(
            con.execute("SELECT variant_key, patch_count FROM coord_variants")
        )
        if dict(con.execute(sql)) != counted:
            bad.append("coord_variants counts differ from the links")
        sql = "SELECT max(time_max - time_min) FROM patches"
        if (one(sql) or 0) > one("SELECT max_time_span FROM meta_data"):
            bad.append("max_time_span too small")
    return bad


def writers(soak: Soak, rounds: int):
    """2, 4 and 8 processes updating a fresh directory, and one half new."""
    for procs in (2, 4, 8):
        for half in (False, True):
            root = soak.copy(f"writers-{procs}-{half}", soak.files)
            total = soak.files
            if half:
                soak.contents(root)
                soak.add(root, soak.files, soak.files)
                total *= 2
            runs, _ = soak.start(root, ["update"] * procs)
            res = soak.results(runs)
            bad = [r["error"] for r in res if not r["ok"]]
            bad += soak.checked(root, total, soak.reference(root))
            soak.say(f"{procs} writers, {'half new' if half else 'fresh'}", bad)


def readers(soak: Soak, rounds: int):
    """Three readers while one process adds files past several batches."""
    root = soak.copy("readers", soak.files)
    soak.contents(root)
    # the last batch a part of one
    added = 8 * BATCH + BATCH // 2
    soak.add(root, added, soak.files)
    before, total = soak.files, soak.files + added
    runs, stop = soak.start(root, ["update", "read", "read", "read"])
    res = soak.results(runs[:1])
    stop.touch()
    res += soak.results(runs[1:])
    # whole batches only, in dasrust; before or after, in dascore
    allowed = {before, total, *(before + k * BATCH for k in range(1, 9))}
    bad = [r["error"] for r in res if not r["ok"]]
    seen = sorted({tuple(s) for r in res[1:] for s in r.get("seen", [])})
    bad += [f"reader saw {s}" for s in seen if s[1] or s[2] or s[0] not in allowed]
    bad += soak.checked(root, total)
    soak.say("readers during an update", bad, f"seen {sorted({s[0] for s in seen})}")


def adding(soak: Soak, rounds: int):
    """Updates looping in one and in three processes while files arrive."""
    for procs in (1, 3):
        root = soak.copy(f"adding-{procs}", soak.files)
        soak.contents(root)
        runs, stop = soak.start(root, ["loop"] * procs)
        soak.add(root, soak.files, soak.files, pause=0.0005)
        stop.touch()
        res = soak.results(runs)
        bad = [r["error"] for r in res if not r["ok"]]
        bad += soak.checked(root, 2 * soak.files, soak.reference(root))
        counts = [len(r.get("seen", [])) for r in res]
        soak.say(f"{procs} updating while files arrive", bad, f"updates {counts}")


def upgrade(soak: Soak, rounds: int):
    """4 and 8 processes opening an index of the version before at once."""
    for procs in (4, 8):
        for r in range(rounds):
            root = soak.copy(f"upgrade-{procs}-{r}", 300)
            soak.contents(root)
            with closing(sqlite3.connect(root / soak.index)) as con:
                con.execute("UPDATE meta_data SET index_version = index_version - 1")
                con.commit()
            runs, _ = soak.start(root, ["update"] * procs)
            res = soak.results(runs)
            bad = [r["error"] for r in res if not r["ok"]]
            bad += soak.checked(root, 300)
            soak.say(f"{procs} opening an older index, round {r}", bad)


def kill_points(span: float, rounds: int) -> list[tuple[str, float, int]]:
    """When to kill: through the update's span by time, and at the start of,
    a little into and just after each of its first write transactions.
    """
    points = [("time", 0.05 + span * k / (10 * rounds), 0) for k in range(10 * rounds)]
    for k in range(1, 6):
        for delay in (0.0, 0.002, 0.02):
            points += [("into", delay, k), ("after", delay, k)]
    return points


def kill_when(proc, journal: Path, how: str, delay: float, k: int, t0: float):
    """Wait for the kill point: a time, or `delay` into or after the k-th
    write transaction (the journal's k-th appearance).
    """
    if how == "time":
        while time.perf_counter() - t0 < delay and proc.poll() is None:
            time.sleep(0.0002)
        return
    seen = 0
    while proc.poll() is None:
        if journal.exists():
            seen += 1
            if seen == k and how == "into":
                break
            while journal.exists() and proc.poll() is None:
                pass
            if seen == k:
                break
    time.sleep(delay)


def batches_whole(root: Path, before: int, total: int, index_name: str) -> list[str]:
    """Whether a copy of the killed index, its journal rolled back, holds whole
    batches of a first update, and counts its patches as its triggers would.
    """
    copy = root.parent / f"{root.name}.copy"
    shutil.rmtree(copy, ignore_errors=True)
    copy.mkdir()
    for p in root.glob(f"{index_name}*"):
        shutil.copyfile(p, copy / p.name)
    if not (copy / index_name).exists():
        return []
    with closing(sqlite3.connect(copy / index_name)) as con:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
        if "sources" not in tables:
            return []
        sources = con.execute("SELECT count(*) FROM sources").fetchone()[0]
        counted = con.execute("SELECT patch_count FROM meta_data").fetchone()[0]
        patches = con.execute("SELECT count(*) FROM patches").fetchone()[0]
    bad = []
    added = sources - before
    if added not in (0, total - before) and added % BATCH:
        bad.append(f"{added} sources written: not whole batches")
    if counted != patches:
        bad.append(f"patch_count {counted} for {patches} patches")
    return bad


def kills(soak: Soak, rounds: int):
    """SIGKILL a first update and an update of an established index."""
    for name, before, add in (("first", 0, 0), ("established", 1000, 8 * BATCH)):
        total = before + add if add else 8 * BATCH + 1000
        template = soak.copy(f"kill-{name}-template", before or total)
        if add:
            soak.contents(template)
            soak.add(template, add, before)
        reference = soak.reference(template)
        t0 = time.perf_counter()
        soak.contents(soak.copy(f"kill-{name}-timing", total))
        span = time.perf_counter() - t0
        for how, delay, k in kill_points(span, rounds):
            root = soak.tmp / f"kill-{name}"
            shutil.rmtree(root, ignore_errors=True)
            # its files' stats kept, so its index still holds them
            shutil.copytree(template, root, copy_function=shutil.copy2)
            runs, _ = soak.start(root, ["update"])
            proc, journal = runs[0][0], root / f"{soak.index}-journal"
            kill_when(proc, journal, how, delay, k, time.perf_counter())
            if proc.poll() is None:
                os.kill(proc.pid, signal.SIGKILL)
            proc.wait()
            bad = (
                batches_whole(root, before, total, soak.index)
                if soak.lib == "dasrust"
                else []
            )
            try:
                bad += soak.checked(root, total, reference)
            except subprocess.CalledProcessError as e:
                bad.append(f"the next update failed: {e.stderr.decode()[-300:]}")
            left = sorted(p.name for p in root.glob(f"{soak.index}?*"))
            if left:
                bad.append(f"left after the next update: {left}")
            soak.say(f"kill {name} {how} {delay:.3f} #{k}", bad)


SCENARIOS = {
    "writers": writers,
    "readers": readers,
    "adding": adding,
    "upgrade": upgrade,
    "kills": kills,
}


def main():
    """Run the chosen scenarios, exiting 1 if any run failed its checks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--lib", default="dasrust", choices=["dasrust", "dascore"])
    parser.add_argument("--only", default=",".join(SCENARIOS))
    parser.add_argument("--files", type=int, default=2500)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="index-soak-") as tmp:
        soak = Soak(args.lib, args.files, Path(tmp))
        for name in args.only.split(","):
            SCENARIOS[name](soak, args.rounds)
    sys.stdout.write(f"{soak.failed} runs failed their checks\n")
    sys.exit(1 if soak.failed else 0)


if __name__ == "__main__":
    main()
