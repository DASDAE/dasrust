"""
Soak one spool shared by many threads, and children forked from a process
whose engine is busy, on a GIL build and a free-threaded one alike.

Every scenario first runs on one thread for its expected results, then on
each thread count with the threads released together, and each run is
joined under a timeout: a hang dumps every thread's stack and exits 3.
Scenarios: iteration, `spool[i]`, a select chain, a chunk, `get_contents`,
one lazy patch's data (a row's and a merged one's) read from every thread,
pickling in some threads what others unpickle, an update while the others
read and files arrive, and forks (multiprocessing's after the pool ran, and
`os.fork` while another thread runs the engine). check.sh runs none of it.

    TMPDIR=$PWD/.scratch/tmp .venv/bin/python scripts/thread_soak.py \
        [--lib dasrust|dascore] [--threads 2,8,32] [--forks 20] [--rounds 1]

Run it again with the free-threaded venv's Python for 3.14t. It prints one
line per run, BAD where results differ or a thread raised, and exits 1 if
any did.
"""

import argparse
import faulthandler
import multiprocessing
import os
import pickle
import random
import shutil
import signal
import sys
import tempfile
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

TIMEOUT = 300
T0 = np.datetime64("2020-01-01")


def write_files(root: Path, n: int, start: int = 0):
    """Small DASDAE files, each starting where the one before ends, in three
    folders.
    """
    import dascore  # noqa: PLC0415 (written before either library's spool)

    patch = dascore.get_example_patch().select(
        distance=(0, 9), time=(0, 99), samples=True
    )
    for k in range(start, start + n):
        folder = root / f"d{k % 3}"
        folder.mkdir(parents=True, exist_ok=True)
        moved = patch.update_coords(time_min=T0 + k * np.timedelta64(396, "ms"))
        moved.io.write(folder / f"f{k:05d}.h5", "DASDAE")


def print_of(patch):
    """A patch's data and coordinates, comparable across threads."""
    data = np.asarray(patch.data)
    coords = [
        (name, str(patch.get_coord(name).min()), len(patch.get_coord(name)))
        for name in patch.dims
    ]
    return patch.dims, data.shape, str(data.dtype), float(np.nansum(data)), coords


class Soak:
    """The runs' library, data and failures."""

    def __init__(self, lib, tmp: Path):
        self.dc, self.tmp, self.failed = __import__(lib), tmp, 0
        self.source = tmp / "source"
        write_files(self.source, 300)
        self.extra = tmp / "extra"
        write_files(self.extra, 300, start=300)

    def say(self, label: str, bad, detail: str = ""):
        """One line per run."""
        self.failed += bool(bad)
        flag = "BAD " if bad else ""
        sys.stdout.write(f"{flag}{label}: {bad or 'ok'} {detail}\n")
        sys.stdout.flush()

    def copy(self, name: str) -> Path:
        """A fresh copy of the source files."""
        dest = self.tmp / name
        shutil.rmtree(dest, ignore_errors=True)
        return Path(shutil.copytree(self.source, dest))


def on_threads(n: int, fn, label: str) -> tuple[list, list]:
    """`fn(k)` on n threads at once; the results by k, and what raised."""
    barrier = threading.Barrier(n)
    out, errors = [None] * n, []

    def one(k):
        barrier.wait()
        try:
            out[k] = fn(k)
        except Exception as e:
            errors.append(f"{k}: {e!r}"[:300])

    with ThreadPoolExecutor(n) as pool:
        _, pending = wait([pool.submit(one, k) for k in range(n)], timeout=TIMEOUT)
        if pending:
            sys.stdout.write(f"HANG in {label} on {n} threads\n")
            faulthandler.dump_traceback(all_threads=True)
            os._exit(3)
    return out, errors


def shared_reads(soak: Soak, counts: list[int]):
    """Reads of one spool from many threads against one thread's."""
    spool = soak.dc.spool(soak.copy("shared")).update(progress=None)
    rows = len(spool)
    lo, hi = T0 + np.timedelta64(8, "s"), T0 + np.timedelta64(100, "s")
    single = [print_of(p) for p in spool]

    def positions(k):
        rng = random.Random(k)
        return sorted({rng.randrange(rows) for _ in range(40)})

    scenarios = {
        "iterate": lambda k: [print_of(p) for p in spool],
        "spool[i]": lambda k: [print_of(spool[i]) for i in positions(k)],
        "select chain": lambda k: [
            print_of(p)
            for p in spool.select(time=(lo, hi)).select(distance=(1, 7)).sort("time")
        ],
        "chunk": lambda k: [
            print_of(p) for p in spool.select(time=(lo, hi)).chunk(time=7, overlap=1)
        ],
        "get_contents": lambda k: spool.get_contents().to_json(date_format="iso"),
    }
    wanted = {
        "iterate": lambda k: single,
        "spool[i]": lambda k: [single[i] for i in positions(k)],
    }
    for n in counts:
        for label, fn in scenarios.items():
            got, errors = on_threads(n, fn, label)
            one = None if label in wanted else fn(0)
            want = [wanted[label](k) if one is None else one for k in range(n)]
            bad = errors + [
                f"thread {k} differs" for k in range(n) if got[k] != want[k]
            ]
            soak.say(f"{label} on {n} threads", bad[:3])


def lazy_reads(soak: Soak, counts: list[int]):
    """One lazy patch's data read from every thread at once, and patches
    pickled in some threads and unpickled in others.
    """
    spool = soak.dc.spool(soak.copy("lazy")).update(progress=None)
    lo, hi = T0 + np.timedelta64(8, "s"), T0 + np.timedelta64(100, "s")
    for n in counts:
        for which, made in (
            ("a row", lambda: spool[3]),
            (
                "a merged output",
                lambda: spool.select(time=(lo, hi)).chunk(time=None)[0],
            ),
        ):
            want, patch = np.asarray(made().data), made()
            got, errors = on_threads(n, lambda k: np.asarray(patch.data), which)
            bad = errors + [
                f"thread {k} read other values"
                for k, a in enumerate(got)
                if a is None or not np.array_equal(a, want, equal_nan=True)
            ]
            soak.say(f"{which}'s data on {n} threads at once", bad[:3])
        blobs, ready = {}, threading.Event()

        def pickled(k):
            if k % 2 == 0:
                blobs[k] = pickle.dumps(spool[k % len(spool)])
                if len(blobs) == (n + 1) // 2:
                    ready.set()
                return print_of(
                    pickle.loads(pickle.dumps(spool.select(time=(lo, hi))))[0]
                )
            if not ready.wait(TIMEOUT):
                raise TimeoutError("no pickles came")
            return print_of(pickle.loads(blobs[k - 1]))

        got, errors = on_threads(max(n, 2), pickled, "pickling")
        bad = errors[:]
        for k, g in enumerate(got):
            want = print_of(spool[(k - k % 2) % len(spool)]) if k % 2 else None
            if k % 2 and g != want:
                bad.append(f"thread {k} unpickled another patch")
        soak.say(f"pickles across {max(n, 2)} threads", bad[:3])


def update_while_reading(soak: Soak, counts: list[int]):
    """One thread adds files and updates; the others read meanwhile."""
    for n in counts:
        root = soak.copy(f"updating-{n}")
        spool = soak.dc.spool(root).update(progress=None)
        done, seen = threading.Event(), []

        def read(_):
            counts = set()
            while not done.is_set():
                counts.add(len(spool.get_contents()))
                for i, patch in enumerate(spool.select(time=(None, None))):
                    np.asarray(patch.data).sum()
                    if i > 3:
                        break
                np.asarray(spool[0].data).sum()
            return counts

        def write():
            try:
                files = sorted(soak.extra.rglob("*.h5"))
                for part in range(3):
                    for f in files[part * 100 : (part + 1) * 100]:
                        to = root / f.relative_to(soak.extra)
                        shutil.copyfile(f, to)
                    spool.update(progress=None)
            finally:
                done.set()

        with ThreadPoolExecutor(n + 1) as pool:
            futures = [pool.submit(read, k) for k in range(n)] + [pool.submit(write)]
            _, pending = wait(futures, timeout=TIMEOUT)
            if pending:
                sys.stdout.write(f"HANG updating while {n} threads read\n")
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)
        bad = [repr(f.exception())[:300] for f in futures if f.exception()]
        seen = sorted(
            {c for f in futures[:-1] if not f.exception() for c in f.result()}
        )
        bad += [f"a read saw {c} rows" for c in seen if c not in (300, 400, 500, 600)]
        final = len(soak.dc.spool(root).update(progress=None))
        if final != 600:
            bad.append(f"{final} rows after")
        soak.say(f"an update while {n} threads read", bad[:3], f"seen {seen}")


# The spool a forked child inherits, set before the forks.
INHERITED = {}


def child_work(kind: str) -> bool:
    """A forked child's work: a new spool, the inherited one, or the pool."""
    dc, spool, other = INHERITED["dc"], INHERITED["spool"], INHERITED["other"]
    if kind == "new":
        return len(dc.spool(other).update(progress=None)) == 300
    if kind == "inherited":
        return print_of(spool[5]) == INHERITED["fifth"]
    coord = dc.get_coord(start=0, stop=3_000_000, step=1)
    return float(np.asarray(coord.values)[-1]) == 2_999_999.0


def forks(soak: Soak, count: int):
    """Children of multiprocessing's fork after the pool ran, then of os.fork
    while another thread runs the engine; one not done in 30 s counts as hung.
    """
    spool = soak.dc.spool(soak.copy("forked")).update(progress=None)
    INHERITED.update(dc=soak.dc, spool=spool, other=soak.copy("forked-other"))
    INHERITED["fifth"] = print_of(spool[5])
    child_work("pool")
    list(spool.chunk(time=None))
    context = multiprocessing.get_context("fork")
    for kind in ("new", "inherited", "pool"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with context.Pool(3) as pool:
                result = pool.map_async(child_work, [kind] * 6)
                try:
                    bad = [] if all(result.get(timeout=60)) else ["a child was wrong"]
                except multiprocessing.TimeoutError:
                    bad = ["a child hung"]
        soak.say(f"multiprocessing fork after the pool ran, child {kind}", bad)
    done = threading.Event()

    def busy():
        k = 0
        while not done.is_set():
            k += 1
            spool.get_contents()
            np.asarray(spool[k % len(spool)].data)
            child_work("pool")

    thread = threading.Thread(target=busy, daemon=True)
    thread.start()
    for kind in ("new", "pool", "inherited"):
        hung = wrong = 0
        for i in range(count):
            time.sleep(0.003 * (i % 7))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                pid = os.fork()
            if pid == 0:
                try:
                    os._exit(0 if child_work(kind) else 1)
                finally:
                    os._exit(2)
            hung_now, status = True, 0
            for _ in range(3000):
                done_pid, status = os.waitpid(pid, os.WNOHANG)
                if done_pid:
                    hung_now = False
                    break
                time.sleep(0.01)
            if hung_now:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                hung += 1
            elif os.waitstatus_to_exitcode(status):
                wrong += 1
        bad = [f"{hung} hung"] * bool(hung) + [f"{wrong} wrong"] * bool(wrong)
        soak.say(f"os.fork while the engine runs, child {kind}, {count} forks", bad)
    done.set()
    thread.join(timeout=TIMEOUT)


def main():
    """Run every scenario, exiting 1 if any run failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--lib", default="dasrust", choices=["dasrust", "dascore"])
    parser.add_argument("--threads", default="2,8,32")
    parser.add_argument("--forks", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    faulthandler.enable()
    warnings.simplefilter("ignore")
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    sys.stdout.write(f"{args.lib} on Python {sys.version.split()[0]}, GIL {gil}\n")
    counts = [int(x) for x in args.threads.split(",")]
    with tempfile.TemporaryDirectory(prefix="thread-soak-") as tmp:
        soak = Soak(args.lib, Path(tmp))
        for _ in range(args.rounds):
            shared_reads(soak, counts)
            lazy_reads(soak, counts)
            update_while_reading(soak, counts)
            forks(soak, args.forks)
    if getattr(sys, "_is_gil_enabled", lambda: True)() != gil:
        sys.stdout.write("BAD the GIL was enabled while the soak ran\n")
        soak.failed += 1
    sys.stdout.write(f"{soak.failed} runs failed\n")
    sys.exit(1 if soak.failed else 0)


if __name__ == "__main__":
    main()
