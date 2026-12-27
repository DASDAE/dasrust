"""
Where dasrust is slower than dascore, and where time or memory grows faster
than the data.

    .venv/bin/python bench/growth.py run WORK [-k TEXT]
    .venv/bin/python bench/growth.py report

Every line of growth_calls.txt is a row: a call as a user types it, on one of
three inputs, each of three sizes ten times apart:
- PATCH: `p`, a patch of n samples in ten channels at 1 kHz, with a second,
  uneven clock `gps` along time; `u`, the same with uneven time labels; `x`, a
  patch of n / 100 channels named by text;
- WINDOWS: n windows `w` (n by 2) of `s`, a spool of one patch of a million
  times, and of `f`, the same from a folder;
- SPOOL: `s`, n patches of 1,000 samples end to end in memory, and the same from
  a folder (`f`), chunked (`c`), concatenated (`j`), with a gap after each (`k`)
  and with channels named by text (`x`), with n / 10 windows `w`.

A row runs in a process of its own: the call once on the smallest input, for
its imports and compilation, then timed on fresh input, every patch of the
result loaded. Its memory is the peak of the resident set over what it was
before the call. A call over LIMIT_S is stopped, and larger sizes are left out.
`report` lists the rows where dasrust takes over 1.5 times dascore's time (and
over 20 ms) or memory (and over 50 MB), and those where ten times the data take
over fifteen times the time or memory. Left out: what needs an inventory, and
accessors that compute nothing.
"""

import argparse
import gc
import itertools
import json
import os
import select
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results" / "growth.json"
LIBRARIES = ("dascore", "dasrust")
LIMIT_S, MEMORY = 60, "8G"
# Less than this, in seconds and bytes, is not reported.
FLOORS = {"s": 0.02, "bytes": 50e6}
SIZES = {
    "PATCH": (100_000, 1_000_000, 10_000_000),
    "WINDOWS": (10, 100, 1_000),
    "SPOOL": (100, 1_000, 10_000),
}
START = np.datetime64("2024-01-01T00:00:00", "ns")
MS = np.timedelta64(1_000_000, "ns")
CALLS = Path(__file__).with_suffix("").with_name("growth_calls.txt")
ROWS = [
    (block.split("\n")[0], call)
    for block in CALLS.read_text().strip().split("\n\n")
    for call in block.split("\n")[1:]
]


def patch(dc, times, first=0, channels=10):
    """Channels by `times` samples from sample `first`, with a clock `gps`."""
    ticks = np.arange(first, first + times)
    gps = START + ticks * MS + np.random.default_rng(first).integers(0, 1000, times)
    coords = {"distance": np.arange(float(channels)), "time": START + ticks * MS}
    data = np.random.default_rng(first).random((channels, times), np.float32)
    coords["gps"] = ("time", gps)
    dims, attrs = ("distance", "time"), {"tag": "a"}
    return dc.Patch(data=data, coords=coords, dims=dims, attrs=attrs)


def folder(dc, work: Path, name: str, patches) -> Path:
    """The patches as files, written once, and the library's index of them."""
    out = work / f"{name}-{dc.__name__}"
    if not (out / "made").exists():
        out.mkdir(parents=True, exist_ok=True)
        for i, each in enumerate(patches()):
            each.io.write(out / f"{i:05d}.h5", "DASDAE")
        dc.spool(out).update(progress=None)
        (out / "made").touch()
    return out


def one_patch(dc, n: int) -> dict:
    """What the PATCH rows use: patches of n samples, and their labels."""
    p, names = patch(dc, n // 10), np.array([f"n{i:06d}" for i in range(n // 100)])
    out = {"p": p, "t": p.get_array("time"), "g": p.get_array("gps"), "names": names}
    out["ut"] = START + np.cumsum(np.arange(n // 10) % 3 + 1) * MS
    out["u"] = p.drop_coords("gps").update_coords(time=out["ut"])
    coords = {"name": names, "time": out["t"][:100]}
    data = p.data.reshape(n // 100, 100)
    return out | {"x": dc.Patch(data=data, coords=coords, dims=("name", "time"))}


def spools(dc, kind: str, n: int, work: Path, wanted) -> dict:
    """What the WINDOWS and SPOOL rows use, but only the spools wanted."""
    times, count = (1_000_000, 1) if kind == "WINDOWS" else (100, n)
    total, windows = times * count, n if kind == "WINDOWS" else n // 10
    first = np.linspace(20, total - 90, windows).astype(int)
    out = {"t": START + np.arange(total) * MS}
    out["w"] = out["t"][np.stack([first, first + 50], axis=1)]
    out["names"] = names = np.array([f"n{i:06d}" for i in range(10)])

    def patches():
        return (patch(dc, times, i * times) for i in range(count))

    if {"f", "folder"} & set(wanted):
        out["folder"] = folder(dc, work, f"{count}", patches)
        out["f"] = dc.spool(out["folder"])
    if {"s", "c", "j"} & set(wanted):
        out["s"] = dc.spool(list(patches()))
    if "k" in wanted:
        out["k"] = dc.spool([patch(dc, times, 2 * i * times) for i in range(count)])
    if "c" in wanted:
        out["c"] = out["s"].chunk(time=0.25)
    if "j" in wanted:
        out["j"] = out["s"].concatenate(time=None)
    if "x" in wanted:
        named = (x.update_coords(distance=names) for x in patches())
        out["x"] = dc.spool([x.rename_coords(distance="name") for x in named])
    return out


def inputs(dc, kind: str, n: int, work: Path, wanted) -> dict:
    """The names a row of this kind uses, for size n."""
    out = {"dc": dc, "np": np, "n": n, "START": START, "MS": MS}
    out["file"] = work / f"{os.getpid()}.h5"
    if kind == "PATCH":
        return out | one_patch(dc, n)
    return out | spools(dc, kind, n, work, wanted)


def used(result) -> None:
    """Load every patch of a result, as its user does."""
    if hasattr(result, "dims") and (data := getattr(result, "data", None)) is not None:
        np.asarray(data)
    elif isinstance(result, list) or any(
        hasattr(result, x) for x in ("get_contents", "__next__")
    ):
        for each in result:
            used(each)


def rss(field: str) -> int:
    """VmRSS or VmHWM of the process, in bytes."""
    text = Path("/proc/self/status").read_text()
    return int(text.split(field + ":")[1].split()[0]) * 1024


def worker(lib: str, kind: str, call: str, n: int, work: Path) -> dict:
    """Time a call, and find the memory it takes."""
    dc = __import__(lib)
    code = compile(call, "row", "eval")
    times, peak = [], 0

    def once(size: int) -> tuple:
        given = inputs(dc, kind, size, work, code.co_names)
        gc.collect()
        print("start", flush=True)
        Path("/proc/self/clear_refs").write_text("5")
        before, start = rss("VmRSS"), time.perf_counter()
        used(eval(code, given))
        took = time.perf_counter() - start
        print("end", flush=True)
        given["file"].unlink(missing_ok=True)
        return took, rss("VmHWM") - before

    once(SIZES[kind][0])
    while not times or (times[0] < 1 and len(times) < 3):
        took, more = once(n)
        times.append(took)
        peak = max(peak, more)
    return {"s": statistics.median(times), "bytes": peak}


def measured(row: tuple, lib: str, n: int, work: Path) -> dict:
    """One row's worker: what it found, or why it found nothing."""
    command = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={MEMORY}"]
    command += ["-p", "MemorySwapMax=0", sys.executable, __file__, "worker"]
    spec = json.dumps([lib, *row, n, str(work)])
    errors = tempfile.TemporaryFile("w+")  # a pipe would fill up with warnings
    # unbuffered, as `select` sees only what is not read yet
    out = {"stdout": subprocess.PIPE, "stderr": errors, "bufsize": 0}
    run = subprocess.Popen([*command, spec], **out)
    line, limit = b"", 10 * LIMIT_S
    while select.select([run.stdout], [], [], limit)[0]:
        if not (read := run.stdout.readline()):
            break
        # a call has the limit, making its input ten times that
        line, limit = read, LIMIT_S * (1 if read == b"start\n" else 10)
    else:
        run.kill()
        run.wait()
        return {"error": f"over {limit} s"}
    if run.wait() == 0:
        return json.loads(line)
    errors.seek(0)
    said = errors.read().strip().splitlines()
    return {"error": (said or [f"exit {run.returncode}"])[-1][:200]}


def run(work: Path, text: str, jobs: int) -> None:
    """Measure the rows whose call holds `text`, saving each as it comes."""
    work.mkdir(parents=True, exist_ok=True)
    found = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    RESULTS.parent.mkdir(exist_ok=True)
    lock = threading.Lock()

    def row(kind: str, call: str) -> None:
        by = {}
        for lib in LIBRARIES:
            for n in SIZES[kind]:
                by[f"{lib} {n}"] = one = measured((kind, call), lib, n, work)
                if "error" in one:
                    break
        with lock:
            found[f"{kind} | {call}"] = by
            RESULTS.write_text(json.dumps(found, indent=1))
        print(kind, call, json.dumps(by), flush=True)

    chosen = [x for x in ROWS if text in x[1]]
    names = {(kind, x) for kind, c in chosen for x in compile(c, "", "eval").co_names}
    # the folders are made by one worker each, before several read them
    for kind in {kind for kind, name in names if name in ("f", "folder")}:
        for lib in LIBRARIES:
            for n in SIZES[kind]:
                made = measured((kind, "len(f)"), lib, n, work)
                if "error" in made:
                    sys.exit(f"no folder of {n} for {lib}: {made['error']}")
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda x: row(*x), chosen))


def report() -> None:
    """Print the rows that are slower, that grow too fast, and that stopped."""
    slower, growing, stopped, bad = [], [], [], set()
    kept = json.loads(RESULTS.read_text())
    names = [f"{kind} | {call}" for kind, call in ROWS]
    found = {name: kept[name] for name in names if name in kept}
    for name, by in found.items():
        sizes = SIZES[name.split(" | ")[0]]
        runs = {x: [by.get(f"{x} {n}", {}) for n in sizes] for x in LIBRARIES}
        for run, one in by.items():
            if "error" in one:
                stopped.append((0, f"{name} | {run} | {one['error']}"))
                bad.add(name)
        for field, (n, a, b) in itertools.product(
            FLOORS, zip(sizes, *runs.values(), strict=True)
        ):
            if (
                field in a
                and field in b
                and b[field] > max(1.5 * a[field], FLOORS[field])
            ):
                ratio = b[field] / max(a[field], FLOORS[field] / 100)
                row = f"{name} | {field} | {n} | {a[field]:.3g} | {b[field]:.3g}"
                slower.append((ratio, f"{row} | {ratio:.1f}x"))
                bad.add(name)
        for lib, field in itertools.product(LIBRARIES, FLOORS):
            values = [x.get(field) for x in runs[lib]]
            for n, a, b in zip(sizes[1:], values, values[1:], strict=False):
                if None not in (a, b) and b > max(15 * a, FLOORS[field]):
                    row = f"{name} | {lib} | {field} | {n} | {a:.3g} | {b:.3g}"
                    growing.append((b / max(a, 1e-9), row))
                    bad.add(name)
    lists = {"over dascore": slower, "growing": growing, "stopped": stopped}
    for title, rows in lists.items():
        print(f"\n{title}: {len(rows)}")
        print("\n".join(row for _, row in sorted(rows, reverse=True)))
    print(f"\nfine: {len(found) - len(bad)} of {len(found)} rows")


def main() -> None:
    """Run the rows, or report what they found."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("command", choices=("run", "report", "worker"))
    parser.add_argument("target", nargs="?", default="", help="WORK, for the files")
    parser.add_argument("-k", default="", help="only rows whose call holds this")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="rows at a time; more than one only for a first look",
    )
    args = parser.parse_args()
    if args.command == "worker":
        lib, kind, call, n, work = json.loads(args.target)
        print(json.dumps(worker(lib, kind, call, n, Path(work))))
    elif args.command == "run":
        run(Path(args.target).resolve(), args.k, args.jobs)
    else:
        report()


if __name__ == "__main__":
    main()
