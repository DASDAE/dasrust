"""
Scaling toward ten million patches, daso3 beside dascore.

Five parts, at geometric sizes:
- ops: the spool's operational work over N tiny DASDAE files on an index
  that already exists, every sample loaded: iteration, spool[i], chunking
  then iterating, merging, and a narrow select then iterating, with
  patches/s and MB/s;
- walk: a fresh index, a no-op update and an update with 1% of the files
  rewritten, over N tiny DASDAE files (hard links to one set the writer
  made, a library's own folder each);
- index: queries of an index-backed spool of N rows: open and
  get_contents, len, a narrow and a wide time select, a station select,
  spool[i] and chunk planning. Up to 1e5 the indexes are the walk's of real
  files; past that, synthetic rows that summarize files as the walk's do
  (one continuous timeline per station, five stations, a stepped time
  coordinate), written through dascore's index backend in batches;
- memory: a spool of N tiny patches in memory: chunking then iterating
  with every sample loaded, construction, alone and with get_contents,
  get_contents, a narrow time select and chunk planning;
- the index file's size per row.

Every (part, operation, size, library) runs in its own subprocess under a
12 GB cap and a timeout, on an idle box. Each timed call follows an
untimed reset that makes its input fresh (a new spool object, the index
put back); "first" is that call, "again" the same call repeated on the
same input (not where the call loads data). Times are medians of three, or
one past a minute; peak RSS is the subprocess's high-water mark over the
operation and its resets.

    OMP_NUM_THREADS=1 .venv/bin/python bench/scaling.py run WORK \
        [--parts ops,real,synthetic,memory] [--sizes 1e3,1e4]
    .venv/bin/python bench/scaling.py fit

writes bench/results/scaling.json after every measurement.
"""

import argparse
import hashlib
import inspect
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from idle import load, wait_idle

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "bench" / "results" / "scaling.json"
INDEX = ".dascore_index.sqlite3"
LIBRARIES = ("daso3", "dascore")
CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G"]
CAP += ["-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"]
TIMEOUT_S = 1800
# Growth stops past these for daso3; dascore stops beside it past its own.
STOP_S, STOP_RSS = 600, 6 * 2**30
DASCORE_STOP_S, DASCORE_STOP_RSS = 300, 8 * 2**30
FREE_FLOOR = 30 * 2**30

# Every file and patch: four channels by 100 samples at 0.1 s, ten seconds,
# five stations each on one continuous timeline.
STATIONS, SHAPE = 5, (4, 100)
STEP = np.timedelta64(100_000_000, "ns")
SPAN = STEP * SHAPE[1]
START = np.datetime64("2024-01-01T00:00:00", "ns")
BATCH = 20_000

SIZES = {
    "ops": (1_000, 10_000, 100_000, 200_000),
    "walk": (1_000, 10_000, 100_000, 200_000),
    "index": (1_000, 10_000, 100_000, 1_000_000, 3_000_000),
    "memory": (1_000, 10_000, 100_000, 1_000_000),
}
# Each part's operations, in the order results are presented: the
# operational work first, get_contents last.
OPS = {
    "ops": (
        "iterate, loading",
        "spool[i], loading",
        "chunk(time=60) then iterate, loading",
        "merge: chunk(time=None), loading",
        "select(time=narrow) then iterate, loading",
    ),
    "memory": (
        "chunk(time=60) then iterate, loading",
        "spool(patches)",
        "select(time=narrow)",
        "chunk(time=60) planning",
        "get_contents",
        "spool(patches) and get_contents",
    ),
    "walk": ("fresh scan", "no-op update", "update, 1% changed"),
    "index": (
        "len",
        "select(time=narrow)",
        "select(time=wide)",
        "select(station=)",
        "spool[i]",
        "chunk(time=60) planning",
        "open and get_contents",
    ),
}
# An index for the ops part is built by daso3's update this many files at a
# time, which bounds the update's memory.
BUILD_BATCH = 50_000
# Real files index the index part up to this size; synthetic rows past it,
# and at it too, to show the two agree.
REAL_MAX = 100_000


# The layout every part shares.


def where(i: int) -> tuple[int, int]:
    """The station and the station's file number of the i-th file."""
    return i % STATIONS, i // STATIONS


def relpath(i: int) -> str:
    """The i-th file's path under a root."""
    station, k = where(i)
    return f"S{station}/{k // 1000:04d}/f_{k:07d}.h5"


def base_patch(dc):
    """The patch every file and memory patch is a copy of, in dc's class."""
    patch = dc.get_example_patch(
        "random_das",
        shape=SHAPE,
        time_step=0.1,
        distance_step=1.0,
        time_min=str(START),
    )
    return patch.new(data=patch.data.astype(np.float32)).update_attrs(
        history=[], network="NW", tag="raw"
    )


def nth_patch(base, i: int):
    """The i-th patch: its station, at its place on the station's timeline."""
    station, k = where(i)
    patch = base.update_coords(time_min=START + k * SPAN)
    return patch.update_attrs(station=f"S{station}")


def windows(n: int) -> dict[str, tuple]:
    """The narrow and wide time windows, and the middle row, of n rows."""
    per = n // STATIONS
    middle = START + (per // 2) * SPAN
    return {
        "narrow": (middle, middle + np.timedelta64(60, "s")),
        "wide": (START, middle),
        "row": n // 2,
    }


# Measuring, inside a worker.


def _status(field: str) -> int:
    """A /proc/self/status memory field, in bytes."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1]) * 1024
    raise KeyError(field)


def measure(call, reset, again_too: bool = True) -> dict:
    """
    Time call(reset()), and call again on the same input if again_too: three
    times, or once if the first call takes over a minute; peak RSS over all
    of it.
    """
    setup_rss = _status("VmRSS:")
    Path("/proc/self/clear_refs").write_text("5")
    first, again = [], []
    while len(first) < 3 and not (first and first[0] > 60):
        state = reset()
        start = time.perf_counter()
        out = call(state)
        first.append(time.perf_counter() - start)
        if again_too:
            start = time.perf_counter()
            call(state)
            again.append(time.perf_counter() - start)
    return {
        "first_s": statistics.median(first),
        "again_s": statistics.median(again) if again else None,
        "runs": len(first),
        "first_runs_s": first,
        "setup_rss": setup_rss,
        "peak_rss": _status("VmHWM:"),
        "out": _describe(out),
    }


def _describe(out) -> str | dict:
    """What a call gave, briefly, to show it did the work."""
    if isinstance(out, dict):
        return out
    if hasattr(out, "columns"):
        return f"frame of {len(out)} rows"
    if isinstance(out, int):
        return f"{out}"
    if hasattr(out, "shape"):
        return f"{type(out).__name__} of shape {out.shape}"
    if hasattr(out, "__len__"):
        return f"{type(out).__name__} of {len(out)}"
    return type(out).__name__


def _index_bytes(root: Path) -> int:
    """The index file's size, with its write-ahead log if any."""
    return sum(x.stat().st_size for x in root.glob(INDEX + "*"))


def _library(name: str):
    """The library under test."""
    if name == "daso3":
        import daso3  # noqa: PLC0415 (a worker imports only its own library)

        return daso3
    import dascore  # noqa: PLC0415

    return dascore


def _rewrite(root: Path, n: int, bump: int) -> None:
    """Rewrite one file in a hundred with new samples, each a new inode."""
    import dascore  # noqa: PLC0415

    base = base_patch(dascore)
    for j in range(n // 100):
        i = 100 * j + j % STATIONS
        patch = nth_patch(base, i)
        patch = patch.new(data=patch.data + np.float32(bump))
        staged = root / (relpath(i) + ".tmp")
        dascore.write(patch, staged, "DASDAE")
        os.replace(staged, root / relpath(i))


def _walk(dc, spec: dict) -> dict:
    """A walk operation over spec's root."""
    root, saved = Path(spec["root"]), Path(spec["saved"])
    index = root / INDEX

    def update(_):
        return dc.spool(root).update(progress=None)

    def unindexed():
        for path in root.glob(INDEX + "*"):
            path.unlink()

    def put_back():
        unindexed()
        shutil.copyfile(saved, index)

    bumps = iter(range(1, 100))

    def changed():
        put_back()
        _rewrite(root, spec["n"], next(bumps))

    op = spec["op"]
    if op == "fresh scan":
        result = measure(update, unindexed)
        shutil.copyfile(index, saved)
        result["index_bytes"] = _index_bytes(root)
        return result
    if op == "no-op update":
        return measure(update, lambda: put_back() if not index.exists() else None)
    return measure(update, changed)


def _query(dc, spec: dict) -> dict:
    """An index query operation over spec's root."""
    root, n, op = spec["root"], spec["n"], spec["op"]
    win = windows(n)
    calls = {
        "open and get_contents": lambda _: dc.spool(root).get_contents(),
        "len": lambda _: len(dc.spool(root)),
        "select(time=narrow)": lambda s: s.select(time=win["narrow"]).get_contents(),
        "select(time=wide)": lambda s: s.select(time=win["wide"]).get_contents(),
        "select(station=)": lambda s: s.select(station="S2").get_contents(),
        "spool[i]": lambda s: s[win["row"]],
        "chunk(time=60) planning": lambda s: s.chunk(time=60).get_contents(),
    }
    fresh = op in ("open and get_contents", "len")
    index = Path(root) / INDEX
    before = index.stat().st_mtime_ns
    result = measure(calls[op], (lambda: None) if fresh else (lambda: dc.spool(root)))
    result["index_bytes"] = _index_bytes(Path(root))
    result["index_written"] = index.stat().st_mtime_ns != before
    return result


def _loaded(patches) -> dict:
    """Load every patch's data and touch every sample; what was loaded."""
    count = size = 0
    for patch in patches:
        data = np.asarray(patch.data)
        data.sum()
        count, size = count + 1, size + data.nbytes
    return {"patches": count, "bytes": size}


def _throughput(result: dict) -> dict:
    """The result with patches/s and MB/s of its first calls."""
    loaded, seconds = result["out"], result["first_s"]
    return result | {
        "patches_per_s": loaded["patches"] / seconds,
        "mb_per_s": loaded["bytes"] / 2**20 / seconds,
    }


def _ops(dc, spec: dict) -> dict:
    """An operational spool call over spec's indexed root, its data loaded."""
    root, n, op = spec["root"], spec["n"], spec["op"]
    win = windows(n)
    calls = {
        "iterate, loading": _loaded,
        "spool[i], loading": lambda s: _loaded([s[win["row"]]]),
        "chunk(time=60) then iterate, loading": lambda s: _loaded(s.chunk(time=60)),
        "merge: chunk(time=None), loading": lambda s: _loaded(s.chunk(time=None)),
        "select(time=narrow) then iterate, loading": lambda s: _loaded(
            s.select(time=win["narrow"])
        ),
    }
    index = Path(root) / INDEX
    before = index.stat().st_mtime_ns
    result = measure(calls[op], lambda: dc.spool(root), again_too=False)
    result["index_bytes"] = _index_bytes(Path(root))
    result["index_written"] = index.stat().st_mtime_ns != before
    return _throughput(result)


def _memory(dc, spec: dict) -> dict:
    """A memory spool operation over spec's n patches."""
    base = base_patch(dc)
    patches = [nth_patch(base, i) for i in range(spec["n"])]
    win = windows(spec["n"])
    calls = {
        "spool(patches)": lambda _: dc.spool(patches),
        "spool(patches) and get_contents": lambda _: dc.spool(patches).get_contents(),
        "get_contents": lambda s: s.get_contents(),
        "select(time=narrow)": lambda s: s.select(time=win["narrow"]).get_contents(),
        "chunk(time=60) planning": lambda s: s.chunk(time=60).get_contents(),
        "chunk(time=60) then iterate, loading": lambda s: _loaded(s.chunk(time=60)),
    }
    op = spec["op"]
    fresh = op.startswith("spool(patches)")
    reset = (lambda: None) if fresh else (lambda: dc.spool(patches))
    if op.endswith("loading"):
        return _throughput(measure(calls[op], reset, again_too=False))
    return measure(calls[op], reset)


# Making the data, inside a worker.


def _make_files(spec: dict) -> dict:
    """Write spec's n files under its root with dascore's writer."""
    import dascore  # noqa: PLC0415

    root = Path(spec["root"])
    base = base_patch(dascore)
    start = time.perf_counter()
    for i in range(spec["n"]):
        path = root / relpath(i)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        dascore.write(nth_patch(base, i), path, "DASDAE")
    files = [root / relpath(i) for i in range(spec["n"])]
    return {
        "seconds": time.perf_counter() - start,
        "bytes": sum(x.stat().st_size for x in files),
    }


def _hex(*parts) -> str:
    """A 32-hex-digit id for a synthetic row's part."""
    return hashlib.blake2b(repr(parts).encode(), digest_size=16).hexdigest()


def _synthetic_batch(template, root: Path, rows: range, real: dict) -> list:
    """The summaries of rows, each a copy of the template at its place."""
    import pandas as pd  # noqa: PLC0415
    from dascore.utils.patch import get_patch_names  # noqa: PLC0415

    starts = [START + where(i)[1] * SPAN for i in rows]
    ends = [x + SPAN - STEP for x in starts]
    frame = pd.DataFrame(
        {
            "acquisition_key": template.attrs.acquisition_key,
            "tag": template.attrs.tag,
            "time_min": starts,
            "time_max": ends,
        }
    )
    keys = get_patch_names(frame).tolist()
    time_coord = template.coords["time"]
    out = []
    for i, key, t0, t1 in zip(rows, keys, starts, ends, strict=True):
        if i in real:
            out.append(real[i])
            continue
        station = where(i)[0]
        coords = dict(template.coords)
        coords["time"] = time_coord.model_copy(
            update={"min": t0, "max": t1, "data_id": _hex("time", i)}
        )
        attrs = template.attrs.model_copy(
            update={"station": f"S{station}", "data_id": _hex("data", i)}
        )
        path = type(template.source_path)(root / relpath(i))
        out.append(
            template.model_copy(
                update={
                    "attrs": attrs,
                    "coords": coords,
                    "source_path": path,
                    "source_patch_key": key,
                }
            )
        )
    return out


def _make_synthetic(spec: dict) -> dict:
    """
    An index of spec's n synthetic rows at its root, and real files for the
    middle rows of every station, which spool[i] reads.
    """
    import dascore  # noqa: PLC0415
    from dascore.config import get_config  # noqa: PLC0415
    from dascore.io.index.backend import get_backend  # noqa: PLC0415
    from dascore.io.index.indexer import snap_text  # noqa: PLC0415
    from dascore.io.index.ingest import summaries_to_records  # noqa: PLC0415

    root, n = Path(spec["root"]), spec["n"]
    start = time.perf_counter()
    base = base_patch(dascore)
    middle = windows(n)["row"]
    real = {}
    for i in range(middle, middle + STATIONS):
        path = root / relpath(i)
        path.parent.mkdir(parents=True, exist_ok=True)
        dascore.write(nth_patch(base, i), path, "DASDAE")
        (real[i],) = dascore.scan(path, progress=None)
    template = real[middle]
    (check,) = _synthetic_batch(template, root, range(middle, middle + 1), {})
    assert check.source_patch_key == template.source_patch_key
    assert check.coords["time"].max == template.coords["time"].max
    stat = (root / relpath(middle)).stat()
    backend = get_backend(root / INDEX)
    backend.set_decode(snap_text(None), get_config().max_shift)
    for first in range(0, n, BATCH):
        rows = range(first, min(n, first + BATCH))
        batch = _synthetic_batch(template, root, rows, real)
        paths = [str(x.source_path) for x in batch]
        stats = {p: os.stat(p) if Path(p).exists() else stat for p in paths}
        records = summaries_to_records(
            batch,
            relative_to=str(root),
            mtimes_ns={p: x.st_mtime_ns for p, x in stats.items()},
            sizes_bytes={p: x.st_size for p, x in stats.items()},
        )
        backend.write_sources(records)
    backend.renumber_ordinals_by_time()
    backend.mark_initial_update_done()
    backend.close()
    return {"seconds": time.perf_counter() - start, "index_bytes": _index_bytes(root)}


def _build_index(spec: dict) -> dict:
    """
    daso3's index of the first n files, linked into spec's root and updated
    BUILD_BATCH files at a time.
    """
    import daso3  # noqa: PLC0415

    root, files = Path(spec["root"]), Path(spec["files"])
    start = time.perf_counter()
    for first in range(0, spec["n"], BUILD_BATCH):
        for i in range(first, min(spec["n"], first + BUILD_BATCH)):
            path = root / relpath(i)
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(files / relpath(i), path)
        daso3.spool(root).update(progress=None)
    return {
        "seconds": time.perf_counter() - start,
        "peak_rss": _status("VmHWM:"),
        "index_bytes": _index_bytes(root),
    }


def worker(spec: dict) -> dict:
    """Run one worker's job, in this subprocess."""
    if spec["job"] == "files":
        return _make_files(spec)
    if spec["job"] == "synthetic":
        return _make_synthetic(spec)
    if spec["job"] == "build":
        return _build_index(spec)
    dc = _library(spec["lib"])
    jobs = {"ops": _ops, "walk": _walk, "index": _query, "memory": _memory}
    out = jobs[spec["job"]](dc, spec)
    if spec["lib"] == "daso3":
        out["threads"] = dc.get_num_threads()
    return out


# The driver.


class Driver:
    """The measurements, in order, saved after each one."""

    def __init__(self, work: Path):
        self.work = work
        self.data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        self.data.setdefault("rows", [])
        self.data.setdefault("made", [])
        self.data.setdefault("profiles", {})
        self.stopped: dict[tuple, tuple[int, str]] = {}

    def save(self) -> None:
        """Write the results file whole."""
        self.data.update(
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            commit=_git("rev-parse", "--short", "HEAD"),
            omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
            cap=" ".join(CAP),
            layout=(
                f"{STATIONS} stations, files and patches of {SHAPE[0]} channels by "
                f"{SHAPE[1]} samples at 0.1 s, one continuous timeline each"
            ),
        )
        RESULTS.write_text(json.dumps(self.data, indent=2, default=str) + "\n")

    def run(self, spec: dict, profile: Path | None = None, strict=False) -> dict:
        """One worker subprocess under the cap; its result or its error."""
        spec_path = self.work / "spec.json"
        out_path = self.work / "out.json"
        spec_path.write_text(json.dumps(spec | {"out": str(out_path)}, default=str))
        out_path.unlink(missing_ok=True)
        command = [sys.executable, __file__, "worker", str(spec_path)]
        if profile is not None:
            spy = Path(sys.executable).parent / "py-spy"
            command = [str(spy), "record", "-r", "100", "--idle", "--format", "raw"]
            command += ["-o", str(profile), "--", sys.executable, __file__]
            command += ["worker", str(spec_path)]
        env = dict(os.environ, OMP_NUM_THREADS="1")
        start_load = wait_idle(need_load=strict)
        start = time.perf_counter()
        done = subprocess.run(
            [*CAP, "timeout", str(spec.get("timeout", TIMEOUT_S)), *command],
            env=env,
            capture_output=True,
            text=True,
        )
        record = {
            "load_start": start_load,
            "load_end": load(),
            "wall_s": round(time.perf_counter() - start, 1),
        }
        if done.returncode == 0 and out_path.exists():
            record |= json.loads(out_path.read_text())
        else:
            tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
            record["error"] = f"exit {done.returncode}: " + " | ".join(tail)
        return record

    def free(self) -> int:
        """Free bytes on the work folder's disk."""
        return shutil.disk_usage(self.work).free

    def skipped(self, part: str, op: str, n: int, lib: str) -> str | None:
        """Why an operation is not run at this size, if it is not."""
        for key in ((part, "dascore") if lib == "dascore" else (), (part, op, lib)):
            if key and key in self.stopped and n > self.stopped[key][0]:
                return self.stopped[key][1]
        return None

    def measured(
        self, part: str, op: str, n: int, lib: str, fill: str, last: bool
    ) -> dict:
        """
        Measure one operation at one size, unless stopped, and record it;
        profile daso3's at the last size it runs if its fit is flagged.
        """
        row = {"part": part, "op": op, "n": n, "lib": lib, "fill": fill}
        if why := self.skipped(part, op, n, lib):
            row["skipped"] = why
        else:
            spec = {"job": part, "op": op, "n": n, "lib": lib}
            spec |= self.paths(part, n, lib, fill)
            row |= self.run(spec, strict=n >= 100_000)
            stops = self.judge(row)
            self.data["rows"].append(row)
            if lib == "daso3" and (last or stops):
                self.profile_if_flagged(row, spec)
        if "skipped" in row:
            self.data["rows"].append(row)
        self.save()
        print(json.dumps({k: row.get(k) for k in _SHOWN}), flush=True)
        return row

    def judge(self, row: dict) -> bool:
        """Stop an operation's growth past the limits; whether it stopped."""
        n, key = row["n"], (row["part"], row["op"], row["lib"])
        if "error" in row:
            self.stopped[key] = (n, f"error at n={n}")
            return True
        seconds, rss = row["first_s"], row["peak_rss"]
        if row["lib"] == "dascore":
            if seconds > DASCORE_STOP_S or rss > DASCORE_STOP_RSS:
                why = f"dascore past 5 min or 8 GB at n={n} ({row['op']})"
                self.stopped[(row["part"], "dascore")] = (n, why)
            return False
        if seconds > STOP_S or rss > STOP_RSS:
            self.stopped[key] = (n, f"past 10 min or 6 GB at n={n}")
            return True
        return False

    def profile_if_flagged(self, row: dict, spec: dict) -> None:
        """py-spy of daso3's operation at this size, if its fit is flagged."""
        name = f"{row['part']} | {row['op']} | daso3"
        entry = fits(self.data["rows"]).get(name)
        if not entry or not entry["flag"] or "error" in row:
            return
        raw = self.work / "profile.txt"
        record = self.run(spec, profile=raw)
        self.data["profiles"][name] = {
            "n": row["n"],
            "wall_s": record["wall_s"],
            "error": record.get("error"),
            **(summarize_profile(raw) if raw.exists() else {}),
        }
        raw.unlink(missing_ok=True)

    def paths(self, part: str, n: int, lib: str, fill: str) -> dict:
        """The folders a job reads."""
        if part == "memory":
            return {}
        if part == "ops":
            return {"root": str(self.work / f"ops-{n}-{lib}")}
        if fill == "synthetic":
            return {"root": str(self.work / f"synthetic-{n}")}
        root = self.work / f"walk-{n}-{lib}"
        return {"root": str(root), "saved": str(root.with_suffix(".index"))}

    def make_files(self, n: int) -> None:
        """The written files, n of them, under work/files."""
        root = str(self.work / "files")
        record = self.run({"job": "files", "n": n, "root": root, "timeout": 7200})
        self.data["made"].append({"what": f"{n} files"} | record)
        self.save()
        if "error" in record:
            raise SystemExit(record["error"])

    def link(self, n: int) -> None:
        """A folder per library of hard links to the first n files."""
        for lib in LIBRARIES:
            root = self.work / f"walk-{n}-{lib}"
            shutil.rmtree(root, ignore_errors=True)
            for i in range(n):
                path = root / relpath(i)
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(self.work / "files" / relpath(i), path)

    def unlink(self, n: int) -> None:
        """Remove a size's folders."""
        for lib in LIBRARIES:
            root = self.work / f"walk-{n}-{lib}"
            shutil.rmtree(root, ignore_errors=True)
            root.with_suffix(".index").unlink(missing_ok=True)

    def real_sizes(self, sizes) -> None:
        """The walk at each size, then the index queries on its indexes."""
        largest = max(sizes)
        if self.free() - largest * 20_000 < FREE_FLOOR:
            raise SystemExit("not enough disk for the files")
        self.make_files(largest)
        for n in sizes:
            self.link(n)
            for op in OPS["walk"]:
                for lib in LIBRARIES:
                    self.measured("walk", op, n, lib, "real files", n == largest)
            if n <= REAL_MAX:
                for op in OPS["index"]:
                    for lib in LIBRARIES:
                        self.measured("index", op, n, lib, "real files", False)
            self.unlink(n)
        shutil.rmtree(self.work / "files", ignore_errors=True)

    def synthetic_sizes(self, sizes) -> None:
        """The index queries on synthetic indexes."""
        for n in sizes:
            if self.free() - n * 6_000 < FREE_FLOOR:
                self.data["made"].append({"what": f"synthetic {n}", "error": "disk"})
                self.save()
                break
            root = self.work / f"synthetic-{n}"
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True)
            spec = {"job": "synthetic", "n": n, "root": str(root), "timeout": 7200}
            record = self.run(spec)
            self.data["made"].append({"what": f"synthetic {n}"} | record)
            self.save()
            if "error" in record:
                break
            for op in OPS["index"]:
                for lib in LIBRARIES:
                    self.measured("index", op, n, lib, "synthetic", n == sizes[-1])
            shutil.rmtree(root, ignore_errors=True)

    def ops_sizes(self, sizes) -> None:
        """
        The operational calls at each size, on daso3's index of the files,
        copied for dascore beside the same files.
        """
        largest = max(sizes)
        if self.free() - largest * 20_000 < FREE_FLOOR:
            raise SystemExit("not enough disk for the files")
        self.make_files(largest)
        for n in sizes:
            roots = {lib: self.work / f"ops-{n}-{lib}" for lib in LIBRARIES}
            for root in roots.values():
                shutil.rmtree(root, ignore_errors=True)
            spec = {"job": "build", "n": n, "root": str(roots["daso3"])}
            spec |= {"files": str(self.work / "files"), "timeout": 3600}
            record = self.run(spec)
            self.data["made"].append({"what": f"ops index {n}"} | record)
            self.save()
            if "error" in record:
                break
            shutil.copytree(roots["daso3"], roots["dascore"], copy_function=os.link)
            (roots["dascore"] / INDEX).unlink()
            shutil.copy2(roots["daso3"] / INDEX, roots["dascore"] / INDEX)
            for op in OPS["ops"]:
                for lib in LIBRARIES:
                    self.measured("ops", op, n, lib, "real files", n == largest)
            for root in roots.values():
                shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(self.work / "files", ignore_errors=True)

    def memory_sizes(self, sizes) -> None:
        """The memory spool operations."""
        for n in sizes:
            for op in OPS["memory"]:
                for lib in LIBRARIES:
                    self.measured("memory", op, n, lib, "memory", n == sizes[-1])


_SHOWN = ("part", "op", "n", "lib", "first_s", "again_s", "peak_rss", "error")
_SHOWN += ("patches_per_s", "mb_per_s")


def _call_frames() -> set[str]:
    """py-spy's names for `measure`'s frame at the lines that make the call."""
    lines = inspect.getsource(measure).splitlines()
    first = measure.__code__.co_firstlineno
    return {
        f"measure (scaling.py:{first + i})"
        for i, text in enumerate(lines)
        if "call(state)" in text
    }


_CALL_FRAMES = _call_frames()


def summarize_profile(raw: Path, top: int = 15) -> dict:
    """
    The functions holding most samples of a raw py-spy profile, counting
    only the timed calls: stacks below `measure`'s call lines, resets left out.
    """
    inclusive: dict[str, int] = {}
    own: dict[str, int] = {}
    total = 0
    for line in raw.read_text().splitlines():
        stack, _, count = line.rpartition(" ")
        frames = stack.split(";")
        tops = [i for i, x in enumerate(frames) if x in _CALL_FRAMES]
        if not tops or tops[-1] + 1 >= len(frames):
            continue
        frames, count = frames[tops[-1] + 1 :], int(count)
        total += count
        for frame in set(frames):
            inclusive[frame] = inclusive.get(frame, 0) + count
        own[frames[-1]] = own.get(frames[-1], 0) + count

    def shares(counts):
        best = sorted(counts.items(), key=lambda x: -x[1])[:top]
        return [[name, round(100 * count / total, 1)] for name, count in best]

    return {
        "samples": total,
        "inclusive_pct": shares(inclusive),
        "self_pct": shares(own),
    }


def _git(*args: str) -> str:
    """The output of a git command run in this repo."""
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


# The fits.


def _slope(points: list[tuple[float, float]]) -> float:
    """The least-squares slope of log y on log x."""
    xs = [math.log(x) for x, _ in points]
    ys = [math.log(y) for _, y in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den


def presented(rows: list[dict]) -> list[dict]:
    """The rows in the order OPS presents parts and operations, then by size."""
    order = {(part, op): i for i, (part, op) in enumerate(_ordered())}
    return sorted(
        rows, key=lambda r: (order.get((r["part"], r["op"]), 999), r["n"], r["lib"])
    )


def _ordered() -> list[tuple[str, str]]:
    return [(part, op) for part, ops in OPS.items() for op in ops]


def fits(rows: list[dict]) -> dict:
    """Per part, operation and library: slopes over the largest three sizes."""
    series: dict[tuple, dict[int, dict]] = {}
    for row in rows:
        if "first_s" not in row:
            continue
        key = (row["part"], row["op"], row["lib"])
        # the synthetic rows stand for real ones from their size on
        if row["fill"] == "real files" and row["part"] == "index":
            if row["n"] >= REAL_MAX:
                continue
        series.setdefault(key, {})[row["n"]] = row
    out = {}
    order = {key: i for i, key in enumerate(_ordered())}
    keys = sorted(series, key=lambda k: (order.get(k[:2], 999), k[2]))
    for (part, op, lib), by_n in ((k, series[k]) for k in keys):
        sizes = sorted(by_n)[-3:]
        if len(sizes) < 3:
            continue
        top = by_n[sizes[-1]]
        entry = {"sizes": sizes}
        for field in ("first_s", "again_s", "peak_rss", "index_bytes"):
            points = [(n, by_n[n].get(field)) for n in sizes]
            if any(not y for _, y in points):
                continue
            slope = _slope(points)
            entry[f"{field}_slope"] = round(slope, 3)
            entry[f"{field}_at_1e7"] = top[field] * (1e7 / sizes[-1]) ** slope
        # the fit's slope is held down by the interpreter's fixed RSS, so
        # memory is also carried to 1e7 linearly above the smallest setup
        base = min(by_n[n]["setup_rss"] for n in sizes)
        growth = (top["peak_rss"] - base) * 1e7 / sizes[-1]
        entry["peak_rss_linear_at_1e7"] = base + growth
        seconds = entry.get("first_s_at_1e7", 0)
        rss = max(entry.get("peak_rss_at_1e7", 0), entry["peak_rss_linear_at_1e7"])
        entry["flag"] = (
            entry.get("first_s_slope", 0) > 1.15 or seconds > 60 or rss > 16 * 2**30
        )
        out[f"{part} | {op} | {lib}"] = entry
    return out


def main():
    """Measure the parts asked for, or fit what was measured."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("command", choices=("run", "worker", "fit"))
    parser.add_argument("target", nargs="?", help="WORK, or a worker's spec")
    parser.add_argument("--parts", default="ops,real,synthetic,memory")
    parser.add_argument("--sizes", default="", help="comma separated, to override")
    args = parser.parse_args()
    if args.command == "worker":
        spec = json.loads(Path(args.target).read_text())
        Path(spec["out"]).write_text(json.dumps(worker(spec), default=str))
        return
    if args.command == "fit":
        data = json.loads(RESULTS.read_text())
        data["rows"] = presented(data["rows"])
        data["fits"] = fits(data["rows"])
        RESULTS.write_text(json.dumps(data, indent=2, default=str) + "\n")
        return
    work = Path(args.target).resolve()
    work.mkdir(parents=True, exist_ok=True)
    driver = Driver(work)
    chosen = [int(float(x)) for x in args.sizes.split(",") if x]
    for part in args.parts.split(","):
        if part == "ops":
            driver.ops_sizes(chosen or SIZES["ops"])
        elif part == "real":
            driver.real_sizes(chosen or SIZES["walk"])
        elif part == "synthetic":
            sizes = chosen or [x for x in SIZES["index"] if x >= REAL_MAX]
            driver.synthetic_sizes(sizes)
        elif part == "memory":
            driver.memory_sizes(chosen or SIZES["memory"])


if __name__ == "__main__":
    main()
