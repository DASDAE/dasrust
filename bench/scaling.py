"""
Scaling toward ten million patches, daso3 beside dascore.

Seven parts, at geometric sizes:
- ops: the spool's operational work over N tiny DASDAE files on an index
  that already exists, every sample loaded: iteration, spool[i], chunking
  then iterating, merging, and a narrow select then iterating, with
  patches/s and MB/s;
- realistic: the same work over N 4 MB members (`members.py`), contiguous
  and in gzip chunks, each warm and cold: iteration, chunking then
  iterating, merging, and a window select then iterating. Cold drops each
  file's pages (`posix_fadvise` DONTNEED) after the spool is made and
  before the timed call, and refuses to time it if mincore finds over 1% of
  the pages still cached; a timed read of a few files straight after a drop
  shows that it took. At the smallest size the libraries' patches are
  first checked to hold the same samples, and a call whose patches differ
  marks its rows as disagreeing;
- walk: a fresh index, a no-op update and an update with 1% of the files
  rewritten, over N tiny DASDAE files (hard links to one set the writer
  made, a library's own folder each);
- index: queries of an index-backed spool of N rows: open and
  get_contents, len, a narrow and a wide time select, a station select,
  spool[i] and chunk planning. Up to 1e5 the indexes are the walk's of real
  files; past that, synthetic rows that summarize files as the walk's do
  (one continuous timeline per station, five stations, a stepped time
  coordinate), written through dascore's index backend in batches;
- varied: the index queries on synthetic rows that are not copies of one
  summary: a gap every ten files, two stations of five stored time-major,
  and an attr whose value differs in every file (dropped where chunking
  merges them);
- memory: a spool of N tiny patches in memory: chunking then iterating
  with every sample loaded, construction, alone and with get_contents,
  get_contents, a narrow time select and chunk planning;
- the index file's size per row.

Every (part, operation, size, library) runs in its own subprocess under a
cap (12 GB, 20 GB for the realistic part) and a timeout, on an idle box,
once per round: the libraries interleave, in alternating order, and a row
past about 1 GB takes at least three rounds, each started at a load under
2 (`fair.py`). daso3 runs again at one thread ("daso3 1t") in the parts
that load data and in the walk. Each timed call follows an untimed reset
that makes its input fresh (a new spool object, the index put back);
"first" is that call, "again" the same call repeated on the same input
(not where the call loads data), in a loop of 1,000 where it takes under a
millisecond. A round's time is the median of three calls, one past a
minute, or up to 1,000 within five seconds where a first call takes under
a millisecond; a row's is the median of its rounds. Peak RSS is the
subprocess's high-water mark over the operation and its resets. A row
records whether every library's output agrees.

    OMP_NUM_THREADS=1 .venv/bin/python bench/scaling.py run WORK \
        [--parts ops,realistic,real,synthetic,varied,memory] \
        [--sizes 1e3,1e4] [--rounds 2]
    .venv/bin/python bench/scaling.py fit

writes bench/results/scaling.json after every measurement.
"""

import argparse
import ctypes
import hashlib
import inspect
import json
import math
import mmap
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import fair
import members
import numpy as np
from idle import load, wait_idle

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "bench" / "results" / "scaling.json"
INDEX = ".dascore_index.sqlite3"
LIBRARIES = ("daso3", "dascore")
# The parts whose daso3 rows run at one thread too: those loading data, and
# the walk, which stats on the pool.
ONE_THREAD_PARTS = ("ops", "realistic", "walk")
CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G"]
CAP += ["-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"]
# The realistic part holds up to 4 GB of page cache beside a 4 GB output.
CAP_LARGE = [x.replace("12G", "20G") for x in CAP]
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
# The varied rows: a gap of GAP after every GAP_EVERY files of a station.
GAP, GAP_EVERY = np.timedelta64(2, "s"), 10
# The realistic part's member sets, by the fill its rows record.
REALISTIC = {"contiguous": "realistic", "gzip": "realistic-gzip"}
MEMBER_BYTES = 4 * math.prod(members.SHAPES["realistic"])
# A first call under a millisecond is sampled for up to this many seconds.
QUICK_S = 5.0

SIZES = {
    "ops": (1_000, 10_000, 100_000, 200_000),
    "realistic": (100, 300, 1_000),
    "varied": (1_000_000,),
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
    "realistic": tuple(
        f"{op}, {cache}"
        for op in (
            "iterate, loading",
            "chunk(time=60) then iterate, loading",
            "merge: chunk(time=None), loading",
            "select(time=window) then iterate, loading",
        )
        for cache in ("warm", "cold")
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


def start_of(i: int, varied: bool = False):
    """The i-th file's first time; with varied, after a gap every GAP_EVERY."""
    k = where(i)[1]
    return START + k * SPAN + (k // GAP_EVERY * GAP if varied else 0)


def libraries(part: str, op: str) -> tuple[str, ...]:
    """The libraries an operation runs on: daso3 at one thread too where due."""
    if part in ONE_THREAD_PARTS or op.endswith("loading"):
        return ("daso3", "daso3 1t", "dascore")
    return LIBRARIES


def nth_patch(base, i: int, varied: bool = False):
    """
    The i-th patch: its station, at its place on the station's timeline;
    with varied, its own file attr, and time-major on odd stations.
    """
    station = where(i)[0]
    patch = base.update_coords(time_min=start_of(i, varied))
    patch = patch.update_attrs(station=f"S{station}")
    if not varied:
        return patch
    patch = patch.update_attrs(file_id=f"F{i:08d}")
    return patch.transpose("time", "distance") if station % 2 else patch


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


def _more(first: list[float], spent: float) -> bool:
    """
    Whether to take another first call: three, one past a minute, or up to
    fair.LOOP within QUICK_S where a call takes under a millisecond.
    """
    if not first:
        return True
    if first[0] > 60:
        return False
    if first[0] < fair.SUB_MS:
        return len(first) < fair.LOOP and spent < QUICK_S
    return len(first) < 3


def measure(call, reset, again_too: bool = True, warm: bool = False) -> dict:
    """
    Time call(reset()) as `_more` says, after one untimed call if warm, and
    call again on the same input for the first three if again_too, in a loop
    where that takes under a millisecond; peak RSS over all of it.
    """
    setup_rss = _status("VmRSS:")
    if warm:
        call(reset())
    Path("/proc/self/clear_refs").write_text("5")
    first, again, began = [], [], time.perf_counter()
    while _more(first, time.perf_counter() - began):
        state = reset()
        start = time.perf_counter()
        out = call(state)
        first.append(time.perf_counter() - start)
        if again_too and len(again) < 3:
            start = time.perf_counter()
            call(state)
            again.append(fair.per_call(call, state, time.perf_counter() - start))
    return {
        "first_s": statistics.median(first),
        "again_s": statistics.median(again) if again else None,
        "runs": len(first),
        "first_runs_s": first[:20],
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
    """The library under test; "daso3 1t" is daso3, its threads set by the driver."""
    if name.startswith("daso3"):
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
    """
    An index query operation over spec's root; the varied rows chunk with
    their differing file attr dropped, as merging them needs.
    """
    root, n, op = spec["root"], spec["n"], spec["op"]
    win = windows(n)
    conflict = "drop" if spec["fill"] == "synthetic, varied" else "raise"
    calls = {
        "open and get_contents": lambda _: dc.spool(root).get_contents(),
        "len": lambda _: len(dc.spool(root)),
        "select(time=narrow)": lambda s: s.select(time=win["narrow"]).get_contents(),
        "select(time=wide)": lambda s: s.select(time=win["wide"]).get_contents(),
        "select(station=)": lambda s: s.select(station="S2").get_contents(),
        "spool[i]": lambda s: s[win["row"]],
        "chunk(time=60) planning": lambda s: s.chunk(
            time=60, conflict=conflict
        ).get_contents(),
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


def _realistic_patches(n: int) -> dict:
    """The realistic part's calls: each the patches it gives from a spool."""
    span = members.times(*members.window(n, members.SHAPES["realistic"]))
    return {
        "iterate, loading": lambda s: s,
        "chunk(time=60) then iterate, loading": lambda s: s.chunk(time=60),
        "merge: chunk(time=None), loading": lambda s: s.chunk(time=None),
        "select(time=window) then iterate, loading": lambda s: s.select(time=span),
    }


def _drop(paths) -> None:
    """Drop the files' pages from the page cache, flushing them first."""
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _resident(paths) -> float:
    """
    The share of the files' pages in the page cache: mincore of a mapping,
    which faults nothing in.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.mmap.argtypes += [ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    page, resident, total = mmap.PAGESIZE, 0, 0
    for path in paths:
        size = os.path.getsize(path)
        fd = os.open(path, os.O_RDONLY)
        try:
            at = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if at in (None, ctypes.c_void_p(-1).value):
                raise OSError(ctypes.get_errno(), f"mmap of {path}")
            pages = ctypes.create_string_buffer(-(-size // page))
            found = libc.mincore(at, size, pages)
            libc.munmap(at, size)
            if found:
                raise OSError(ctypes.get_errno(), f"mincore of {path}")
        finally:
            os.close(fd)
        resident += int((np.frombuffer(pages.raw, np.uint8) & 1).sum())
        total += len(pages.raw)
    return resident / max(total, 1)


def _cold(paths) -> None:
    """Drop the files' pages, and refuse to go on if they stay cached."""
    _drop(paths)
    if (share := _resident(paths)) > 0.01:
        raise RuntimeError(f"{share:.1%} of the pages stayed cached after a drop")


def _read_s(paths) -> float:
    """Seconds to read the files whole."""
    start = time.perf_counter()
    for path in paths:
        with open(path, "rb", buffering=0) as fi:
            while fi.read(1 << 22):
                pass
    return time.perf_counter() - start


def _drop_check(paths) -> dict:
    """
    A read of a few files warm, then straight after their pages are
    dropped, and the share of their pages cached after the drop.
    """
    some = paths[:8]
    _read_s(some)
    warm = _read_s(some)
    _drop(some)
    resident = _resident(some)
    cold = _read_s(some)
    _drop(some)
    out = {"warm_read_s": warm, "cold_read_s": cold, "slower": cold / warm}
    return out | {"resident_after_drop": resident}


def _realistic(dc, spec: dict) -> dict:
    """A realistic operation over spec's indexed root, warm or cold."""
    root, n = Path(spec["root"]), spec["n"]
    name, cache = spec["op"].rsplit(", ", 1)
    patches = _realistic_patches(n)[name]
    files = sorted(root.glob("*.h5"))
    checked = _drop_check(files) if cache == "cold" else None

    def reset():
        spool = dc.spool(root)
        if cache == "cold":
            _cold(files)
        return spool

    index = root / INDEX
    before = index.stat().st_mtime_ns
    result = measure(
        lambda s: _loaded(patches(s)), reset, again_too=False, warm=cache == "warm"
    )
    result["index_written"] = index.stat().st_mtime_ns != before
    return _throughput(result | {"drop_check": checked})


def _digest(patch) -> str:
    """A patch's dims, shape, dtype, time span and samples, hashed."""
    data = np.ascontiguousarray(np.asarray(patch.data))
    time_ = patch.get_coord("time")
    found = hashlib.blake2b(digest_size=16)
    head = (patch.dims, data.shape, str(data.dtype), str(time_.min()), str(time_.max()))
    found.update(repr(head).encode())
    found.update(data)
    return found.hexdigest()


def _check(dc, spec: dict) -> dict:
    """Each realistic call's patches, hashed, to compare across libraries."""
    out = {}
    for name, patches in _realistic_patches(spec["n"]).items():
        digests = [_digest(p) for p in patches(dc.spool(spec["root"]))]
        out[name] = {"patches": len(digests), "digest": _hex(*digests)}
    return out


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


def _synthetic_batch(
    templates: dict, root: Path, rows: range, real: dict, varied: bool = False
) -> list:
    """
    The summaries of rows, each a copy of its station's template at its
    place; with varied, its own file attr too.
    """
    import pandas as pd  # noqa: PLC0415
    from dascore.utils.patch import get_patch_names  # noqa: PLC0415

    first = next(iter(templates.values()))
    starts = [start_of(i, varied) for i in rows]
    ends = [x + SPAN - STEP for x in starts]
    frame = pd.DataFrame(
        {
            "acquisition_key": first.attrs.acquisition_key,
            "tag": first.attrs.tag,
            "time_min": starts,
            "time_max": ends,
        }
    )
    keys = get_patch_names(frame).tolist()
    out = []
    for i, key, t0, t1 in zip(rows, keys, starts, ends, strict=True):
        if i in real:
            out.append(real[i])
            continue
        station = where(i)[0]
        template = templates[station]
        coords = dict(template.coords)
        coords["time"] = template.coords["time"].model_copy(
            update={"min": t0, "max": t1, "data_id": _hex("time", i)}
        )
        update = {"station": f"S{station}", "data_id": _hex("data", i)}
        if varied:
            update["file_id"] = f"F{i:08d}"
        attrs = template.attrs.model_copy(update=update)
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
    middle rows of every station, which spool[i] reads; each station's rows
    copy its real file's summary.
    """
    import dascore  # noqa: PLC0415
    from dascore.config import get_config  # noqa: PLC0415
    from dascore.io.index.backend import get_backend  # noqa: PLC0415
    from dascore.io.index.indexer import snap_text  # noqa: PLC0415
    from dascore.io.index.ingest import summaries_to_records  # noqa: PLC0415

    root, n, varied = Path(spec["root"]), spec["n"], spec.get("varied", False)
    start = time.perf_counter()
    base = base_patch(dascore)
    middle = windows(n)["row"]
    real = {}
    for i in range(middle, middle + STATIONS):
        path = root / relpath(i)
        path.parent.mkdir(parents=True, exist_ok=True)
        dascore.write(nth_patch(base, i, varied), path, "DASDAE")
        (real[i],) = dascore.scan(path, progress=None)
    templates = {where(i)[0]: real[i] for i in real}
    for i, template in real.items():
        (check,) = _synthetic_batch(templates, root, range(i, i + 1), {}, varied)
        assert check.source_patch_key == template.source_patch_key
        assert check.coords["time"].max == template.coords["time"].max
        same = {"exclude": {"data_id"}}
        assert check.attrs.model_dump(**same) == template.attrs.model_dump(**same)
    stat = (root / relpath(middle)).stat()
    backend = get_backend(root / INDEX)
    backend.set_decode(snap_text(None), get_config().max_shift)
    for first in range(0, n, BATCH):
        rows = range(first, min(n, first + BATCH))
        batch = _synthetic_batch(templates, root, rows, real, varied)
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
    daso3's index of spec's root: of the first n files of spec's files
    folder, linked in and updated BUILD_BATCH files at a time, or of the
    root as it stands where no folder is given.
    """
    import daso3  # noqa: PLC0415

    root, files = Path(spec["root"]), spec.get("files")
    start = time.perf_counter()
    batches = range(0, spec["n"], BUILD_BATCH) if files else (None,)
    for first in batches:
        for i in range(first, min(spec["n"], first + BUILD_BATCH)) if files else ():
            path = root / relpath(i)
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(Path(files) / relpath(i), path)
        daso3.spool(root).update(progress=None)
    return {
        "seconds": time.perf_counter() - start,
        "peak_rss": _status("VmHWM:"),
        "index_bytes": _index_bytes(root),
    }


def _make_members(spec: dict) -> dict:
    """A member set's first n files, written by dascore."""
    start = time.perf_counter()
    paths = members.write(Path(spec["data"]), spec["set"], spec["n"])
    return {
        "seconds": time.perf_counter() - start,
        "bytes": sum(x.stat().st_size for x in paths),
    }


def worker(spec: dict) -> dict:
    """Run one worker's job, in this subprocess."""
    makers = {"files": _make_files, "synthetic": _make_synthetic}
    makers |= {"build": _build_index, "members": _make_members}
    if spec["job"] in makers:
        return makers[spec["job"]](spec)
    dc = _library(spec["lib"])
    jobs = {"ops": _ops, "walk": _walk, "index": _query, "memory": _memory}
    jobs |= {"realistic": _realistic, "check": _check}
    out = jobs[spec["job"]](dc, spec)
    if spec["lib"] != "dascore":
        out["threads"] = dc.get_num_threads()
    return out


# The driver.


class Driver:
    """The measurements, in order, saved after each one."""

    def __init__(self, work: Path, rounds: int = 2):
        self.work, self.rounds = work, rounds
        self.data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        self.data.setdefault("rows", [])
        self.data.setdefault("made", [])
        self.data.setdefault("profiles", {})
        self.data.setdefault("check", {})
        self.stopped: dict[tuple, tuple[int, str]] = {}
        # every row records this run, so the report pairs only rows run together
        self.run_id = datetime.now(UTC).isoformat(timespec="seconds")
        # the realistic calls whose patches differ between libraries, by fill
        self.differ: set[tuple[str, str]] = set()

    def save(self) -> None:
        """Write the results file whole."""
        self.data.update(
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            commit=_git("rev-parse", "--short", "HEAD"),
            omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
            cap=" ".join(CAP),
            cap_realistic=" ".join(CAP_LARGE),
            layout=(
                f"{STATIONS} stations, files and patches of {SHAPE[0]} channels by "
                f"{SHAPE[1]} samples at 0.1 s, one continuous timeline each; "
                "realistic: members.py's 4 MB members, one timeline"
            ),
        )
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(self.data, indent=2, default=str) + "\n")

    def run(self, spec: dict, profile: Path | None = None, strict=False) -> dict:
        """One worker subprocess under its cap; its result or its error."""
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
        env = dict(os.environ, OMP_NUM_THREADS="1") | fair.env_for(spec.get("lib", ""))
        cap = CAP_LARGE if spec["job"] in ("realistic", "check", "members") else CAP
        start_load = wait_idle(need_load=strict)
        start = time.perf_counter()
        done = subprocess.run(
            [*cap, "timeout", str(spec.get("timeout", TIMEOUT_S)), *command],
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
        self, part: str, op: str, n: int, fill: str, last: bool, nbytes: float = 0
    ) -> None:
        """
        Measure one operation at one size on each of its libraries, unless
        stopped, in interleaved rounds, and record a row for each; profile
        daso3's at the last size it runs if its fit is flagged.
        """
        rows, specs = {}, {}
        for lib in libraries(part, op):
            rows[lib] = {"part": part, "op": op, "n": n, "lib": lib, "fill": fill}
            if why := self.skipped(part, op, n, lib):
                rows[lib]["skipped"] = why
            else:
                specs[lib] = {"job": part, "op": op, "n": n, "lib": lib, "fill": fill}
                specs[lib] |= self.paths(part, n, lib, fill)
        strict = n >= 100_000 or nbytes > fair.LARGE_BYTES
        rounds: dict[str, list] = {lib: [] for lib in specs}
        for round_ in range(fair.rounds_for(nbytes, self.rounds)):
            for lib in fair.order(specs, round_):
                rounds[lib].append(self.run(specs[lib], strict=strict))
        for lib in specs:
            rows[lib] |= fair.combined(rounds[lib])
            if "patches_per_s" in rows[lib]:
                rows[lib] = _throughput(rows[lib])
        ran = [lib for lib in specs if "out" in rows[lib]]
        outs = {repr(_comparable(rows[lib]["out"])) for lib in ran}
        checked = (fill, op.rpartition(", ")[0]) not in self.differ
        for lib in rows:
            rows[lib] |= {"run": self.run_id, "read_bytes": nbytes}
        for lib in specs:
            agrees = len(outs) == 1 and checked
            rows[lib]["agrees"] = agrees if len(ran) > 1 else None
        for row in rows.values():
            self.data["rows"].append(row)
            print(json.dumps({k: row.get(k) for k in _SHOWN}), flush=True)
        # judged once recorded, so a flagged fit includes this size
        for lib, spec in specs.items():
            stops = self.judge(rows[lib])
            if lib == "daso3" and (last or stops):
                self.profile_if_flagged(rows[lib], spec)
        self.save()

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
        name = fit_name(row)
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
        """
        The folders a job reads: daso3 at one thread reads daso3's, except
        in the walk, which writes its index.
        """
        if part == "memory":
            return {}
        folder = "daso3" if lib == "daso3 1t" and part != "walk" else _folder(lib)
        if part == "ops":
            return {"root": str(self.work / f"ops-{n}-{folder}")}
        if part == "realistic":
            return {"root": str(self.work / f"realistic-{fill}-{n}-{folder}")}
        if fill.startswith("synthetic"):
            return {"root": str(self.work / _folder(f"{fill}-{n}"))}
        root = self.work / f"walk-{n}-{folder}"
        return {"root": str(root), "saved": str(root.with_suffix(".index"))}

    def make(self, spec: dict, what: str) -> dict:
        """Run a job that makes data, recorded in made; its record."""
        record = self.run(spec | {"timeout": spec.get("timeout", 7200)})
        self.data["made"].append({"what": what} | record)
        self.save()
        return record

    def make_files(self, n: int) -> None:
        """The written files, n of them, under work/files."""
        root = str(self.work / "files")
        record = self.make({"job": "files", "n": n, "root": root}, f"{n} files")
        if "error" in record:
            raise SystemExit(record["error"])

    def link(self, n: int) -> None:
        """A folder per walk library of hard links to the first n files."""
        for lib in libraries("walk", ""):
            root = self.work / f"walk-{n}-{_folder(lib)}"
            shutil.rmtree(root, ignore_errors=True)
            for i in range(n):
                path = root / relpath(i)
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(self.work / "files" / relpath(i), path)

    def unlink(self, n: int) -> None:
        """Remove a size's folders."""
        for lib in libraries("walk", ""):
            root = self.work / f"walk-{n}-{_folder(lib)}"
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
                self.measured("walk", op, n, "real files", n == largest)
            if n <= REAL_MAX:
                for op in OPS["index"]:
                    self.measured("index", op, n, "real files", False)
            self.unlink(n)
        shutil.rmtree(self.work / "files", ignore_errors=True)

    def synthetic_sizes(self, sizes, fill: str = "synthetic") -> None:
        """The index queries on synthetic indexes, varied or not."""
        for n in sizes:
            what = f"{fill} {n}"
            if self.free() - n * 6_000 < FREE_FLOOR:
                self.data["made"].append({"what": what, "error": "disk"})
                self.save()
                break
            root = Path(self.paths("index", n, "", fill)["root"])
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True)
            spec = {"job": "synthetic", "n": n, "root": str(root)}
            if "error" in self.make(spec | {"varied": fill != "synthetic"}, what):
                break
            for op in OPS["index"]:
                self.measured("index", op, n, fill, n == sizes[-1])
            shutil.rmtree(root, ignore_errors=True)

    def indexed_copies(
        self, roots: dict[str, Path], spec: dict, what: str, links=()
    ) -> bool:
        """
        daso3's index of roots["daso3"] by spec, after hard links to links
        are put there, and dascore's root a hard linked copy with the index
        copied; whether it was made.
        """
        for root in roots.values():
            shutil.rmtree(root, ignore_errors=True)
        roots["daso3"].mkdir(parents=True)
        for path in links:
            os.link(path, roots["daso3"] / path.name)
        spec = {"job": "build", "root": str(roots["daso3"]), "timeout": 3600} | spec
        if "error" in self.make(spec, what):
            return False
        shutil.copytree(roots["daso3"], roots["dascore"], copy_function=os.link)
        (roots["dascore"] / INDEX).unlink()
        shutil.copy2(roots["daso3"] / INDEX, roots["dascore"] / INDEX)
        return True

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
            spec = {"n": n, "files": str(self.work / "files")}
            if not self.indexed_copies(roots, spec, f"ops index {n}"):
                break
            for op in OPS["ops"]:
                self.measured("ops", op, n, "real files", n == largest)
            for root in roots.values():
                shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(self.work / "files", ignore_errors=True)

    def realistic_sizes(self, sizes) -> None:
        """
        The realistic calls over each member set at each size, on daso3's
        index of the members, copied for dascore; at the smallest size each
        library's patches are checked to hold the same samples first.
        """
        data, largest = self.work / "data", max(sizes)
        needed = sum(
            MEMBER_BYTES * largest
            for name in REALISTIC.values()
            if not members.path(data, name, largest - 1).exists()
        )
        if self.free() - needed < FREE_FLOOR:
            raise SystemExit("not enough disk for the members")
        for name in REALISTIC.values():
            spec = {"job": "members", "set": name, "n": largest, "data": str(data)}
            if "error" in (record := self.make(spec, f"{largest} {name} members")):
                raise SystemExit(record["error"])
        for fill, name in REALISTIC.items():
            for n in sorted(sizes):
                roots = {
                    lib: Path(self.paths("realistic", n, lib, fill)["root"])
                    for lib in LIBRARIES
                }
                links = [members.path(data, name, i) for i in range(n)]
                spec, what = {"n": n}, f"{name} index {n}"
                if not self.indexed_copies(roots, spec, what, links):
                    break
                if n == min(sizes):
                    self.check_values(fill, n)
                for op in OPS["realistic"]:
                    whole = not op.startswith("select")
                    nbytes = MEMBER_BYTES * n if whole else 0
                    self.measured("realistic", op, n, fill, n == largest, nbytes)
                for root in roots.values():
                    shutil.rmtree(root, ignore_errors=True)

    def check_values(self, fill: str, n: int) -> None:
        """
        Whether every library's realistic calls give the same patches; a call
        whose patches differ marks its rows of that fill as disagreeing.
        """
        found = {}
        for lib in libraries("realistic", ""):
            spec = {"job": "check", "n": n, "lib": lib}
            found[lib] = self.run(spec | self.paths("realistic", n, lib, fill))
        same = {}
        for call in _realistic_patches(n):
            got = [x.get(call) for x in found.values()]
            same[call] = None not in got and len(set(map(repr, got))) == 1
            if not same[call]:
                self.differ.add((fill, call))
        self.data["check"][f"realistic {fill} {n}"] = {"same": same, "found": found}
        self.save()
        print(json.dumps({"check": f"{fill} {n}", "same": same}), flush=True)

    def memory_sizes(self, sizes) -> None:
        """The memory spool operations."""
        for n in sizes:
            for op in OPS["memory"]:
                self.measured("memory", op, n, "memory", n == sizes[-1])


def _folder(name: str) -> str:
    """A library's or fill's name as part of a folder name."""
    return name.replace(", ", "-").replace(" ", "-")


def _comparable(out) -> str | dict | None:
    """What a call gave, without the class that gave it, to compare libraries."""
    return out.rpartition(" of ")[2] if isinstance(out, str) else out


_SHOWN = ("part", "op", "n", "lib", "first_s", "again_s", "peak_rss", "error")
_SHOWN += ("patches_per_s", "mb_per_s", "agrees", "skipped")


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
    """
    The rows in the order OPS presents parts and operations, then by fill,
    size and library.
    """
    order = {(part, op): i for i, (part, op) in enumerate(_ordered())}
    return sorted(
        rows,
        key=lambda r: (
            order.get((r["part"], r["op"]), 999),
            r["fill"],
            r["n"],
            r["lib"],
        ),
    )


def fit_name(row: dict) -> str:
    """
    The fit a row belongs to: its part, operation and library, and its
    member set in the realistic part.
    """
    name = f"{row['part']} | {row['op']} | {row['lib']}"
    return name + (f" | {row['fill']}" if row["part"] == "realistic" else "")


def _ordered() -> list[tuple[str, str]]:
    return [(part, op) for part, ops in OPS.items() for op in ops]


def fits(rows: list[dict]) -> dict:
    """
    Per fit (`fit_name`): slopes over the largest three sizes. The varied
    synthetic rows, at one size, have none.
    """
    series: dict[str, dict[int, dict]] = {}
    for row in rows:
        if "first_s" not in row or row["fill"] == "synthetic, varied":
            continue
        # the synthetic rows stand for real ones from their size on
        if row["fill"] == "real files" and row["part"] == "index":
            if row["n"] >= REAL_MAX:
                continue
        series.setdefault(fit_name(row), {})[row["n"]] = row
    out = {}
    order = {key: i for i, key in enumerate(_ordered())}
    keys = sorted(series, key=lambda k: (order.get(tuple(k.split(" | ")[:2]), 999), k))
    for name, by_n in ((k, series[k]) for k in keys):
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
        out[name] = entry
    return out


def main():
    """Measure the parts asked for, or fit what was measured."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("command", choices=("run", "worker", "fit"))
    parser.add_argument("target", nargs="?", help="WORK, or a worker's spec")
    parser.add_argument("--parts", default="ops,realistic,real,synthetic,varied,memory")
    parser.add_argument("--sizes", default="", help="comma separated, to override")
    parser.add_argument("--rounds", type=int, default=2, help="interleaved rounds")
    args = parser.parse_args()
    if args.command == "worker":
        spec = json.loads(Path(args.target).read_text())
        Path(spec["out"]).write_text(json.dumps(worker(spec), default=str))
        return
    if args.command == "fit":
        if not RESULTS.exists():
            raise SystemExit("No bench/results/scaling.json (untracked): run it first.")
        data = json.loads(RESULTS.read_text())
        data["rows"] = presented(data["rows"])
        data["fits"] = fits(data["rows"])
        RESULTS.write_text(json.dumps(data, indent=2, default=str) + "\n")
        return
    work = Path(args.target).resolve()
    work.mkdir(parents=True, exist_ok=True)
    driver = Driver(work, args.rounds)
    chosen = [int(float(x)) for x in args.sizes.split(",") if x]
    for part in args.parts.split(","):
        if part == "ops":
            driver.ops_sizes(chosen or SIZES["ops"])
        elif part == "realistic":
            driver.realistic_sizes(chosen or SIZES["realistic"])
        elif part == "varied":
            driver.synthetic_sizes(chosen or SIZES["varied"], "synthetic, varied")
        elif part == "real":
            driver.real_sizes(chosen or SIZES["walk"])
        elif part == "synthetic":
            sizes = chosen or [x for x in SIZES["index"] if x >= REAL_MAX]
            driver.synthetic_sizes(sizes)
        elif part == "memory":
            driver.memory_sizes(chosen or SIZES["memory"])


if __name__ == "__main__":
    main()
