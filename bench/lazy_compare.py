"""
daso3's lazy arrays beside dascore's and xdas's tiled and virtual arrays.

The contenders, each run in its own subprocess from its own venv:
- daso3: its LazyArray, an engine recipe filled on the engine's pool and
  then held, built from dascore's recipes and sources; "daso3 1t" is the
  same with the pool at one thread;
- dascore: its Recipe and LazyArray, at the pin;
- xdas tiles: xdas's TileArray, a manifest of per-axis tile sizes, each tile
  read through the PRODML engine's load_tile;
- xdas vds: xdas's VirtualStack of VirtualSources, read through an HDF5
  virtual dataset.

Members are (distance, time) float32 arrays laid end to end along time:
realistic (100 by 10,000) and tiny (10 by 100). Three groups:
- load: PRODML files every contender reads natively, warm in the page
  cache: a full load, a time window across four members, a tenth of the
  channels across every member, every tenth sample, and the first and the
  last member alone;
- compute: a mean along time over every member, and a max along time over
  the window;
- meta: arrays of synthetic sources, nothing read, up to a million members:
  build and memory per member, a small and a big slice, 20 chained slices,
  a transpose, concatenating two halves and every single-member array, and
  splitting into every member and into 1,000 windows.

Each (group, op, shape, size, contender) runs in its own subprocess under a
12 GB cap and a timeout, on an idle box. Times are medians of three, or one
past a minute, each on the same input built once (loads take a fresh view of
it, so nothing a contender held from an earlier read is reused); loads run
once untimed first, to warm the page cache. Peak RSS is the subprocess's
high-water mark over the timed calls, its input included.

    .venv/bin/python bench/lazy_compare.py make WORK
    .venv/bin/python bench/lazy_compare.py check WORK
    OMP_NUM_THREADS=1 .venv/bin/python bench/lazy_compare.py run WORK \
        [--groups load,compute,meta] [--sizes 1e3,1e4] [--who daso3,dascore]
    .venv/bin/python bench/lazy_compare.py fit

`run` writes bench/results/lazy-compare.json after every measurement; `fit`
adds the slopes and prints the tables.
"""

import argparse
import ctypes
import gc
import itertools
import json
import math
import os
import pickle
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import numpy as np

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "bench" / "results" / "lazy-compare.json"
XDAS = ROOT / ".scratch" / "tmp-m2" / "xdas"
XDAS_PYTHON = ROOT / ".scratch" / "tmp-m2" / "xdas-venv" / "bin" / "python"
CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G"]
CAP += ["-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"]
TIMEOUT_S = 900
# Growth stops past these, per operation and contender.
STOP_S, STOP_RSS = 600, 6 * 2**30
# A size predicted to hold more than this, its input or at its peak, is not run.
SETUP_RSS_MAX = 10 * 2**30

RAW = "/Acquisition/Raw[0]/RawData"
SHAPES = {"realistic": (100, 10_000), "tiny": (10, 100)}
START = np.datetime64("2024-01-01T00:00:00", "ns")
STEP = np.timedelta64(1, "ms")
FILES = {"realistic": 1_000, "tiny": 10_000}

WHO = ("daso3", "daso3 1t", "dascore", "xdas tiles", "xdas vds")
GROUPS = {
    "load": {
        "ops": (
            "full load",
            "time window across 4 members",
            "a tenth of the channels",
            "every 10th sample [:, ::10]",
            "first member",
            "last member",
        ),
        "shapes": ("realistic", "tiny"),
        "sizes": {"realistic": (100, 300, 1_000), "tiny": (100, 1_000, 10_000)},
        "who": WHO,
    },
    "compute": {
        "ops": ("mean along time", "max along time over the window"),
        "shapes": ("realistic", "tiny"),
        "sizes": {"realistic": (100, 300, 1_000), "tiny": (100, 1_000, 10_000)},
        "who": WHO,
    },
    "meta": {
        "ops": (
            "build",
            "small slice",
            "big slice",
            "20 chained x[:, 1:]",
            "transpose",
            "concat two halves",
            "concat single-member arrays",
            "split: every member",
            "split: 1,000 windows",
        ),
        "shapes": ("realistic",),
        "sizes": {"realistic": (1_000, 10_000, 100_000, 1_000_000)},
        "who": ("daso3", "dascore", "xdas tiles", "xdas vds"),
    },
}


# The layout every group shares.


def member(i: int, shape: tuple[int, int]) -> np.ndarray:
    """The samples of the i-th member."""
    return np.random.default_rng(i).random(shape, np.float32)


def file_path(data: Path, shape: str, i: int) -> Path:
    """The i-th file of a shape's set."""
    return data / shape / f"f_{i:05d}.h5"


def synthetic(n: int) -> tuple[list[str], list[str]]:
    """The paths and origin ids of n synthetic sources, never opened."""
    paths = [f"/data/das/prodml/f_{i:07d}.h5" for i in range(n)]
    return paths, [f"{i:032x}" for i in range(n)]


def keys(n: int, shape: tuple[int, int]) -> dict[str, tuple]:
    """The selection each load and compute operation makes."""
    channels, width = shape
    total = n * width
    start = (n // 2 - 2) * width + width // 2
    return {
        "full load": (slice(None), slice(None)),
        "time window across 4 members": (slice(None), slice(start, start + 3 * width)),
        "a tenth of the channels": (
            slice(channels * 4 // 10, channels * 5 // 10),
            slice(None),
        ),
        "every 10th sample [:, ::10]": (slice(None), slice(None, None, 10)),
        "first member": (slice(None), slice(0, width)),
        "last member": (slice(None), slice(total - width, total)),
    }


# The contenders, inside a worker.


class UnsupportedError(Exception):
    """An operation a contender cannot express."""


class Daso3:
    """daso3's LazyArray, built through dascore's recipes and sources."""

    notes: ClassVar[dict[str, str]] = {
        "every 10th sample [:, ::10]": "reads every sample, then strides"
    }

    def __init__(self, threads: int | None = None):
        from dascore.core.source import ArraySource  # noqa: PLC0415
        from dascore.lazy.recipe import Recipe  # noqa: PLC0415

        import daso3  # noqa: PLC0415 (a worker imports only its contender)

        if threads:
            daso3.set_num_threads(threads)
        self.lazy, self.concat_ = daso3.lazy.array.LazyArray, daso3._engine.lazy_concat
        self.recipe, self.source = Recipe, ArraySource
        self.threads = daso3.get_num_threads()
        self.convert_s: list[float] = []

    def columns(self, paths, ids, shape):
        """The array of synthetic sources, through dascore's columns."""
        recipe = self.recipe.from_columns(
            paths, shape, format="PRODML", version="2.1", source_dtype="float32",
            key="Raw[0]", origin_id=ids, axis=1,
        )  # fmt: skip
        start = time.perf_counter()
        out = self.lazy(recipe)
        self.convert_s.append(time.perf_counter() - start)
        return out

    def files(self, sources, paths, shape):
        """The array of the files' sources, as a spool's merge reads them."""
        return self.lazy(self.recipe.from_sources(sources, axis=1))

    def one(self, path, origin_id, shape):
        """A single-member array of one synthetic source."""
        return self.lazy(_source(self.source, path, origin_id, shape))

    def slice(self, x, key):
        """A lazy selection."""
        return x[key]

    def load(self, x, key):
        """The samples of a fresh view, as daso3 holds what it has read."""
        return np.asarray(x[...][key])

    def transpose(self, x):
        """The array transposed."""
        return x.T

    def concat(self, xs):
        """Arrays laid end to end along time."""
        return self.concat_(xs, axis=1)

    def split(self, x, cuts):
        """The pieces between cuts along time, a slice each."""
        return [x[:, a:b] for a, b in itertools.pairwise(cuts)]

    def mean(self, x):
        """The mean along time: numpy's, on the array read."""
        return np.mean(x[...], axis=1)

    def window_max(self, x, key):
        """The max along time over a window: numpy's, on the window read."""
        return np.max(x[...][key], axis=1)


class Dascore:
    """dascore's Recipe, read through its LazyArray."""

    notes: ClassVar[dict[str, str]] = {
        "mean along time": "loads first: a lazy patch refuses mean",
        "max along time over the window": "loads first: a lazy patch refuses max",
        "split: every member": "Recipe.rechunk, a table of arrays",
        "split: 1,000 windows": "Recipe.rechunk, a table of arrays",
    }

    def __init__(self):
        from dascore.core.source import ArraySource  # noqa: PLC0415
        from dascore.exceptions import ParameterError  # noqa: PLC0415
        from dascore.lazy.array import LazyArray  # noqa: PLC0415
        from dascore.lazy.recipe import Recipe, concat  # noqa: PLC0415

        self.recipe, self.lazy, self.concat_ = Recipe, LazyArray, concat
        self.source, self.refused = ArraySource, ParameterError

    def columns(self, paths, ids, shape):
        """The array of synthetic sources, from columns."""
        return self.recipe.from_columns(
            paths, shape, format="PRODML", version="2.1", source_dtype="float32",
            key="Raw[0]", origin_id=ids, axis=1,
        )  # fmt: skip

    def files(self, sources, paths, shape):
        """The array of the files' sources."""
        return self.recipe.from_sources(sources, axis=1)

    def one(self, path, origin_id, shape):
        """A single-member array of one synthetic source."""
        return self.recipe.from_source(_source(self.source, path, origin_id, shape))

    def slice(self, x, key):
        """A lazy selection."""
        try:
            return x[key]
        except self.refused as exc:
            raise UnsupportedError(f"ParameterError: {exc}") from exc

    def load(self, x, key):
        """The samples, read through dascore's LazyArray."""
        return np.asarray(self.lazy(self.slice(x, key)))

    def transpose(self, x):
        """The array transposed."""
        return x.transpose()

    def concat(self, xs):
        """Arrays laid end to end along time."""
        return self.concat_(xs, axis=1)

    def split(self, x, cuts):
        """The pieces between cuts along time: a table of arrays."""
        return x.rechunk(cuts, axis=1)

    def mean(self, x):
        """The mean along time, on the array read."""
        return np.mean(np.asarray(self.lazy(x)), axis=1)

    def window_max(self, x, key):
        """The max along time over a window, on the window read."""
        return np.max(self.load(x, key), axis=1)


class Tiles:
    """xdas's TileArray over the PRODML engine."""

    notes: ClassVar[dict[str, str]] = {
        "mean along time": "streams by tile rows along axis 0: here one row",
        "split: every member": "numpy.split, a list of tile arrays",
        "split: 1,000 windows": "numpy.split, a list of tile arrays",
    }

    def __init__(self):
        from xdas.virtual import TileArray  # noqa: PLC0415

        self.tiles = TileArray

    def columns(self, paths, ids, shape):
        """The array of synthetic sources, a (1, n) grid of tiles."""
        n = len(paths)
        grid = np.asarray(paths, dtype=object).reshape(1, n)
        return self.tiles.from_tiles(
            grid, [shape[0], np.full(n, shape[1])], "float32", "prodml"
        )

    def files(self, sources, paths, shape):
        """The array of the files, as `open_mfdataarray` makes it."""
        return self.columns(paths, None, shape)

    def one(self, path, origin_id, shape):
        """A single-tile array."""
        return self.tiles.from_tiles(path, list(shape), "float32", "prodml")

    def slice(self, x, key):
        """A lazy selection."""
        return x[key]

    def load(self, x, key):
        """The samples of a fresh selection, as a full read is cached."""
        return np.asarray(x[key])

    def transpose(self, x):
        """The array transposed."""
        return x.transpose()

    def concat(self, xs):
        """Arrays laid end to end along time."""
        return self.tiles.concat(xs, dim=1)

    def split(self, x, cuts):
        """The pieces between cuts along time, by numpy.split."""
        cuts = np.asarray(cuts)
        whole = (
            x if cuts[0] == 0 and cuts[-1] == x.shape[1] else x[:, cuts[0] : cuts[-1]]
        )
        return np.split(whole, (cuts[1:-1] - cuts[0]).tolist(), axis=1)

    def mean(self, x):
        """The mean along time, xdas's streaming reduction."""
        return np.mean(x, axis=1)

    def window_max(self, x, key):
        """The max along time over a window."""
        return np.max(x[key], axis=1)


class Vds:
    """xdas's VirtualStack of HDF5 virtual sources."""

    notes: ClassVar[dict[str, str]] = {
        "mean along time": "loads first: no lazy reductions",
        "max along time over the window": "loads first: no lazy reductions",
    }
    refuses: ClassVar[dict[str, str]] = {
        "transpose": "VirtualStack has no transpose; numpy's reads every member",
    }

    def __init__(self):
        from xdas.virtual import VirtualSource, VirtualStack  # noqa: PLC0415

        self.stack, self.source = VirtualStack, VirtualSource

    def columns(self, paths, ids, shape):
        """The stack of one virtual source per member."""
        return self.stack([self.source(p, RAW, shape, "float32") for p in paths], 1)

    def files(self, sources, paths, shape):
        """The stack of the files, as `open_mfdataarray` makes it."""
        return self.columns(paths, None, shape)

    def one(self, path, origin_id, shape):
        """One virtual source."""
        return self.source(path, RAW, shape, "float32")

    def slice(self, x, key):
        """A lazy selection."""
        try:
            return x[key]
        except NotImplementedError as exc:
            raise UnsupportedError(f"NotImplementedError: {exc}") from exc

    def load(self, x, key):
        """The samples, through a virtual dataset."""
        return np.asarray(self.slice(x, key))

    def transpose(self, x):
        """Not expressible: numpy's transpose would read every member."""
        raise UnsupportedError(self.refuses["transpose"])

    def concat(self, xs):
        """Arrays laid end to end along time, as xdas's concat joins stacks."""
        sources = [s for x in xs for s in (x.sources if hasattr(x, "sources") else [x])]
        return self.stack(sources, 1)

    def split(self, x, cuts):
        """The pieces between cuts along time, a slice each."""
        return [x[:, a:b] for a, b in itertools.pairwise(cuts)]

    def mean(self, x):
        """The mean along time, on the array read."""
        return np.mean(x, axis=1)

    def window_max(self, x, key):
        """The max along time over a window, on the window read."""
        return np.max(self.slice(x, key), axis=1)


def _source(kind, path: str, origin_id: str, shape: tuple[int, int]):
    """The ArraySource of one synthetic member."""
    return kind(
        path=path,
        format="PRODML",
        version="2.1",
        key="Raw[0]",
        windows=((0, shape[0]), (0, shape[1])),
        shape=shape,
        dtype=np.dtype("float32"),
        origin_id=origin_id,
        extent=shape,
    )


def contender(who: str):
    """The contender's adapter, its library imported."""
    if who == "daso3 1t":
        return Daso3(threads=1)
    kinds = {"daso3": Daso3, "dascore": Dascore, "xdas tiles": Tiles, "xdas vds": Vds}
    return kinds[who]()


# Measuring, inside a worker.


def _status(field: str) -> int:
    """A /proc/self/status memory field, in bytes."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1]) * 1024
    raise KeyError(field)


def _settled_rss() -> int:
    """Resident memory once garbage is collected and freed heap returned."""
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return _status("VmRSS:")


def measure(call, state, warm: bool = False) -> dict:
    """
    Time call(state) three times, or once past a minute, after one untimed
    call if warm; peak RSS over the timed calls.
    """
    if warm:
        call(state)
    setup_rss = _settled_rss()
    Path("/proc/self/clear_refs").write_text("5")
    runs, out = [], None
    while len(runs) < 3 and not (runs and runs[0] > 60):
        out = None
        start = time.perf_counter()
        out = call(state)
        runs.append(time.perf_counter() - start)
    return {
        "first_s": statistics.median(runs),
        "runs_s": runs,
        "setup_rss": setup_rss,
        "peak_rss": _status("VmHWM:"),
        "out": _describe(out),
    }


def _describe(out) -> str:
    """What a call gave, briefly, to show it did the work."""
    if hasattr(out, "shape"):
        return f"{type(out).__name__} of shape {tuple(out.shape)}"
    return f"{type(out).__name__} of {len(out)}"


def _meta(lib, op: str, n: int, shape: tuple[int, int]) -> dict:
    """One metadata operation on n synthetic members."""
    channels, width = shape
    total = n * width
    paths, ids = synthetic(n)
    if op == "build":
        # first, before timed builds leave freed memory for a build to reuse
        before = _settled_rss()
        built = lib.columns(paths, ids, shape)
        held = (_settled_rss() - before) / n
        del built
        out = measure(lambda _: lib.columns(paths, ids, shape), None)
        return out | {"bytes_per_member": held}
    if op == "concat two halves":
        half = n // 2
        parts = [lib.columns(paths[:half], ids[:half], shape)]
        parts.append(lib.columns(paths[half:], ids[half:], shape))
        return measure(lib.concat, parts)
    if op == "concat single-member arrays":
        parts = [lib.one(p, i, shape) for p, i in zip(paths, ids, strict=True)]
        return measure(lib.concat, parts)
    middle = (n // 2) * width + width // 4
    windows = width // 2 + np.round(np.arange(1_001) * (total - width) / 1_000)
    calls = {
        "small slice": lambda x: lib.slice(
            x, (slice(None), slice(middle, middle + 100))
        ),
        "big slice": lambda x: lib.slice(
            x, (slice(10, channels - 10), slice(width // 2, total - width // 2))
        ),
        "20 chained x[:, 1:]": lambda x: _chained(lib, x),
        "transpose": lib.transpose,
        "split: every member": lambda x: lib.split(x, np.arange(n + 1) * width),
        "split: 1,000 windows": lambda x: lib.split(x, windows.astype(np.int64)),
    }
    return measure(calls[op], lib.columns(paths, ids, shape))


def _chained(lib, x):
    """Twenty slices, each of the last."""
    for _ in range(20):
        x = lib.slice(x, (slice(None), slice(1, None)))
    return x


def _files(lib, spec: dict, n: int, shape: tuple[int, int]):
    """The contender's array over the first n files of a set."""
    data = Path(spec["data"])
    paths = [str(file_path(data, spec["shape"], i)) for i in range(n)]
    sources = None
    if isinstance(lib, Daso3 | Dascore):
        with open(data / spec["shape"] / "sources.pkl", "rb") as fi:
            sources = pickle.load(fi)[:n]
    return lib.files(sources, paths, shape)


def _loading(lib, spec: dict, n: int, shape: tuple[int, int]) -> dict:
    """One load or compute operation over n files."""
    x, op = _files(lib, spec, n, shape), spec["op"]
    window = keys(n, shape)["time window across 4 members"]
    if op == "mean along time":
        out = measure(lib.mean, x, warm=True)
    elif op == "max along time over the window":
        out = measure(lambda x: lib.window_max(x, window), x, warm=True)
    else:
        key = keys(n, shape)[op]
        out = measure(lambda x: lib.load(x, key), x, warm=True)
        if "first_s" in out:
            extents = zip(key, (shape[0], n * shape[1]), strict=True)
            size = math.prod(len(range(*k.indices(e))) for k, e in extents)
            out["mb_per_s"] = size * 4 / out["first_s"] / 1e6
    return out


def worker(spec: dict) -> dict:
    """Run one worker's job, in this subprocess."""
    if spec["job"] == "versions":
        return _versions(spec["who"])
    if spec["job"] == "check":
        return _check(spec)
    lib = contender(spec["who"])
    shape, base_rss = SHAPES[spec["shape"]], _settled_rss()
    if why := getattr(lib, "refuses", {}).get(spec["op"]):
        return {"unsupported": why}
    try:
        if spec["group"] == "meta":
            out = _meta(lib, spec["op"], spec["n"], shape)
        else:
            out = _loading(lib, spec, spec["n"], shape)
    except UnsupportedError as exc:
        out = {"unsupported": str(exc)}
    if note := lib.notes.get(spec["op"]):
        out["note"] = note
    if spec["op"] == "build" and (convert := getattr(lib, "convert_s", None)):
        out["convert_s"] = statistics.median(convert)
    out["threads"] = getattr(lib, "threads", 1)
    return out | {"base_rss": base_rss}


def _versions(who: str) -> dict:
    """The library versions this worker's venv runs."""
    import h5py  # noqa: PLC0415 (a worker imports only its contender)

    out = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "hdf5": h5py.version.hdf5_version,
    }
    if who.startswith("xdas"):
        import xarray  # noqa: PLC0415
        import xdas  # noqa: PLC0415

        return out | {"xdas": xdas.__version__, "xarray": xarray.__version__}
    import dascore  # noqa: PLC0415

    return out | {"dascore": dascore.__version__}


# The check, before anything is timed.


def _check(spec: dict) -> dict:
    """Whether each load and compute gives the samples the files hold."""
    lib = contender(spec["who"])
    shape, n = SHAPES[spec["shape"]], spec["n"]
    x = _files(lib, spec, n, shape)
    truth = np.concatenate([member(i, shape) for i in range(n)], axis=1)
    out = {}
    for op, key in keys(n, shape).items():
        try:
            out[op] = bool(np.array_equal(lib.load(x, key), truth[key]))
        except UnsupportedError as exc:
            out[op] = f"unsupported: {exc}"
    window = keys(n, shape)["time window across 4 members"]
    mean = np.asarray(lib.mean(x))
    out["mean along time"] = bool(np.allclose(mean, truth.mean(axis=1), rtol=1e-5))
    peak = np.asarray(lib.window_max(x, window))
    out["max along time over the window"] = bool(
        np.array_equal(peak, truth[window].max(axis=1))
    )
    if isinstance(lib, Daso3):
        import daso3  # noqa: PLC0415

        out["native window reads"] = daso3._engine.native_counts()[1]
    if isinstance(lib, Tiles | Vds):
        out |= _xdas_scan(spec, x, "tiles" if isinstance(lib, Tiles) else "hdf5")
    return out


def _xdas_scan(spec: dict, built, vtype: str) -> dict:
    """Whether xdas's own scan of the files gives the array built here."""
    import xdas  # noqa: PLC0415

    data = Path(spec["data"])
    paths = [str(file_path(data, spec["shape"], i)) for i in range(spec["n"])]
    scanned = xdas.open_mfdataarray(
        paths, dim="time", engine="prodml", vtype=vtype, swapped_dims=True,
        parallel=False,
    )  # fmt: skip
    same = np.array_equal(np.asarray(scanned.data), np.asarray(built))
    out = {"open_mfdataarray gives the same samples": bool(same)}
    if vtype == "tiles":
        out["open_mfdataarray gives the same manifest"] = bool(
            scanned.data.equals(built)
        )
    return out


# Making the files.


def make(data: Path) -> None:
    """Write each set's PRODML files through dascore, and their sources."""
    import dascore  # noqa: PLC0415 (the driver imports dascore only to make)

    for name, count in FILES.items():
        channels, width = SHAPES[name]
        folder = data / name
        folder.mkdir(parents=True, exist_ok=True)
        distance = dascore.get_coord(start=0.0, step=1.0, shape=(channels,), units="m")
        sources = []
        for i in range(count):
            path = file_path(data, name, i)
            if not path.exists():
                time_ = dascore.get_coord(
                    start=START + i * width * STEP, step=STEP, shape=(width,), units="s"
                )
                patch = dascore.Patch(
                    data=member(i, (channels, width)),
                    coords={"distance": distance, "time": time_},
                    dims=("distance", "time"),
                )
                dascore.write(patch, path, "PRODML")
            (meta,) = dascore.scan_payloads(path, progress=None)
            sources.append(meta._source)
        with open(folder / "sources.pkl", "wb") as fi:
            pickle.dump(sources, fi)
        print(f"{name}: {count} files", flush=True)


# The driver.


def python_of(who: str) -> str:
    """The interpreter of the contender's venv."""
    return str(XDAS_PYTHON) if who.startswith("xdas") else sys.executable


def _git(*args: str, cwd: Path = ROOT) -> str:
    """The output of a git command."""
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


class Driver:
    """The measurements, in order, saved after each one."""

    def __init__(self, work: Path):
        self.work = work
        self.data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        self.data.setdefault("rows", [])

    def save(self) -> None:
        """Write the results file whole."""
        self.data.update(
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            commit=_git("rev-parse", "--short", "HEAD"),
            xdas_commit=_git("rev-parse", "--short", "HEAD", cwd=XDAS),
            omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
            cap=" ".join(CAP),
            layout=(
                "(distance, time) float32 members laid end to end along time: "
                f"realistic {SHAPES['realistic']}, tiny {SHAPES['tiny']}, 1 ms; "
                "PRODML 2.1 files written by dascore, contiguous, warm in the "
                "page cache"
            ),
        )
        RESULTS.write_text(json.dumps(self.data, indent=2, default=str) + "\n")

    def run(self, spec: dict, strict: bool = False, timed: bool = True) -> dict:
        """
        One worker subprocess under the cap, on an idle box if timed (and a
        quiet one if strict); its result or its error.
        """
        from idle import load, wait_idle  # noqa: PLC0415 (the driver's only)

        spec_path, out_path = self.work / "spec.json", self.work / "out.json"
        spec = spec | {"out": str(out_path), "data": str(self.work / "data")}
        spec_path.write_text(json.dumps(spec))
        out_path.unlink(missing_ok=True)
        command = [python_of(spec["who"]), __file__, "worker", str(spec_path)]
        env = dict(os.environ, OMP_NUM_THREADS="1")
        start_load = wait_idle(need_load=strict) if timed else load()
        start = time.perf_counter()
        done = subprocess.run(
            [*CAP, "timeout", str(TIMEOUT_S), *command],
            env=env,
            cwd=ROOT / "bench",
            capture_output=True,
            text=True,
        )
        record = {
            "load_start": start_load,
            "load_end": load(),
            "wall_s": round(time.perf_counter() - start, 1),
        }
        if done.returncode == 0 and out_path.exists():
            return record | json.loads(out_path.read_text())
        tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
        return record | {"error": f"exit {done.returncode}: " + " | ".join(tail)}

    def versions(self) -> None:
        """Each venv's library versions."""
        found = {}
        for who in ("daso3", "xdas tiles"):
            found[python_of(who)] = self.run(
                {"job": "versions", "who": who}, timed=False
            )
        self.data["versions"] = found
        self.save()

    def check(self) -> None:
        """Every contender's samples against the files', before any timing."""
        found = {}
        for name, n in (("realistic", 10), ("tiny", 100)):
            for who in WHO:
                spec = {"job": "check", "who": who, "shape": name, "n": n}
                found[f"{name} {n} files | {who}"] = self.run(spec, timed=False)
                print(json.dumps(found[f"{name} {n} files | {who}"]), flush=True)
        self.data["check"] = found
        self.save()

    def done(self, key: tuple) -> bool:
        """Whether this measurement is already recorded."""
        return any(_key(row) == key for row in self.data["rows"])

    def skipped(self, key: tuple) -> str | None:
        """Why a measurement is not run, from the sizes before it."""
        smaller = sorted(
            (r for r in self.data["rows"]
             if _key(r)[:3] == key[:3] and r["who"] == key[4] and r["n"] < key[3]),
            key=lambda r: r["n"],
        )  # fmt: skip
        for row in smaller:
            if why := _stop(row):
                return why
        before = [r for r in smaller if "first_s" in r]
        if not before:
            return None
        last = before[-1]
        grow = key[3] / last["n"]
        # what grows is above the worker's memory before its input was built
        base = last.get("base_rss", before[0]["setup_rss"])
        held = base + (last["setup_rss"] - base) * grow
        peak = held + (last["peak_rss"] - last["setup_rss"]) * grow
        if max(held, peak) > SETUP_RSS_MAX:
            gib = max(held, peak) / 2**30
            return f"would hold ~{gib:.0f} GiB (from n={last['n']})"
        slope = 1.0
        if len(before) > 1:
            slope = _slope([(r["n"], r["first_s"]) for r in before[-2:]])
        guess = last["first_s"] * grow**slope
        if guess > STOP_S:
            return f"predicted ~{guess:.0f} s from n={last['n']} (slope {slope:.2f})"
        return None

    def measured(self, key: tuple, strict: bool) -> None:
        """Measure one operation at one size, unless stopped, and record it."""
        group, op, shape, n, who = key
        row = {"group": group, "op": op, "shape": shape, "n": n, "who": who}
        if self.done(key):
            return
        if why := self.skipped(key):
            row["skipped"] = why
        else:
            spec = {"job": "measure", "group": group, "op": op, "shape": shape}
            row |= self.run(spec | {"n": n, "who": who}, strict=strict)
        self.data["rows"].append(row)
        self.save()
        shown = ("op", "shape", "n", "who", "first_s", "peak_rss", "unsupported")
        shown += ("skipped", "error")
        print(json.dumps({k: row[k] for k in shown if k in row}), flush=True)

    def group(self, name: str, sizes: list[int], who: list[str]) -> None:
        """A group's operations, size by size, each contender beside daso3."""
        spec = GROUPS[name]
        for shape in spec["shapes"]:
            chosen = [n for n in spec["sizes"][shape] if not sizes or n in sizes]
            for op, n in itertools.product(spec["ops"], chosen):
                strict = n == spec["sizes"][shape][-1]
                for each in (w for w in spec["who"] if not who or w in who):
                    self.measured((name, op, shape, n, each), strict)


def _key(row: dict) -> tuple:
    return (row["group"], row["op"], row["shape"], row["n"], row["who"])


def _stop(row: dict) -> str | None:
    """Why no larger size runs after this row, if one does not."""
    n = row["n"]
    if "skipped" in row:
        return f"not run past n={n}, which was skipped"
    if "error" in row:
        return f"error at n={n}"
    if "first_s" in row and (row["first_s"] > STOP_S or row["peak_rss"] > STOP_RSS):
        return f"past 10 min or 6 GB at n={n}"
    return None


# The fits and tables.


def _slope(points: list[tuple[float, float]]) -> float:
    """The least-squares slope of log y on log x."""
    xs = [math.log(x) for x, _ in points]
    ys = [math.log(y) for _, y in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den


def fits(rows: list[dict]) -> dict:
    """Per operation, shape and contender: slopes over the largest three sizes."""
    series: dict[tuple, dict[int, dict]] = {}
    for row in rows:
        if "first_s" in row:
            key = (row["group"], row["op"], row["shape"], row["who"])
            series.setdefault(key, {})[row["n"]] = row
    out = {}
    for key, by_n in series.items():
        sizes = sorted(by_n)[-3:]
        if len(sizes) < 3:
            continue
        entry = {"sizes": sizes}
        for field in ("first_s", "peak_rss"):
            points = [(n, by_n[n][field]) for n in sizes]
            entry[f"{field}_slope"] = round(_slope(points), 3)
        out[" | ".join(key)] = entry
    return out


def _cell(row: dict | None, base: dict | None) -> str:
    """A table cell: the time, and its ratio to daso3's."""
    if row is None:
        return ""
    for field in ("unsupported", "skipped", "error"):
        if field in row:
            return f"{field}"
    seconds = row["first_s"]
    text = f"{seconds * 1e3:.3g} ms" if seconds < 1 else f"{seconds:.3g} s"
    if base is not None and "first_s" in base and row is not base:
        text += f" ({seconds / base['first_s']:.3g}x)"
    return text


def tables(data: dict) -> None:
    """Print each group's table, with ratios to daso3 and slopes."""
    rows = {_key(r): r for r in data["rows"]}
    slopes = data.get("fits", {})
    for name, spec in GROUPS.items():
        for shape in spec["shapes"]:
            who = spec["who"]
            print(f"\n### {name}, {shape} {SHAPES[shape]}\n")
            print("| op | n | " + " | ".join(who) + " |")
            print("|---|---|" + "---|" * len(who))
            for op, n in itertools.product(spec["ops"], spec["sizes"][shape]):
                base = rows.get((name, op, shape, n, "daso3"))
                cells = [_cell(rows.get((name, op, shape, n, w)), base) for w in who]
                if any(cells):
                    print(f"| {op} | {n:,} | " + " | ".join(cells) + " |")
            print("\n| op | " + " | ".join(who) + " |")
            print("|---|" + "---|" * len(who))
            for op in spec["ops"]:
                found = [slopes.get(f"{name} | {op} | {shape} | {w}") for w in who]
                cells = [f"{f['first_s_slope']:.2f}" if f else "" for f in found]
                print(f"| {op} | " + " | ".join(cells) + " |")


def main():
    """Make the files, check them, measure, or fit what was measured."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("command", choices=("make", "check", "run", "worker", "fit"))
    parser.add_argument("target", nargs="?", help="WORK, or a worker's spec")
    parser.add_argument("--groups", default="load,compute,meta")
    parser.add_argument("--sizes", default="", help="comma separated, to override")
    parser.add_argument("--who", default="", help="comma separated contenders")
    args = parser.parse_args()
    if args.command == "worker":
        spec = json.loads(Path(args.target).read_text())
        Path(spec["out"]).write_text(json.dumps(worker(spec), default=str))
        return
    if args.command == "fit":
        data = json.loads(RESULTS.read_text())
        data["fits"] = fits(data["rows"])
        RESULTS.write_text(json.dumps(data, indent=2, default=str) + "\n")
        tables(data)
        return
    work = Path(args.target).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.command == "make":
        make(work / "data")
        return
    driver = Driver(work)
    if args.command == "check":
        driver.versions()
        driver.check()
        return
    sizes = [int(float(x)) for x in args.sizes.split(",") if x]
    who = [x for x in args.who.split(",") if x]
    for name in args.groups.split(","):
        driver.group(name, sizes, who)


if __name__ == "__main__":
    main()
