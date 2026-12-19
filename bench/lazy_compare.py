"""
dasrust's lazy arrays beside dascore's and xdas's tiled and virtual arrays.

The contenders, each run in its own subprocess from its own venv:
- dasrust: its LazyArray, an engine recipe filled on the engine's pool and
  then held, built from sources through dascore's recipes; "dasrust 1t" is
  the same with the pool at one thread;
- dascore: its Recipe and LazyArray, at the pin;
- xdas tiles: xdas's TileArray, a manifest of per-axis tile sizes, each tile
  read through the PRODML engine's load_tile;
- xdas vds: xdas's VirtualStack of VirtualSources, read through an HDF5
  virtual dataset.

Members are (distance, time) float32 arrays laid end to end along time:
realistic (100 by 10,000) and tiny (10 by 100), from `members.py`. Four
groups:
- load: PRODML files every contender reads natively, warm in the page
  cache: a full load, a time window across four members, a tenth of the
  channels across every member, every tenth sample, and the first and the
  last member alone;
- compute: a mean along time over every member, and a max along time over
  the window;
- meta: arrays of synthetic sources, nothing read, up to a million members:
  build and memory per member, a small and a big slice, 20 chained slices,
  a transpose, concatenating two halves and every single-member array, and
  splitting into every member (the pieces as the split gives them, and
  each piece made) and into 1,000 windows;
- directory: what a user does from a folder of realistic files, warm in the
  page cache: a window across four members loaded, and the whole folder
  as one loaded array. dasrust and dascore through their spools (update,
  select, chunk(time=None)); xdas through `open_mfdataarray`, at its
  default scan workers (`scan_workers`, a process pool) and serially, the
  better of the two being xdas's best. "fresh" times a folder with no index,
  and xdas with no scan pool up; "kept" keeps the index, or the pool, from
  an untimed call before (a serial scan keeps nothing, so its two match).

Each (group, op, shape, size, contender) runs in its own subprocess under a
20 GB cap and a timeout, on an idle box, once per round: the contenders
interleave, in alternating order, and a row past about 1 GB takes at least
three rounds, each started at a load under 2 (`fair.py`). A round's time is
the median of three calls, or one past a minute, each on the same input
built once (loads take a fresh view of it, so nothing a contender held from
an earlier read is reused); a call under a millisecond is timed in a loop
of 1,000; loads run once untimed first, to warm the page cache. A row's time
is the median of its rounds. Peak RSS is the subprocess's high-water mark
over the timed calls, its input included. Each row records the run it came
from; a later run over the same WORK measures again what has no time, or
failed.

xdas runs from its own venv, in DASRUST_BENCH_XDAS (default
`.scratch/tmp-xdas`): a worktree of xdas at the compared commit in `xdas/`
and a venv with it installed in `xdas-venv/`, numpy and h5py at this venv's
versions:

    git -C XDAS_CHECKOUT worktree add --detach $DASRUST_BENCH_XDAS/xdas 8235e3e
    uv venv --python 3.13 $DASRUST_BENCH_XDAS/xdas-venv
    uv pip install --python $DASRUST_BENCH_XDAS/xdas-venv/bin/python \
        $DASRUST_BENCH_XDAS/xdas numpy==2.5.5 h5py==3.16.0

Then:

    .venv/bin/python bench/lazy_compare.py make WORK
    .venv/bin/python bench/lazy_compare.py check WORK
    OMP_NUM_THREADS=1 .venv/bin/python bench/lazy_compare.py run WORK \
        [--groups load,compute,meta,directory] [--sizes 1e3,1e4] \
        [--who dasrust,dascore] [--op "full load" --op ...] [--shapes tiny] \
        [--rounds 2]
    .venv/bin/python bench/lazy_compare.py fit

`run` writes bench/results/lazy-compare.json (or `--results NAME`'s
NAME.json) after every measurement; `fit` adds the slopes and prints the
tables. `--op` and `--shapes` run only the operations and shapes named, so
a long run can go in blocks, each releasing the bench lock.
"""

import argparse
import ctypes
import gc
import itertools
import json
import math
import os
import pickle
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import fair
import members
import numpy as np
from members import SHAPES, member

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "bench" / "results"
XDAS_HOME = Path(
    os.environ.get("DASRUST_BENCH_XDAS", ROOT / ".scratch" / "tmp-xdas")
).resolve()
XDAS = XDAS_HOME / "xdas"
XDAS_PYTHON = XDAS_HOME / "xdas-venv" / "bin" / "python"
# Room for a 4 GB output, the contender's copies and the page cache.
CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=20G"]
CAP += ["-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"]
TIMEOUT_S = 900
# Growth stops past these, per operation and contender.
STOP_S, STOP_RSS = 600, 6 * 2**30
# A size predicted to hold more than this, its input or at its peak, is not run.
SETUP_RSS_MAX = 10 * 2**30

RAW = "/Acquisition/Raw[0]/RawData"
FILES = {"realistic": 1_000, "tiny": 10_000}

WHO = ("dasrust", "dasrust 1t", "dascore", "xdas tiles", "xdas vds")
DIRECTORY_WHO = (*WHO, "xdas tiles serial", "xdas vds serial")
# Operations reading every sample of the array, which past fair.LARGE_BYTES
# take at least fair.LARGE_ROUNDS rounds.
WHOLE = (
    "full load",
    "every 10th sample [:, ::10]",
    "mean along time",
    "directory to one array, fresh",
    "directory to one array, kept",
)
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
            "split: every member, each made",
            "split: 1,000 windows",
        ),
        "shapes": ("realistic",),
        "sizes": {"realistic": (1_000, 10_000, 100_000, 1_000_000)},
        "who": ("dasrust", "dascore", "xdas tiles", "xdas vds"),
    },
    "directory": {
        "ops": tuple(
            f"{op}, {state}"
            for op in ("directory to a window", "directory to one array")
            for state in ("fresh", "kept")
        ),
        "shapes": ("realistic",),
        "sizes": {"realistic": (100, 300, 1_000)},
        "who": DIRECTORY_WHO,
    },
}


# The layout every group shares.


def synthetic(n: int) -> tuple[list[str], list[str]]:
    """The paths and origin ids of n synthetic sources, never opened."""
    paths = [f"/data/das/prodml/f_{i:07d}.h5" for i in range(n)]
    return paths, [f"{i:032x}" for i in range(n)]


def keys(n: int, shape: tuple[int, int]) -> dict[str, tuple]:
    """The selection each load and compute operation makes."""
    channels, width = shape
    total = n * width
    window = slice(*members.window(n, shape))
    return {
        "full load": (slice(None), slice(None)),
        "time window across 4 members": (slice(None), window),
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


class Dasrust:
    """dasrust's LazyArray, of dascore's recipes of the sources."""

    notes: ClassVar[dict[str, str]] = {
        "every 10th sample [:, ::10]": "reads every sample, then strides",
        "split: every member": "LazyArray.rechunk, pieces made when asked for",
        "split: 1,000 windows": "LazyArray.rechunk, pieces made when asked for",
    }

    def __init__(self, threads: int | None = None):
        from dascore.core.source import ArraySource  # noqa: PLC0415
        from dascore.extensions import Recipe  # noqa: PLC0415

        import dasrust  # noqa: PLC0415 (a worker imports only its contender)

        if threads:
            dasrust.set_num_threads(threads)
        self.lazy, self.concat_ = (
            dasrust.lazy.array.LazyArray,
            dasrust._engine.lazy_concat,
        )
        self.recipe, self.source = Recipe, ArraySource
        self.threads = dasrust.get_num_threads()

    def columns(self, paths, ids, shape):
        """The array of synthetic sources, of dascore's recipe of them."""
        sources = [
            _source(self.source, p, i, shape) for p, i in zip(paths, ids, strict=True)
        ]
        return self.lazy(self.recipe.from_sources(sources, axis=1))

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
        """The samples of a fresh view, as dasrust holds what it has read."""
        return np.asarray(x[...][key])

    def transpose(self, x):
        """The array transposed."""
        return x.T

    def concat(self, xs):
        """Arrays laid end to end along time."""
        return self.concat_(xs, axis=1)

    def split(self, x, cuts):
        """The pieces between cuts along time, each made when asked for."""
        return x.rechunk(cuts, axis=1)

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
        from dascore._lazy.recipe import concat  # noqa: PLC0415
        from dascore.core.source import ArraySource  # noqa: PLC0415
        from dascore.exceptions import ParameterError  # noqa: PLC0415
        from dascore.extensions import LazyArray, Recipe  # noqa: PLC0415

        self.recipe, self.lazy, self.concat_ = Recipe, LazyArray, concat
        self.source, self.refused = ArraySource, ParameterError

    def columns(self, paths, ids, shape):
        """The array of synthetic sources: dascore builds it of the sources."""
        sources = [
            _source(self.source, p, i, shape) for p, i in zip(paths, ids, strict=True)
        ]
        return self.recipe.from_sources(sources, axis=1)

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


class Spools:
    """A library's spool of a directory, as a user opens one."""

    notes: ClassVar[dict[str, str]] = {
        "fresh": "the index removed before each call",
        "kept": "the index of the untimed call before",
    }

    def __init__(self, who: str):
        if who.startswith("dasrust"):
            import dasrust as dc  # noqa: PLC0415 (a worker imports only its contender)

            if who == "dasrust 1t":
                dc.set_num_threads(1)
            self.threads = dc.get_num_threads()
        else:
            import dascore as dc  # noqa: PLC0415
        self.dc = dc

    def forget(self, root: Path) -> None:
        """Remove the directory's index."""
        for path in root.glob(f".{self.dc.__name__}_index*"):
            path.unlink()

    def spool(self, root: Path):
        """The directory's spool, its index brought up to date."""
        return self.dc.spool(root).update(progress=None)

    def window(self, root: Path, span: tuple) -> np.ndarray:
        """The samples of a time window, its members merged."""
        (patch,) = self.spool(root).select(time=span).chunk(time=None)
        return np.asarray(patch.data)

    def merged(self, root: Path) -> np.ndarray:
        """The samples of every member, merged."""
        (patch,) = self.spool(root).chunk(time=None)
        return np.asarray(patch.data)


class Scan:
    """xdas's `open_mfdataarray` of a directory, tiles or a virtual dataset."""

    notes: ClassVar[dict[str, str]] = {
        "fresh": "no scan pool up before each call",
        "kept": "the scan pool of the untimed call before",
    }

    def __init__(self, vtype: str, serial: bool):
        import xdas  # noqa: PLC0415 (a worker imports only its contender)
        from xdas.parallel import shutdown_scan_pool  # noqa: PLC0415

        self.open_ = xdas.open_mfdataarray
        self.vtype, self.shutdown = vtype, shutdown_scan_pool
        self.parallel = 1 if serial else xdas.config.get("scan_workers")
        self.threads = self.parallel
        if serial:
            self.notes = self.notes | {"kept": "a serial scan keeps nothing"}

    def forget(self, root: Path) -> None:
        """Shut the scan pool down."""
        self.shutdown()

    def open(self, root: Path):
        """The directory's data array, concatenated along time."""
        return self.open_(
            str(root / "*.h5"), dim="time", engine="prodml", vtype=self.vtype,
            swapped_dims=True, parallel=self.parallel,
        )  # fmt: skip

    def window(self, root: Path, span: tuple) -> np.ndarray:
        """The samples of a time window."""
        return np.asarray(self.open(root).sel(time=slice(*span)).data)

    def merged(self, root: Path) -> np.ndarray:
        """The samples of every member."""
        return np.asarray(self.open(root).data)


def contender(who: str, group: str = ""):
    """The contender's adapter, its library imported."""
    if group == "directory":
        if who.startswith("xdas"):
            vtype = "tiles" if "tiles" in who else "hdf5"
            return Scan(vtype, serial=who.endswith("serial"))
        return Spools(who)
    if who == "dasrust 1t":
        return Dasrust(threads=1)
    kinds = {
        "dasrust": Dasrust,
        "dascore": Dascore,
        "xdas tiles": Tiles,
        "xdas vds": Vds,
    }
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


def measure(call, state, warm: bool = False, reset=None) -> dict:
    """
    Time call(state) three times, or once past a minute, after one untimed
    call if warm and an untimed reset() before each if given; with no reset,
    a call under a millisecond is timed in a loop of fair.LOOP. Peak RSS
    over the timed calls.
    """
    if warm:
        call(state)
    setup_rss = _settled_rss()
    Path("/proc/self/clear_refs").write_text("5")
    runs, out = [], None
    while len(runs) < 3 and not (runs and runs[0] > 60):
        out = None
        if reset is not None:
            reset()
        start = time.perf_counter()
        out = call(state)
        took = time.perf_counter() - start
        runs.append(took if reset else fair.per_call(call, state, took))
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
        "split: every member, each made": lambda x: _made(
            lib.split(x, np.arange(n + 1) * width)
        ),
        "split: 1,000 windows": lambda x: lib.split(x, windows.astype(np.int64)),
    }
    return measure(calls[op], lib.columns(paths, ids, shape))


def _made(pieces):
    """The pieces, each made: a list of them."""
    return list(pieces)


def _chained(lib, x):
    """Twenty slices, each of the last."""
    for _ in range(20):
        x = lib.slice(x, (slice(None), slice(1, None)))
    return x


def _files(lib, spec: dict, n: int, shape: tuple[int, int]):
    """The contender's array over the first n files of a set."""
    data = Path(spec["data"])
    paths = [str(members.path(data, spec["shape"], i)) for i in range(n)]
    sources = None
    if isinstance(lib, Dasrust | Dascore):
        with open(data / spec["shape"] / "sources.pkl", "rb") as fi:
            sources = pickle.load(fi)[:n]
    return lib.files(sources, paths, shape)


def _loading(lib, spec: dict, n: int, shape: tuple[int, int]) -> dict:
    """One load or compute operation over n files."""
    x, op = _files(lib, spec, n, shape), spec["op"]
    window = keys(n, shape)["time window across 4 members"]
    if op == "mean along time":
        out = measure(lib.mean, x, warm=True)
        out["bytes"] = 4 * n * math.prod(shape)
    elif op == "max along time over the window":
        out = measure(lambda x: lib.window_max(x, window), x, warm=True)
        out["bytes"] = 4 * shape[0] * (window[1].stop - window[1].start)
    else:
        key = keys(n, shape)[op]
        out = measure(lambda x: lib.load(x, key), x, warm=True)
        extents = zip(key, (shape[0], n * shape[1]), strict=True)
        out["bytes"] = 4 * math.prod(len(range(*k.indices(e))) for k, e in extents)
    return out


def _directory(lib, spec: dict) -> dict:
    """One directory operation: from the folder to samples, warm."""
    root, n, shape = Path(spec["dir"]), spec["n"], SHAPES["realistic"]
    span = members.times(*members.window(n, shape))
    what, state = spec["op"].rsplit(", ", 1)
    calls = {
        "directory to a window": lambda _: lib.window(root, span),
        "directory to one array": lambda _: lib.merged(root),
    }
    forget = (lambda: lib.forget(root)) if state == "fresh" else None
    out = measure(calls[what], None, warm=True, reset=forget)
    width = 3 * shape[1] if what.endswith("window") else n * shape[1]
    return out | {"bytes": 4 * shape[0] * width, "note": lib.notes[state]}


def worker(spec: dict) -> dict:
    """Run one worker's job, in this subprocess."""
    if spec["job"] == "versions":
        return _versions(spec["who"])
    if spec["job"] == "check":
        return _check(spec)
    lib = contender(spec["who"], spec["group"])
    shape, base_rss = SHAPES[spec["shape"]], _settled_rss()
    if why := getattr(lib, "refuses", {}).get(spec["op"]):
        return {"unsupported": why}
    try:
        if spec["group"] == "meta":
            out = _meta(lib, spec["op"], spec["n"], shape)
        elif spec["group"] == "directory":
            out = _directory(lib, spec)
        else:
            out = _loading(lib, spec, spec["n"], shape)
    except UnsupportedError as exc:
        out = {"unsupported": str(exc)}
    if note := lib.notes.get(spec["op"]):
        out["note"] = note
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


def _check_directory(spec: dict) -> dict:
    """Whether a directory's window and array hold the files' samples."""
    lib = contender(spec["who"], "directory")
    root, n, shape = Path(spec["dir"]), spec["n"], SHAPES["realistic"]
    truth = np.concatenate([member(i, shape) for i in range(n)], axis=1)
    start, stop = members.window(n, shape)
    lib.forget(root)
    window = lib.window(root, members.times(start, stop))
    lib.forget(root)
    return {
        "directory to a window": bool(np.array_equal(window, truth[:, start:stop])),
        "directory to one array": bool(np.array_equal(lib.merged(root), truth)),
    }


def _check(spec: dict) -> dict:
    """Whether each load and compute gives the samples the files hold."""
    if spec.get("group") == "directory":
        return _check_directory(spec)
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
    if isinstance(lib, Dasrust):
        import dasrust  # noqa: PLC0415

        out["native window reads"] = dasrust._engine.native_counts()[1]
    if isinstance(lib, Tiles | Vds):
        out |= _xdas_scan(spec, x, "tiles" if isinstance(lib, Tiles) else "hdf5")
    return out


def _xdas_scan(spec: dict, built, vtype: str) -> dict:
    """Whether xdas's own scan of the files gives the array built here."""
    import xdas  # noqa: PLC0415

    data = Path(spec["data"])
    paths = [str(members.path(data, spec["shape"], i)) for i in range(spec["n"])]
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


def make(data: Path, largest: int | None = None) -> None:
    """
    Write each set's PRODML files through `members`, as many as FILES says
    or largest, and their sources.
    """
    import dascore  # noqa: PLC0415 (the driver imports dascore only to make)

    for name, count in FILES.items():
        paths = members.write(data, name, largest or count)
        sources = []
        for path in paths:
            (meta,) = dascore.scan_payloads(path, progress=None)
            sources.append(meta._source)
        with open(data / name / "sources.pkl", "wb") as fi:
            pickle.dump(sources, fi)
        print(f"{name}: {len(paths)} files", flush=True)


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

    def __init__(self, work: Path, results: Path, rounds: int = 2):
        self.work, self.results, self.rounds = work, results, rounds
        self.data = json.loads(results.read_text()) if results.exists() else {}
        self.data.setdefault("rows", [])
        # every row records this run, so the report pairs only rows run together
        self.run_id = datetime.now(UTC).isoformat(timespec="seconds")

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
        self.results.parent.mkdir(parents=True, exist_ok=True)
        self.results.write_text(json.dumps(self.data, indent=2, default=str) + "\n")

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
        env = dict(os.environ, OMP_NUM_THREADS="1", DASRUST_BENCH_XDAS=str(XDAS_HOME))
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
        for who in ("dasrust", "xdas tiles"):
            found[python_of(who)] = self.run(
                {"job": "versions", "who": who}, timed=False
            )
        self.data["versions"] = found
        self.save()

    def check(self, realistic: int = 10, tiny: int = 100) -> None:
        """Every contender's samples against the files', before any timing."""
        cases = [("realistic", realistic, w, "") for w in WHO]
        cases += [("tiny", tiny, w, "") for w in WHO]
        cases += [("realistic", realistic, w, "directory") for w in DIRECTORY_WHO]
        self.directories([realistic])
        found = {}
        for name, n, who, group in cases:
            spec = {"job": "check", "who": who, "shape": name, "n": n}
            spec |= {"group": group, "dir": str(self.folder(n, who))}
            label = f"{name} {n} files{', ' + group if group else ''} | {who}"
            found[label] = self.run(spec, timed=False)
            print(json.dumps({label: found[label]}), flush=True)
        self.data["check"] = found
        self.save()
        self.directories([realistic], remove=True)

    def folder(self, n: int, who: str) -> Path:
        """The directory of n realistic files a contender's family reads."""
        family = "xdas" if who.startswith("xdas") else who.split()[0]
        return self.work / "dirs" / f"{n}-{family}"

    def directories(self, sizes, remove: bool = False) -> None:
        """Each family's directory of links to the first n realistic files."""
        source = self.work / "data" / "realistic"
        for n, who in itertools.product(sizes, ("dasrust", "dascore", "xdas")):
            folder = self.folder(n, who)
            shutil.rmtree(folder, ignore_errors=True)
            if remove:
                continue
            folder.mkdir(parents=True)
            for i in range(n):
                name = members.path(source.parent, source.name, i).name
                os.link(source / name, folder / name)

    def done(self, key: tuple) -> bool:
        """Whether this measurement is recorded with a time, or as unsupported."""
        return any(
            _key(row) == key
            and ("first_s" in row or "unsupported" in row)
            and "error" not in row
            for row in self.data["rows"]
        )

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

    def measured(self, key: tuple, who: list[str], strict: bool) -> None:
        """
        Measure one operation at one size on each contender not yet recorded,
        unless stopped, in interleaved rounds, and record a row for each.
        """
        group, op, shape, n = key
        rows, specs = {}, {}
        for each in who:
            if self.done((*key, each)):
                continue
            rows[each] = {"group": group, "op": op, "shape": shape, "n": n}
            rows[each]["who"] = each
            if why := self.skipped((*key, each)):
                rows[each]["skipped"] = why
                continue
            specs[each] = {"job": "measure", "group": group, "op": op}
            specs[each] |= {"shape": shape, "n": n, "who": each}
            specs[each]["dir"] = str(self.folder(n, each))
        nbytes = 4 * n * math.prod(SHAPES[shape]) if op in WHOLE else 0
        strict = strict or nbytes > fair.LARGE_BYTES
        rounds: dict[str, list] = {each: [] for each in specs}
        for round_ in range(fair.rounds_for(nbytes, self.rounds)):
            # what a contender cannot express is asked once
            due = [w for w in specs if not any("unsupported" in x for x in rounds[w])]
            for each in fair.order(due, round_):
                rounds[each].append(self.run(specs[each], strict=strict))
        for each in specs:
            row = rows[each] = rows[each] | fair.combined(rounds[each], ("first_s",))
            if "bytes" in row and "first_s" in row:
                row["mb_per_s"] = row["bytes"] / row["first_s"] / 1e6
        shown = ("op", "shape", "n", "who", "first_s", "peak_rss", "unsupported")
        shown += ("skipped", "error")
        mine = {_key(row) for row in rows.values()}
        self.data["rows"] = [r for r in self.data["rows"] if _key(r) not in mine]
        for row in rows.values():
            row |= {"run": self.run_id, "read_bytes": nbytes}
            self.data["rows"].append(row)
            print(json.dumps({k: row[k] for k in shown if k in row}), flush=True)
        self.save()

    def group(self, name: str, sizes: list[int], who: list[str], ops=(), shapes=()):
        """A group's operations, size by size, each contender beside dasrust."""
        spec = GROUPS[name]
        chosen_ops = [op for op in spec["ops"] if not ops or op in ops]
        for shape in [s for s in spec["shapes"] if not shapes or s in shapes]:
            chosen = sizes or spec["sizes"][shape]
            if name == "directory":
                self.directories(chosen)
            for op, n in itertools.product(chosen_ops, chosen):
                contenders = [w for w in spec["who"] if not who or w in who]
                self.measured((name, op, shape, n), contenders, n == max(chosen))
            if name == "directory":
                self.directories(chosen, remove=True)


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
    """A table cell: the time, and its ratio to dasrust's."""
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
    """Print each group's table, with ratios to dasrust and slopes."""
    rows = {_key(r): r for r in data["rows"]}
    slopes = data.get("fits", {})
    for name, spec in GROUPS.items():
        for shape in spec["shapes"]:
            who = spec["who"]
            print(f"\n### {name}, {shape} {SHAPES[shape]}\n")
            print("| op | n | " + " | ".join(who) + " |")
            print("|---|---|" + "---|" * len(who))
            for op, n in itertools.product(spec["ops"], spec["sizes"][shape]):
                base = rows.get((name, op, shape, n, "dasrust"))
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
    parser.add_argument("--groups", default="load,compute,meta,directory")
    parser.add_argument("--sizes", default="", help="comma separated, to override")
    parser.add_argument("--who", default="", help="comma separated contenders")
    parser.add_argument("--op", action="append", default=[], help="an op to run")
    parser.add_argument("--shapes", default="", help="comma separated, to run")
    parser.add_argument("--rounds", type=int, default=2, help="interleaved rounds")
    parser.add_argument("--results", default="lazy-compare", help="results name")
    args = parser.parse_args()
    results = RESULTS / f"{args.results}.json"
    if unknown := set(args.op) - {op for g in GROUPS.values() for op in g["ops"]}:
        parser.error(f"no such op: {sorted(unknown)}")
    if args.command == "worker":
        spec = json.loads(Path(args.target).read_text())
        Path(spec["out"]).write_text(json.dumps(worker(spec), default=str))
        return
    if args.command == "fit":
        if not results.exists():
            raise SystemExit(f"No {results}, which stays out of git: run it first.")
        data = json.loads(results.read_text())
        data["fits"] = fits(data["rows"])
        results.write_text(json.dumps(data, indent=2, default=str) + "\n")
        tables(data)
        return
    work = Path(args.target).resolve()
    work.mkdir(parents=True, exist_ok=True)
    sizes = [int(float(x)) for x in args.sizes.split(",") if x]
    if args.command == "make":
        make(work / "data", max(sizes, default=None))
        return
    driver = Driver(work, results, args.rounds)
    if args.command == "check":
        driver.versions()
        driver.check(*(sizes[:1] * 2))
        return
    who = [x for x in args.who.split(",") if x]
    shapes = [x for x in args.shapes.split(",") if x]
    for name in args.groups.split(","):
        driver.group(name, sizes, who, args.op, shapes)


if __name__ == "__main__":
    main()
