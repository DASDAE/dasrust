"""
The spool ledger's data, made once under DASO3_BENCH_DATA (default
`.scratch/tmp-b`): directories of DASDAE files indexed by dascore, indexes
of synthetic sources, trees of empty files, and patches in memory.

Each library reads its own copy of an index, the data files shared by hard
links where nothing writes them, since one process never opens one index
through both.
"""

import os
import shutil
from pathlib import Path

import numpy as np

DATA = Path(
    os.environ.get("DASO3_BENCH_DATA", Path(__file__).parents[1] / ".scratch" / "tmp-b")
)
INDEX = ".dascore_index.sqlite3"
STATIONS, MINUTES = 100, 200
START = np.datetime64("2024-01-01T00:00:00", "ns")
LIBRARIES = ("dascore", "daso3")


def _patch(dascore, station: int, minute: int):
    """One station's minute: 4 channels at 1 Hz."""
    start = START + np.timedelta64(minute * 60, "s")
    time = start + np.arange(60) * np.timedelta64(1, "s")
    coords = {"distance": np.arange(4.0), "time": time}
    data = np.full((4, 60), float(station), dtype=np.float32)
    patch = dascore.Patch(data=data, coords=coords, dims=("distance", "time"))
    return patch.update_attrs(station=f"S{station:03d}", tag="q20k")


def _index_files(_, names):
    return [x for x in names if x.startswith(".dascore_index")]


def made(name: str) -> Path:
    """The marker of a finished data set, kept beside it."""
    return DATA / f".{name}.made"


def linked(root: Path, name: str) -> Path:
    """A copy of root for daso3: its files hard links, its index copied."""
    copy = root.parent / name
    if not made(name).exists():
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(root, copy, copy_function=os.link, ignore=_index_files)
        if (root / INDEX).exists():
            shutil.copy2(root / INDEX, copy / INDEX)
        made(name).touch()
    return copy


def q20k() -> dict[str, Path]:
    """The directory of 20,000 files and its dascore index, per library."""
    import dascore  # noqa: PLC0415 (made only when a row asks)

    root = DATA / "q20k"
    if not made("q20k").exists():
        root.mkdir(parents=True, exist_ok=True)
        for station in range(STATIONS):
            for minute in range(MINUTES):
                path = root / f"S{station:03d}_{minute:03d}.h5"
                if not path.exists():
                    dascore.write(_patch(dascore, station, minute), path, "DASDAE")
        dascore.spool(root).update(progress=None)
        made("q20k").touch()
    return {"dascore": root, "daso3": linked(root, "q20k-daso3")}


def memory_patches(dc, count: int = 5000) -> list:
    """`count` small patches, 50 stations of one-minute patches, in memory."""
    return [
        dc.Patch(
            data=np.zeros((4, 60), np.float32),
            coords={
                "distance": np.arange(4.0),
                "time": START
                + np.timedelta64(60 * (i // 50), "s")
                + np.arange(60) * np.timedelta64(1, "s"),
            },
            dims=("distance", "time"),
        ).update_attrs(station=f"S{i % 50:03d}", tag="m5k")
        for i in range(count)
    ]


def _write_index(root: Path, summaries, stats: bool = True) -> None:
    """A dascore index of the summaries at root, written as an update leaves it."""
    from dascore.config import get_config  # noqa: PLC0415
    from dascore.io.index.backend import get_backend  # noqa: PLC0415
    from dascore.io.index.indexer import snap_text  # noqa: PLC0415
    from dascore.io.index.ingest import summaries_to_records  # noqa: PLC0415

    paths = [str(x.source_path) for x in summaries]
    stated = {p: os.stat(p) for p in paths} if stats else {}
    records = summaries_to_records(
        summaries,
        relative_to=str(root) if stats else None,
        mtimes_ns={p: s.st_mtime_ns for p, s in stated.items()},
        sizes_bytes={p: s.st_size for p, s in stated.items()},
    )
    for path in root.glob(".dascore_index*"):
        path.unlink()
    backend = get_backend(root / INDEX)
    backend.set_decode(snap_text(None), get_config().max_shift)
    backend.write_sources(records)
    backend.renumber_ordinals_by_time()
    backend.mark_initial_update_done()
    backend.close()


def _synthetic(i: int):
    """The i-th of ten stations' one-minute sources at 250 Hz on 1000 channels."""
    from dascore.core.summary import PatchSummary  # noqa: PLC0415

    station, k = i % 10, i // 10
    start = START + np.timedelta64(k * 60, "s")
    step = np.timedelta64(4_000_000, "ns")
    length = 60 * 250
    time = {
        "dtype": "datetime64[ns]",
        "min": start,
        "max": start + (length - 1) * step,
        "step": step,
        "units": "s",
        "dims": ("time",),
        "len": length,
    }
    distance = {
        "dtype": "float64",
        "min": 0.0,
        "max": 999.0,
        "step": 1.0,
        "units": "m",
        "dims": ("distance",),
        "len": 1000,
    }
    return PatchSummary(
        attrs={"station": f"STA{station:02d}", "network": "NW", "tag": "raw"},
        coords={"time": time, "distance": distance},
        dims=("time", "distance"),
        shape=(length, 1000),
        dtype="float32",
        source_path=f"STA{station:02d}/file_{k:07d}.h5",
        source_format="DASDAE",
        source_version="2",
    )


def chunk50k() -> dict[str, Path]:
    """An index of 50,000 synthetic sources, no files behind it, per library."""
    root = DATA / "chunk50k"
    if not made("chunk50k").exists():
        root.mkdir(parents=True, exist_ok=True)
        _write_index(root, [_synthetic(i) for i in range(50_000)], stats=False)
        made("chunk50k").touch()
    return {"dascore": root, "daso3": linked(root, "chunk50k-daso3")}


def template() -> Path:
    """A small DASDAE file whose scan stands in for every empty file."""
    import dascore  # noqa: PLC0415

    path = DATA / "template.h5"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        patch = dascore.get_example_patch("random_das", shape=(20, 50))
        dascore.write(patch.update_attrs(history=[]), path, "DASDAE")
    return path


def _stand_ins(root: Path, names: list[str]) -> None:
    """An index of root's empty files, each standing for the template."""
    import dascore  # noqa: PLC0415

    (summary,) = dascore.scan(template(), progress=None)
    summaries = [summary.model_copy(update={"source_path": root / x}) for x in names]
    _write_index(root, summaries)


BASE_NS = 1_700_000_000_000_000_000


def _stamp(path: Path, i: int) -> None:
    """Give the i-th file its own mtime."""
    ns = BASE_NS + i * 1_000_000
    os.utime(path, ns=(ns, ns))


def _hive(i: int) -> str:
    return f"sta={i % 10:02d}/f_{i:06d}.h5"


class Archive:
    """
    30,000 empty files in ten hive folders and their saved index;
    `change` puts the files and index back, then makes one change.
    """

    COUNT = 30_000
    REWRITTEN, REMOVED = (5, COUNT // 2, COUNT - 7), (11, COUNT // 3, COUNT - 3)

    def __init__(self, root: Path):
        self.root, self.saved = root, root.with_suffix(".index")
        if made(root.name).exists():
            return
        shutil.rmtree(root, ignore_errors=True)
        names = [_hive(i) for i in range(self.COUNT)]
        for i, name in enumerate(names):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            _stamp(path, i)
        _stand_ins(root, names)
        shutil.copyfile(root / INDEX, self.saved)
        made(root.name).touch()

    def change(self, kind: str) -> None:
        """Put back the files and the saved index, then make `kind`."""
        root = self.root
        if (root / "sta=19").exists():
            (root / "sta=19").rename(root / "sta=09")
        for path in root.glob("sta=*/new_*.h5"):
            path.unlink()
        for i in self.REWRITTEN + self.REMOVED:
            (root / _hive(i)).write_bytes(b"")
            _stamp(root / _hive(i), i)
        for path in root.glob(".dascore_index*"):
            path.unlink()
        shutil.copyfile(self.saved, root / INDEX)
        getattr(self, f"_{kind}")()

    def _noop(self):
        pass

    def _small(self):
        """Rewrite three files, add three, remove three."""
        for i in self.REWRITTEN:
            shutil.copyfile(template(), self.root / _hive(i))
        for k in range(3):
            path = self.root / f"sta=0{k}/new_{k}.h5"
            shutil.copyfile(template(), path)
            _stamp(path, self.COUNT + 10 + k)
        for i in self.REMOVED:
            (self.root / _hive(i)).unlink()

    def _rename(self):
        """Rename one hive folder: a tenth of the archive moves."""
        (self.root / "sta=09").rename(self.root / "sta=19")


def upd30k() -> dict[str, Archive]:
    """An archive per library, each its own files, since changes write them."""
    return {lib: Archive(DATA / f"upd30k-{lib}") for lib in LIBRARIES}


def walk200k() -> dict[str, Path]:
    """
    200,000 empty files, a thousand per folder, ten folders under each of
    twenty, and their index, per library.
    """
    root = DATA / "walk200k"
    if not made("walk200k").exists():
        shutil.rmtree(root, ignore_errors=True)
        names = [
            f"top{i // 10_000:03d}/sub{i // 1000 % 10}/f_{i:07d}.h5"
            for i in range(200_000)
        ]
        for i, name in enumerate(names):
            path = root / name
            if i % 1000 == 0:
                path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        _stand_ins(root, names)
        made("walk200k").touch()
    return {"dascore": root, "daso3": linked(root, "walk200k-daso3")}


def dir3k() -> dict[str, Path]:
    """3,000 small DASDAE files in ten hive folders, unindexed, per library."""
    import dascore  # noqa: PLC0415

    root = DATA / "dir3k"
    if not made("dir3k").exists():
        shutil.rmtree(root, ignore_errors=True)
        base = dascore.get_example_patch("random_das", shape=(20, 50))
        base = base.update_attrs(history=[])
        for i in range(3000):
            start = START + np.timedelta64(i // 10 * 60, "s")
            patch = base.update_coords(time_min=start)
            patch = patch.update_attrs(station=f"STA{i % 10:02d}")
            folder = root / f"sta={i % 10:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            dascore.write(patch, folder / f"f_{i:06d}.h5", "DASDAE")
        made("dir3k").touch()
    return {"dascore": root, "daso3": linked(root, "dir3k-daso3")}


def unindexed(root: Path) -> None:
    """Remove root's index, for a fresh scan."""
    for path in root.glob(".dascore_index*"):
        path.unlink()
