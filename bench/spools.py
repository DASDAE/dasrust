"""
The spool ledger's data, made once under DASRUST_BENCH_DATA (default
`.scratch/tmp-b`): directories of DASDAE files and patches in memory.

Each library builds its own index, with data files shared by hard links.
Synthetic and empty-file fixtures await the separate-index scale pass.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

DATA = Path(
    os.environ.get(
        "DASRUST_BENCH_DATA", Path(__file__).parents[1] / ".scratch" / "tmp-b"
    )
)
INDEX = ".dascore_index.sqlite3"
STATIONS, MINUTES = 100, 200
START = np.datetime64("2024-01-01T00:00:00", "ns")
LIBRARIES = ("dascore", "dasrust")
UNAVAILABLE = (
    "Separate-index synthetic fixtures are needed; deferred to the scale pass."
)


def _patch(dascore, station: int, minute: int):
    """One station's minute: 4 channels at 1 Hz."""
    start = START + np.timedelta64(minute * 60, "s")
    time = start + np.arange(60) * np.timedelta64(1, "s")
    coords = {"distance": np.arange(4.0), "time": time}
    data = np.full((4, 60), float(station), dtype=np.float32)
    patch = dascore.Patch(data=data, coords=coords, dims=("distance", "time"))
    return patch.update_attrs(station=f"S{station:03d}", tag="q20k")


def _index_files(_, names):
    return [x for x in names if x.startswith((".dascore_index", ".dasrust_index"))]


def made(name: str) -> Path:
    """The marker of a finished data set, kept beside it."""
    return DATA / f".{name}.made"


def linked(root: Path, name: str) -> Path:
    """Hard-linked data with an independently built index, before timing."""
    copy = root.parent / name
    if not (made(name).exists() and copy.is_dir()):
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(root, copy, copy_function=os.link, ignore=_index_files)
        made(name).touch()
    if not (copy / ".dasrust_index.sqlite3").exists():
        code = "import sys, dasrust; dasrust.spool(sys.argv[1]).update(progress=None)"
        subprocess.run([sys.executable, "-c", code, str(copy)], check=True)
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
        made("q20k").touch()
    if not (root / INDEX).exists():
        dascore.spool(root).update(progress=None)
    return {"dascore": root, "dasrust": linked(root, "q20k-dasrust")}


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


def chunk50k() -> dict[str, Path]:
    """An index of 50,000 synthetic sources, no files behind it, per library."""
    raise NotImplementedError(UNAVAILABLE)


def upd30k():
    """An archive per library, each its own files, since changes write them."""
    raise NotImplementedError(UNAVAILABLE)


def walk200k() -> dict[str, Path]:
    """
    200,000 empty files, a thousand per folder, ten folders under each of
    twenty, and their index, per library.
    """
    raise NotImplementedError(UNAVAILABLE)


def dir3k() -> dict[str, Path]:
    """3,000 small DASDAE files with an index per library before timing."""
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
    if not (root / INDEX).exists():
        dascore.spool(root).update(progress=None)
    return {"dascore": root, "dasrust": linked(root, "dir3k-dasrust")}


def unindexed(root: Path) -> None:
    """Remove root's index, for a fresh scan."""
    for name in _index_files(root, [p.name for p in root.iterdir()]):
        (root / name).unlink()
