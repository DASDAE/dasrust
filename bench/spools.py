"""
The spool ledger's data: a directory of 20,000 one-patch DASDAE files
indexed by dascore, and 5,000 patches in memory, made once under
DASO3_BENCH_DATA (default `.scratch/tmp-d3a`).

Each library reads its own copy of the index, the data files shared by
hard links, since one process never opens one index through both.
"""

import os
import shutil
from pathlib import Path

import numpy as np

DATA = Path(
    os.environ.get(
        "DASO3_BENCH_DATA", Path(__file__).parents[1] / ".scratch" / "tmp-d3a"
    )
)
STATIONS, MINUTES = 100, 200
START = np.datetime64("2024-01-01T00:00:00", "ns")


def _patch(dascore, station: int, minute: int):
    """One station's minute: 4 channels at 1 Hz."""
    start = START + np.timedelta64(minute * 60, "s")
    time = start + np.arange(60) * np.timedelta64(1, "s")
    coords = {"distance": np.arange(4.0), "time": time}
    data = np.full((4, 60), float(station), dtype=np.float32)
    patch = dascore.Patch(data=data, coords=coords, dims=("distance", "time"))
    return patch.update_attrs(station=f"S{station:03d}", tag="q20k")


def q20k() -> dict[str, Path]:
    """The directory of 20,000 files and its dascore index, per library."""
    import dascore  # noqa: PLC0415 (made only when a row asks)

    root = DATA / "q20k"
    done = root / ".dascore_index.sqlite3"
    if not done.exists():
        root.mkdir(parents=True, exist_ok=True)
        for station in range(STATIONS):
            for minute in range(MINUTES):
                path = root / f"S{station:03d}_{minute:03d}.h5"
                if not path.exists():
                    dascore.write(_patch(dascore, station, minute), path, "DASDAE")
        dascore.spool(root).update(progress=None)
    copy = DATA / "q20k-daso3"
    if not (copy / ".dascore_index.sqlite3").exists():
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(root, copy, copy_function=os.link, ignore=_index_files)
        shutil.copy2(done, copy / ".dascore_index.sqlite3")
    return {"dascore": root, "daso3": copy}


def _index_files(_, names):
    return [x for x in names if x.startswith(".dascore_index")]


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
