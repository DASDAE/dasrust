"""
The member files the scaling run and the lazy-array comparison share:
(distance, time) float32 members laid end to end along time at 1 ms, each
in its own PRODML 2.1 file written by dascore, which every contender reads
natively. A set is a folder of a work's data folder:
- realistic: 100 by 10,000 (4 MB) members, stored contiguous;
- realistic-gzip: the same samples, stored in (50, 2,000) chunks deflated
  at level 4;
- tiny: 10 by 100 members, stored contiguous.

Every member states one acquisition, so a spool merges them.
"""

from pathlib import Path

import numpy as np

START = np.datetime64("2024-01-01T00:00:00", "ns")
STEP = np.timedelta64(1, "ms")
SHAPES = {"realistic": (100, 10_000), "realistic-gzip": (100, 10_000)}
SHAPES["tiny"] = (10, 100)
ACQUISITION = "bench-members"
ENCODING = {
    "realistic-gzip": {
        "data": {"zlib": True, "complevel": 4, "chunksizes": (50, 2_000)}
    }
}


def member(i: int, shape: tuple[int, int]) -> np.ndarray:
    """The samples of the i-th member."""
    return np.random.default_rng(i).random(shape, np.float32)


def path(data: Path, name: str, i: int) -> Path:
    """The i-th file of a set."""
    return data / name / f"f_{i:05d}.h5"


def write(data: Path, name: str, count: int) -> list[Path]:
    """The set's first count files, those missing written through dascore."""
    import dascore  # noqa: PLC0415 (only the maker imports dascore)

    channels, width = SHAPES[name]
    (data / name).mkdir(parents=True, exist_ok=True)
    distance = dascore.get_coord(start=0.0, step=1.0, shape=(channels,), units="m")
    paths = [path(data, name, i) for i in range(count)]
    for i, file in enumerate(paths):
        if file.exists():
            continue
        time = dascore.get_coord(
            start=START + i * width * STEP, step=STEP, shape=(width,), units="s"
        )
        patch = dascore.Patch(
            data=member(i, (channels, width)),
            coords={"distance": distance, "time": time},
            dims=("distance", "time"),
            attrs={"acquisition_id": ACQUISITION},
        )
        staged = file.with_suffix(".tmp")
        dascore.write(patch, staged, "PRODML", encoding=ENCODING.get(name))
        staged.replace(file)
    return paths


def window(n: int, shape: tuple[int, int]) -> tuple[int, int]:
    """The samples [start, stop) of a window across four of n members."""
    width = shape[1]
    start = (n // 2 - 2) * width + width // 2
    return start, start + 3 * width


def times(start: int, stop: int) -> tuple[np.datetime64, np.datetime64]:
    """The first and last sample times of samples [start, stop)."""
    return START + start * STEP, START + (stop - 1) * STEP
