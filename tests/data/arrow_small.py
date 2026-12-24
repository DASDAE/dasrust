"""Regenerate the small Arrow patch the Rust API's tests read."""

from pathlib import Path

import dascore as dc
import numpy as np
from dascore.core.coords import get_coord


def main():
    """Four times 1/1024 s apart by three distances, a message of a stream."""
    patch = dc.Patch(
        data=np.arange(12, dtype="float32").reshape(4, 3) / 2,
        coords={
            "time": get_coord(
                start=np.datetime64("2024-01-02T03:04:05.5", "ns"),
                step=(1, 1024),
                shape=4,
            ),
            "distance": get_coord(start=10.0, step=2.5, shape=3, units="m"),
        },
        dims=("time", "distance"),
        attrs={"tag": "raw", "station": "STA1"},
    )
    path = Path(__file__).with_suffix(".arrows")
    dc.write(patch, path, "DASARROW", stream=True)


if __name__ == "__main__":
    main()
