"""Check an installed dasrust: its version, a native read and a selection.

Run python scripts/smoke.py VERSION with the dasrust under test installed;
the release workflow runs it on each wheel. It reads the test data's
mseed_small.mseed, two stations of 300 samples at 100 Hz.
"""

import sys
from pathlib import Path

import numpy as np

import dasrust as dc
from dasrust import _engine

PATH = Path(__file__).parents[1] / "tests" / "data" / "mseed_small.mseed"


def main(version):
    """Fail on any difference from what the file and the version state."""
    assert dc.__version__ == version, (dc.__version__, version)
    reads = _engine.native_counts()[1]
    patch = dc.spool(PATH)[0]
    assert type(patch).__module__.startswith("dasrust."), type(patch)
    assert patch.dims == ("seed_id", "time"), patch.dims
    assert patch.shape == (2, 300), patch.shape
    start = patch.get_coord("time").min()
    second = np.timedelta64(1, "s")
    picked = patch.select(time=(start + second, start + 2 * second))
    assert picked.shape == (2, 101), picked.shape
    assert np.asarray(picked.data)[:, 0].tolist() == [-100, 300]
    assert _engine.native_counts()[1] > reads, "the engine read nothing"
    sys.stdout.write(f"dasrust {version}: read and selected {PATH.name} natively\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
