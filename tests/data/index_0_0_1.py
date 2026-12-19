"""Regenerate the directory dasrust 0.0.1 indexed, its index of version 3
as that release writes it, which the tests of a version 3 index read. Run
it with dasrust 0.0.1 installed, and pymseed.
"""

import shutil
from pathlib import Path

import numpy as np
import pymseed

import dasrust

# 2024-01-02T03:04:05.5, in nanoseconds.
START = 1_704_164_645_500_000_000


def records(station, samples, encoding=pymseed.DataEncoding.STEIM2):
    """Version 2 records of one station's 100 Hz samples."""
    record = pymseed.MS3Record()
    record.sourceid = f"FDSN:XX_{station}_00_H_H_Z"
    record.starttime = START
    record.samprate = 100.0
    record.encoding = encoding
    record.reclen = 512
    record.formatversion = 2
    kind = "t" if encoding == pymseed.DataEncoding.TEXT else "i"
    return b"".join(record.generate(samples, kind))


def main():
    """A file a native kernel reads, one under a hive folder, and one the
    kernel declines (text samples among numbers), which dascore's reader
    reads.
    """
    assert dasrust.__version__ == "0.0.1", dasrust.__version__
    root = Path(__file__).with_suffix("")
    shutil.rmtree(root, ignore_errors=True)
    (root / "station=ANMO").mkdir(parents=True)
    ramp = np.arange(300, dtype="int32")
    (root / "ok.mseed").write_bytes(records("STA1", ramp * 3 - 400))
    (root / "station=ANMO" / "hive.mseed").write_bytes(records("ANMO", 1000 - ramp))
    text = np.frombuffer(b"0123456789" * 30, "S1")
    declined = records("STA2", ramp) + records("STA3", text, pymseed.DataEncoding.TEXT)
    (root / "text_with_numbers.mseed").write_bytes(declined)
    spool = dasrust.spool(root).update(progress=None)
    assert len(spool) == 3, len(spool)


if __name__ == "__main__":
    main()
