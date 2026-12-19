"""Regenerate the small miniSEED file the Rust API's tests read."""

from pathlib import Path

import numpy as np
import pymseed

# 2024-01-02T03:04:05.5, in nanoseconds.
START = 1_704_164_645_500_000_000


def records(station, samples):
    """Version 2 records of one station's 100 Hz samples, Steim-2 packed."""
    record = pymseed.MS3Record()
    record.sourceid = f"FDSN:XX_{station}_00_H_H_Z"
    record.starttime = START
    record.samprate = 100.0
    record.encoding = pymseed.DataEncoding.STEIM2
    record.reclen = 512
    record.formatversion = 2
    return b"".join(record.generate(samples, "i"))


def main():
    """Two stations of 300 samples each: one (channel, time) patch."""
    ramp = np.arange(300, dtype="int32")
    raw = records("STA1", ramp * 3 - 400) + records("STA2", 1000 - ramp * 7)
    Path(__file__).with_suffix(".mseed").write_bytes(raw)


if __name__ == "__main__":
    main()
