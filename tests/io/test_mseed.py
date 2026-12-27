"""
The native MiniSEED kernel reads as dascore's reader does, but for the steps
of rates dascore counts by a decimal (`TestRates`).

The test data hold one MiniSEED file, so the files here are written: by
pymseed, versions 2 and 3 in every encoding dascore maps to a dtype, the
records of several sources that merge into one patch or do not; version 2
little-endian by obspy; and header bytes edited for what neither writes
(padded, blank and NUL-cut codes, time corrections, a record cut short, a
bad CRC, seeded changes to header bytes). Each goes through
`get_format`, `scan`, `scan_to_df`, `read` and spools, against dascore:
native where the kernel reads the file, dascore's results where it declines.
"""

import io
import os
import re
import shutil
import struct
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from time import sleep

import dascore
import numpy as np
import obspy
import pandas as pd
import pymseed
import pytest
from dascore.exceptions import (
    DASCoreError,
    InvalidFiberFileError,
    UnknownFiberFormatError,
)
from dascore.extensions import ArraySource, Recipe
from dascore.utils.downloader import fetch
from pymseed import DataEncoding

import dasrust
from boundary import both, run
from dasrust import _engine
from dasrust.lazy.array import LazyArray
from parity import alike, channel_reads, claimed, counted, directory

START = 1_700_000_000_123_456_000
SID = "FDSN:XX_STA_00_H_S_F"
SAMPLE_TYPES = {"int32": "i", "float32": "f", "float64": "d", "|S1": "t"}
# each encoding dascore maps to a dtype, with samples of it
ENCODINGS = {
    "steim1": DataEncoding.STEIM1,
    "steim2": DataEncoding.STEIM2,
    "int16": DataEncoding.INT16,
    "int32": DataEncoding.INT32,
    "float32": DataEncoding.FLOAT32,
    "float64": DataEncoding.FLOAT64,
    "text": DataEncoding.TEXT,
}


def samples(encoding, count, seed=0):
    """`count` samples of an encoding's type."""
    rng = np.random.default_rng(seed)
    if encoding == "text":
        return np.frombuffer(rng.integers(32, 127, count, "uint8").tobytes(), "S1")
    if encoding in ("float32", "float64"):
        return rng.normal(0, 1e3, count).astype(encoding)
    # walks small enough for int16, with jumps the Steim frames pack apart
    steps = rng.integers(-300, 300, count) * (rng.random(count) < 0.9)
    return np.cumsum(steps).clip(-30_000, 30_000).astype("int32")


def records(
    data,
    sid=SID,
    start=START,
    rate=100.0,
    encoding="steim2",
    version=2,
    reclen=512,
    pubversion=1,
):
    """The records pymseed packs of `data`."""
    record = pymseed.MS3Record()
    record.sourceid = sid
    record.starttime = start
    record.samprate = rate
    record.encoding = ENCODINGS[encoding]
    record.reclen = reclen
    record.formatversion = version
    record.pubversion = pubversion
    data = np.asarray(data)
    return b"".join(record.generate(data, SAMPLE_TYPES[str(data.dtype)]))


def trace(count=600, encoding="steim2", seed=0, **kwargs):
    """The records of `count` samples of an encoding."""
    return records(samples(encoding, count, seed), encoding=encoding, **kwargs)


def station(name, **kwargs):
    """The records of one station's source."""
    return trace(sid=f"FDSN:XX_{name}_00_H_S_F", **kwargs)


def no_samples():
    """A version 2 record of a station's that holds blockettes alone."""
    raw = bytearray(split(station("A"))[0])
    raw[30:32] = raw[44:46] = bytes(2)
    return bytes(raw)


def split(raw):
    """The records of `raw`, apart."""
    out, at = [], 0
    for record in pymseed.MS3Record.from_buffer(raw, unpack_data=False):
        out.append(raw[at : at + record.reclen])
        at += record.reclen
    return out


def encoded(raw, encoding):
    """Records with another encoding stated of their samples."""
    out = []
    for record in map(bytearray, split(raw)):
        if record[:2] == b"MS":
            record[15] = encoding
            record = resealed(record)
        else:
            (at,) = struct.unpack(">H", record[46:48])
            record[at + 4] = encoding
        out.append(bytes(record))
    return b"".join(out)


def interleaved(*traces):
    """The records of several traces, in turn."""
    parts = [split(t) for t in traces]
    out = []
    for i in range(max(len(p) for p in parts)):
        out.extend(p[i] for p in parts if i < len(p))
    return b"".join(out)


def edited_codes(raw, station=None, location=None, channel=None, network=None):
    """Version 2 records with their codes' header bytes set."""
    out = []
    for record in split(raw):
        record = bytearray(record)
        for at, value in ((8, station), (13, location), (15, channel), (18, network)):
            if value is not None:
                record[at : at + len(value)] = value
        out.append(bytes(record))
    return b"".join(out)


def later_codes(raw, **codes):
    """Version 2 records, all but the first with their codes' bytes set
    (which detection does not read).
    """
    first, *rest = split(raw)
    return first + edited_codes(b"".join(rest), **codes)


def obspy_written(encoding, count=700, reclen=512, rate=250.0):
    """Little-endian version 2 records obspy writes."""
    data = samples(encoding, count)
    stats = {
        "network": "XX",
        "station": "LIT",
        "location": "10",
        "channel": "HSF",
        "sampling_rate": float(rate),
        "starttime": obspy.UTCDateTime(2024, 2, 3, 4, 5, 6, 789000),
    }
    if encoding == "int16":
        data = data.astype("int16")
    stream = obspy.Stream([obspy.Trace(data, header=stats)])
    out = io.BytesIO()
    stream.write(
        out, format="MSEED", encoding=encoding.upper(), byteorder="<", reclen=reclen
    )
    return out.getvalue()


def ms(n):
    """Nanoseconds of `n` milliseconds."""
    return n * 1_000_000


def corrected(raw, correction, applied):
    """Version 2 records stating a time correction (in 0.1 ms), flagged as
    applied already or not.
    """
    out = []
    for record in split(raw):
        record = bytearray(record)
        record[40:44] = struct.pack(">i", correction)
        record[36] = record[36] | 0x02 if applied else record[36] & ~0x02
        out.append(bytes(record))
    return b"".join(out)


FRACTIONAL = {"rate": 1024.0, "encoding": "int32", "version": 3, "reclen": 8192}
EMPTY = records(np.array([], "int32"), encoding="int32", version=3)

# Files the kernel reads: each a way to write one.
WRITTEN = {
    **{
        f"v{version}_{encoding}": (
            lambda e=encoding, v=version: trace(encoding=e, version=v)
        )
        for version in (2, 3)
        for encoding in ENCODINGS
    },
    **{
        f"little_{encoding}": (lambda e=encoding: obspy_written(e))
        for encoding in ("steim1", "steim2", "int16", "int32", "float32", "float64")
    },
    # four stations agreeing on all but their codes: one patch
    "merged": lambda: interleaved(*(station(f"S{i}", seed=i) for i in range(4))),
    # stations apart in rate, start or count, and in location or channel
    "unmerged": lambda: interleaved(
        station("A", seed=1),
        station("B", seed=2, rate=200.0),
        station("C", seed=3, start=START + ms(10)),
        station("D", seed=4, count=650),
        station("E", seed=5),
        trace(sid="FDSN:XX_F_10_H_S_F"),
        trace(sid="FDSN:XX_G_00_H_S_Z"),
        trace(sid="FDSN:YY_H_00_H_S_F"),
    ),
    # one source running on across a change of encoding (within a dtype or
    # not), version or rate, which splits it
    **{
        f"contiguous_{name}": (
            lambda a=a, b=b: (
                station("A", count=300, **a)
                + station("A", count=300, start=START + ms(3000), **b)
            )
        )
        for name, a, b in [
            ("steim1_steim2", {"encoding": "steim1"}, {"encoding": "steim2"}),
            ("int16_int32", {"encoding": "int16"}, {"encoding": "int32"}),
            ("int_float", {"encoding": "steim2"}, {"encoding": "float32"}),
            ("v2_v3", {}, {"version": 3}),
            ("rates", {}, {"rate": 200.0}),
        ]
    },
    "contiguous": lambda: (
        station("A", count=300) + station("A", count=300, start=START + ms(3000))
    ),
    "gap": lambda: station("A") + station("A", start=START + ms(7000)),
    "gaps_apart": lambda: interleaved(
        station("A") + station("A", start=START + ms(7000)),
        station("B", count=500) + station("B", start=START + ms(9000)),
    ),
    "overlap": lambda: station("A") + station("A", start=START + ms(3000)),
    "overlap_of_records": lambda: (
        station("A", count=100) + station("A", count=100, start=START + ms(500))
    ),
    "repeated": lambda: station("A") * 2,
    "repeated_record": lambda: station("A", count=100) * 2,
    "repeated_records": lambda: b"".join(r * 2 for r in split(station("A"))),
    "lengths": lambda: b"".join(
        records(
            samples("steim1", 200, seed=i),
            start=START + ms(2000 * i),
            reclen=reclen,
            encoding="steim1",
        )
        for i, reclen in enumerate((128, 256, 512, 4096))
    ),
    "single_samples": lambda: b"".join(
        station(f"S{i}", count=1, seed=i) for i in range(3)
    ),
    "single_and_many": lambda: station("A", count=1) + station("B"),
    "kinds_promoted": lambda: (
        station("A", encoding="steim2")
        + station("B", encoding="float32")
        + station("C", encoding="float64")
    ),
    "float_and_double": lambda: (
        station("A", encoding="float32") + station("B", encoding="float64")
    ),
    # one patch of text and numbers to dascore, its dtype "S11"
    "text_with_numbers": lambda: station("A") + station("B", encoding="text"),
    # records ending at fractions of a nanosecond, each start the writer's
    # rounding, merged within a nanosecond of where the last ends; version
    # 2 starts, to the microsecond, split them all
    "fractional_rate": lambda: station(
        "A", rate=1024.0, count=3000, reclen=256, version=3
    ),
    "fractional_rate_v2": lambda: station("A", rate=1024.0, count=3000, reclen=256),
    # a record starting 1 or 2 ns off where the last ends (1009 samples at
    # 1024 Hz, 985,351,562.5 ns): merged, then split
    **{
        f"off_by_{name}": (
            lambda delta=delta: (
                records(samples("int32", 1009), **FRACTIONAL)
                + records(
                    samples("int32", 3), start=START + 985_351_562 + delta, **FRACTIONAL
                )
            )
        )
        for name, delta in [("-2ns", -2), ("-1ns", -1), ("1ns", 1), ("2ns", 2)]
    },
    "slow": lambda: station("A", rate=0.1, version=3) + station("B", rate=-10.0),
    "fast": lambda: station("A", rate=40_000.0),
    "uneven_rate": lambda: station("A", rate=33.3333, version=3),
    "tiny_rate": lambda: station("A", rate=1e-5, version=3),
    # records of no samples, which dascore drops (version 2 detection
    # refuses a first record of none)
    "only_empty": lambda: EMPTY * 3,
    "empty_between": lambda: EMPTY + station("A", version=3) + EMPTY,
    # a version 2 time correction, applied by the reader or flagged done
    "time_correction": lambda: corrected(station("A"), 12_345, applied=False),
    "time_corrected": lambda: corrected(station("A"), 12_345, applied=True),
    # starts next to those the C library refuses
    "year_1678": lambda: dated(station("A", version=3), 1678, 1),
    "after_nsterror_v2": lambda: dated(station("A"), 1902, 1, fraction=1),
    "after_nsterror_v3": lambda: dated(station("A", version=3), 1902, 1, fraction=1),
    "publications": lambda: b"".join(
        records(samples("int32", 50, seed=i), start=START + ms(500 * i), pubversion=i)
        for i in range(1, 4)
    ),
    "versions": lambda: station("A") + station("B", version=3),
    "padded_location": lambda: edited_codes(station("A"), location=b"  "),
    "padded_channel": lambda: edited_codes(station("A"), channel=b"HS "),
    "blank_channel": lambda: edited_codes(station("A"), channel=b"   "),
    "padded_station": lambda: edited_codes(station("A"), station=b"AB   "),
    "spaced_station": lambda: edited_codes(station("A"), station=b"A B  "),
    # NUL ends a code, as the C library reads one
    "nul_in_station": lambda: later_codes(station("A"), station=b"A\0B  "),
    "nul_in_channel": lambda: later_codes(station("A"), channel=b"H\0F"),
    "nul_network": lambda: later_codes(station("A"), network=b"\0X"),
    "control_in_station": lambda: later_codes(station("A"), station=b"A\x01B  "),
    "extended_ids": lambda: b"".join(
        trace(sid=sid, version=3, seed=i)
        for i, sid in enumerate(
            [
                "FDSN:XX_STA_00_HH_SS_FF",
                "XX.STA..HSF",
                "FDSN:AGENCY:XX_STA__H_S_F",
                "FDSN:XX_ABCDEFGHIJKLMNOP_00_H_S_F",
                "FDSN:XX_ABCDEFGHIJKLMNOQ_00_H_S_F",
                "FDSN:XX_STA_00_H_S",
                "FDSN:_STA___H_S_F",
            ]
        )
    ),
}


# Names a MiniSEED file may have: its own extension, another's, none and an
# archive's.
NAMES = ["x.mseed", "x.ms", "x", "XX.ST1..HHZ.2024.002", "x.sac", "x.das"]


# Those of one recording, where dascore has a patch a stretch: records off one
# grid by more than a nanosecond and less than half a sample, or of several
# encodings.
JOINED = [
    "fractional_rate_v2",
    "off_by_-2ns",
    "off_by_2ns",
    "tiny_rate",
    "contiguous_steim1_steim2",
    "contiguous_int16_int32",
]

# Those of windows of several records that overlap, of which dascore joins
# the records that follow each other in order of time alone.
OVERLAPPING = {"overlap": 2, "repeated": 2, "repeated_records": 2}

# One whose channel dascore has as two rows of one patch.
REPEATED = ["repeated_record"]

# Those of stations of several sample types, which dascore has in one patch.
TYPED = ["kinds_promoted", "float_and_double", "text_with_numbers"]

# One of several publication versions, of which dascore states the first.
CHANGING = ["publications"]

# Those read as dascore reads them.
APART = {*JOINED, *OVERLAPPING, *REPEATED, *TYPED, *CHANGING}
ALIKE = sorted(set(WRITTEN) - APART)


def _crc_table():
    """CRC-32C's table, reflected."""
    out = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0x82F63B78 if crc & 1 else crc >> 1
        out.append(crc)
    return out


CRC_TABLE = _crc_table()


def resealed(record):
    """A version 3 record with its CRC made for its bytes again."""
    record = bytearray(record)
    record[28:32] = bytes(4)
    crc = 0xFFFFFFFF
    for byte in record:
        crc = CRC_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    record[28:32] = struct.pack("<I", crc ^ 0xFFFFFFFF)
    return bytes(record)


def dated(raw, year, day, hour=0, minute=0, second=0, fraction=0):
    """Records with their start set in the fixed header: version 2's BTIME
    (`fraction` in 0.1 ms), or version 3's fields (in ns), resealed.
    """
    out = []
    for record in split(raw):
        record = bytearray(record)
        if record[:2] == b"MS":
            struct.pack_into(
                "<IHHBBB", record, 4, fraction, year, day, hour, minute, second
            )
            record = resealed(record)
        else:
            struct.pack_into(
                ">HHBBBxH", record, 20, year, day, hour, minute, second, fraction
            )
        out.append(bytes(record))
    return b"".join(out)


def unblocked(raw):
    """Version 2 records with no blockettes: no blockette 1000, so no
    encoding or length stated.
    """
    out = []
    for record in split(raw):
        record = bytearray(record)
        record[39] = 0
        record[46:48] = bytes(2)
        out.append(bytes(record))
    return b"".join(out)


def cut(raw, by):
    """Records with their last `by` bytes cut off."""
    return raw[:-by]


def flipped(raw, at):
    """Records with one byte's bits flipped."""
    raw = bytearray(raw)
    raw[at] ^= 0xFF
    return bytes(raw)


# Files dascore refuses, or reads in ways the kernel leaves to it: declined.
DECLINED = {
    # dascore's scans fail, and warn
    "cut_short": lambda: cut(split(station("A"))[0], 100),
    "bad_crc": lambda: flipped(station("A", version=3), 200),
    # nothing but records in an encoding that is not read
    "unmapped_encoding": lambda: encoded(station("A", encoding="int32"), 19),
    "no_blockette_1000": lambda: unblocked(station("A", encoding="int32")),
    # a log stating no length, which is taken to reach to the next version 2
    # record, over one of 512 bytes of version 3
    "unblocked_log": lambda: (
        unblocked(trace(100, sid="FDSN:XX_A_00_L_O_G", rate=0.0, encoding="int32"))
        + station("ABC", count=113, encoding="int32", version=3)
        + station("B")
    ),
    # starts the C library refuses (years before 1678, and its error value
    # of a time, 1902-001T00:00:00), on records of no samples too
    "year_1677_v2": lambda: (
        station("A") + dated(station("OLD"), 1677, 300, 1, 2, 3, 1234)
    ),
    "year_1677_v3": lambda: dated(station("A", version=3), 1677, 264, 0, 12, 44),
    "nsterror_v2": lambda: dated(station("A", count=100), 1902, 1),
    "nsterror_v3": lambda: dated(station("A", count=100, version=3), 1902, 1),
    "empty_of_1677": lambda: station("A", version=3) + dated(EMPTY, 1677, 300),
    # 1677's last second 60, which the port carries into 1678
    **{
        f"leap_into_1678_v{v}": (
            lambda v=v: (
                station("A", count=100, version=v)
                + dated(station("B", count=100, version=v), 1677, 365, 23, 59, 60)
            )
        )
        for v in (2, 3)
    },
    # codes past ASCII, which the reader dascore binds splits by byte
    "non_ascii_station": lambda: later_codes(station("A"), station=b"A\xc3\xa9  "),
    "non_ascii_id": lambda: (
        station("A", version=3) + trace(sid="FDSN:XX_É_00_H_S_F", version=3)
    ),
}

# Rates in Hz as files state them: those whose double no short decimal
# writes, which dascore's grids have no room for, and some they have.
THIRDS = "1/3 1/7 1/15 1/30 1/60 1/300 2/3 50/3 200/3 1000/3"
DECIMALS = "250 99.98 62.5 33.3 30 18.2 0.1 0.01 6.666666 33.3333"
THIRDS, DECIMALS = ([Fraction(x) for x in y.split()] for y in (THIRDS, DECIMALS))
# what their factors and multipliers make, a ratio of 16-bit integers
RATIOS = {Fraction("6.666666"): Fraction(20, 3), Fraction("33.3333"): Fraction(100, 3)}


def write(path, raw):
    """`raw` as a MiniSEED file at `path`."""
    path.write_bytes(raw)
    return path


def same(path):
    """Every form of `alike`, channel windows among the reads."""
    alike(path, more=channel_reads(path))


class TestWritten:
    """MiniSEED files read natively, as dascore's reader reads them."""

    @pytest.mark.parametrize("case", ALIKE)
    def test_parity(self, tmp_path, case):
        """Detection, scans, reads and rows equal dascore's, natively."""
        path = write(tmp_path / f"{case}.mseed", WRITTEN[case]())
        assert _engine.native_format(path) == tuple(dasrust.get_format(path))
        same(path)

    @pytest.mark.parametrize("version", [2, 3])
    @pytest.mark.parametrize("kept", [1, 60, 300])
    def test_last_record_cut_short(self, tmp_path, version, kept):
        """A file that is being written ends in a part of a record: the
        records before it are read, with a warning, and an update takes the
        rest once it is there. dascore raises on the file.
        """
        records = split(station("A", version=version))
        whole = b"".join(records[:-1])
        write(tmp_path / "whole.mseed", whole)
        (wanted,) = dasrust.read(tmp_path / "whole.mseed")
        folder = tmp_path / "folder"
        folder.mkdir()
        path = write(folder / "x.mseed", whole + records[-1][:kept])
        with pytest.warns(UserWarning, match=f"the last {kept} bytes are left out"):
            spool = dasrust.spool(folder).update()
        (patch,) = spool
        np.testing.assert_array_equal(patch.data, wanted.data)
        write(path, whole + records[-1])
        (patch,) = spool.update()
        np.testing.assert_array_equal(patch.data, [samples("steim2", 600)])
        write(path, whole + bytes(20))
        with pytest.warns(UserWarning, match="the last 20 bytes are left out"):
            (patch,) = dasrust.spool(path)
        np.testing.assert_array_equal(patch.data, wanted.data)

    @pytest.mark.parametrize("case", sorted(DECLINED))
    def test_declined(self, tmp_path, case):
        """A file dascore refuses, or reads by rules the kernel leaves to it,
        is dascore's: its errors, warnings and results, nothing decoded
        natively.
        """
        path = write(tmp_path / f"{case}.mseed", DECLINED[case]())
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert decoded == 0
        both(lambda dc: dc.read(path))

    @pytest.mark.parametrize(
        ("case", "channel"), [("padded_channel", "HS"), ("blank_channel", "")]
    )
    def test_short_channels(self, tmp_path, case, channel):
        """A channel of fewer than three characters is the code its file
        holds, in the coordinate, the label and the index.
        """
        path = write(tmp_path / "x.mseed", WRITTEN[case]() + station("B"))
        seed_id = f"XX.A.00.{channel}"
        (patch,) = [
            p for p in dasrust.read(path) if seed_id in p.get_array("seed_id").tolist()
        ]
        assert patch.get_array("channel").tolist() == [channel]
        spool = dasrust.spool(tmp_path).update()
        assert [p for p in spool if p == patch] == [patch]

    @pytest.mark.parametrize(
        "codes",
        [
            "XX_STA_00_HH_HY_ZZ",
            "XX_STA_00_H__Z",
            "XX_STA_00_H_Z_Z",
            "XX_STA_00__H_Z",
            "XX_STA_0.1_H_H_Z",
            "XX_S.A_01_H_H_Z",
            "XX_S%2EA_01_H_H_Z",
            "_____",
        ],
    )
    def test_labels(self, tmp_path, codes):
        """The label of an id, its codes joined so that no other id's are
        the same; one that is no FDSN id is its own.
        """
        for sid in (f"FDSN:{codes}", codes.replace("_", ".")):
            path = write(tmp_path / "x.mseed", trace(sid=sid, version=3))
            both(lambda dc, path=path: dc.read(path))

    @pytest.mark.parametrize(
        "channel", [(1, 3), (1, None), 1, np.array([0, 1]), ..., (None, None), "H?F"]
    )
    def test_channels_are_text(self, tmp_path, channel):
        """A number selects no channel code, and is refused."""
        path = write(tmp_path / "x.mseed", station("A") + station("B"))
        both(lambda dc: dc.read(path, channel=channel))
        both(lambda dc: list(dc.spool(path).select(channel=channel)))
        both(lambda dc: dc.read(path)[0].select(channel=channel))

    def test_files_join_by_label(self, tmp_path):
        """A merge joins the files of each trace, whether those of another
        touch them in time or overlap them.
        """
        for name in "AB":
            for k in range(2):
                raw = station(name, count=100, start=START + ms(1000 * k), seed=k)
                write(tmp_path / f"{name}{k}.mseed", raw)
        wanted = np.concatenate([samples("steim2", 100, seed=k) for k in range(2)])
        for dc in (dasrust, dascore):
            spool = dc.spool(tmp_path).update(progress=None).chunk(time=None)
            rows = {p.get_array("seed_id")[0]: p.data for p in spool}
            assert sorted(rows) == ["XX.A.00.HSF", "XX.B.00.HSF"]
            for row in rows.values():
                np.testing.assert_array_equal(row, [wanted])

    @pytest.mark.parametrize(
        "codes", ["XX__00", "_STA_00", "__", "xx_sta_a1", "X-_B-12_00"]
    )
    @pytest.mark.parametrize("name", NAMES)
    def test_codes_of_no_detector(self, tmp_path, name, codes):
        """A version 2 file of no station or network, or whose codes are in
        lower case or hold other characters, is found to be MiniSEED, whatever
        it is called, and read as dascore reads it when told so.
        """
        path = write(tmp_path / name, trace(sid=f"FDSN:{codes}_H_S_F"))
        with pytest.raises(UnknownFiberFormatError):
            dascore.get_format(path)
        assert _engine.native_format(path) == ("MSEED", "2")
        told = {"file_format": "MSEED", "file_version": "2"}
        both(lambda dc: dc.read(path, **told))
        patch = dasrust.read(path)[0]
        assert patch == dasrust.read(path, **told)[0]
        assert dasrust.get_format(path) == ("MSEED", "2")
        assert len(dasrust.scan(path)) == 1
        assert dasrust.spool(tmp_path).update()[0] == patch

    def test_first_record_without_samples(self, tmp_path):
        """A file whose first record holds blockettes alone is found, and the
        rest read as where that record is told; dascore finds it by a record
        of samples only.
        """
        path = write(tmp_path / "x", no_samples() + station("A"))
        with pytest.raises(UnknownFiberFormatError):
            dascore.get_format(path)
        assert dasrust.get_format(path) == ("MSEED", "2")
        rest = dasrust.read(write(tmp_path / "rest", station("A")))
        read = dasrust.read(path)
        assert [p.data.tolist() for p in read] == [p.data.tolist() for p in rest]
        both(lambda dc: dc.read(path, file_format="MSEED", file_version="2"))

    @pytest.mark.parametrize("name", NAMES)
    def test_no_other_reader_claims_one(self, tmp_path, name):
        """No reader of another format in dascore claims any of the files here,
        so passing over them changes no answer.
        """
        path = tmp_path / name
        others = [
            trace(sid=f"FDSN:{codes}_H_S_F")
            for codes in ("__", "xx_sta_a1", "X-_B-12_")
        ]
        others += [no_samples() + station("A")]
        for made in (*WRITTEN.values(), *(lambda raw=raw: raw for raw in others)):
            path.write_bytes(made())
            assert claimed(path, "MSEED") == []

    @pytest.mark.parametrize("version", [2, 3])
    @pytest.mark.parametrize("encoding", ["text", "int32", "float32"])
    def test_records_at_0_hz(self, tmp_path, encoding, version):
        """Samples at no rate, as a digitizer's log beside its channels, are
        left out with a warning, and the rest is read. dascore raises on the
        file, as it says where an update leaves it one of nothing else.
        """
        kwargs = {"encoding": encoding, "version": version, "count": 100}
        log = trace(sid="FDSN:XX_A_00_L_O_G", rate=0.0, **kwargs)
        waves = station("A") + station("A", start=START + ms(9000))
        rest = dasrust.read(write(tmp_path / "rest.mseed", waves))
        root = tmp_path / "day"
        root.mkdir()
        said = r"x.mseed: (ValueError: .*zero|.* 0 Hz.* left out: XX\.A\.00\.LOG$)"
        for raw, wanted in ((log + waves + log, list(rest)), (log, [])):
            path = write(root / "x.mseed", raw)
            with pytest.raises(ValueError, match="sample rate cannot be zero"):
                dascore.read(path)
            for read in (dasrust.read, lambda p: dasrust.spool(p.parent).update()):
                with pytest.warns(UserWarning, match=said):
                    found = list(read(path))
                assert [p.shape for p in found] == [p.shape for p in wanted]
                for ours, alone in zip(found, wanted, strict=True):
                    np.testing.assert_array_equal(ours.data, alone.data)
                    assert ours.get_coord("time") == alone.get_coord("time")

    @pytest.mark.parametrize("version", [2, 3])
    @pytest.mark.parametrize("encoding", [12, 13, 14, 16, 30, 32])
    def test_gain_ranged(self, tmp_path, encoding, version):
        """The encodings of old networks, which dascore reads none of, are
        read beside another channel as pymseed decodes them.
        """
        # numbers from 0 on, whose bits each of these takes, of as many bytes
        # as its samples or more
        kind = "int32" if encoding == 12 else "int16"
        data = np.abs(samples(kind, 600, seed=encoding))
        plain = records(data, encoding=kind, version=version)
        raw = encoded(plain, encoding)
        other = station("B", version=version, count=500)
        path = write(tmp_path / "x.mseed", other + raw)
        with pytest.raises(TypeError, match="data type ''"):
            dascore.read(path)
        decoded = pymseed.MS3Record.from_buffer(raw, unpack_data=True)
        wanted = [np.array(r.np_datasamples) for r in decoded]
        dtype = "float32" if encoding < 16 else "int32"
        (patch,) = (p for p in dasrust.read(path) if p.get_array("station") == ["STA"])
        assert patch.data.dtype == dtype
        np.testing.assert_array_equal(patch.data, [np.concatenate(wanted)])

    @pytest.mark.parametrize("version", [2, 3])
    def test_encodings_not_read(self, tmp_path, version):
        """A channel in an encoding nothing decodes is left out with a warning
        that names it, and the rest is read; alone, its file is dascore's to
        refuse.
        """
        waves = station("A", version=version)
        other = encoded(station("B", encoding="int16", version=version), 19)
        rest = dasrust.read(write(tmp_path / "rest.mseed", waves))
        root = tmp_path / "day"
        root.mkdir()
        path = write(root / "x.mseed", waves + other)
        said = r"x.mseed: .* not read are left out: XX\.B\.00\.HSF \(encoding 19, "
        for read in (dasrust.read, lambda p: dasrust.spool(p.parent).update()):
            with pytest.warns(UserWarning, match=said):
                (patch,) = read(path)
            np.testing.assert_array_equal(patch.data, rest[0].data)
            assert patch.coords == rest[0].coords
        write(path, other)
        both(lambda dc: dc.read(path))

    @pytest.mark.parametrize("version", [2, 3])
    @pytest.mark.parametrize("encoding", sorted(set(ENCODINGS) - {"text"}))
    def test_samples_bitwise(self, tmp_path, encoding, version):
        """Decoded samples are pymseed's bit for bit: floats' NaN payloads,
        signed zeros, infinities and subnormals among them.
        """
        data = samples(encoding, 900, seed=version)
        if data.dtype.kind == "f":
            info = np.finfo(data.dtype)
            special = [np.nan, -np.nan, np.inf, -np.inf, -0.0, info.smallest_subnormal]
            data[: len(special)] = special
            data[10:12] = [info.max, info.min]
        raw = records(data, encoding=encoding, version=version)
        path = write(tmp_path / "x.mseed", raw)
        found = []
        _, read = counted(lambda: found.append(np.asarray(dasrust.read(path)[0].data)))
        stated = np.asarray(dascore.read(path)[0].data)
        assert read
        assert found[0].dtype == stated.dtype
        assert found[0].tobytes() == stated.tobytes()

    def test_registry_file(self):
        """The registry's file, three stations of gapless records."""
        same(fetch("etna_9n_3chan_10s.mseed"))

    def test_directory(self, tmp_path):
        """A directory of them, files declined and of other formats among
        them, indexed and read by each library.
        """
        made = tmp_path / "made"
        made.mkdir()
        paths = [write(made / f"{c}.mseed", WRITTEN[c]()) for c in ALIKE]
        paths += [write(made / f"{c}.mseed", DECLINED[c]()) for c in sorted(DECLINED)]
        others = ("etna_9n_3chan_10s.mseed", "small_channel_patch.sgy")
        paths += [fetch(name) for name in (*others, "kolsass_dts_netcdf3.nc")]
        decoded, read = directory(tmp_path, paths)
        assert decoded >= len(ALIKE) + len(others) and read


def stated(raw, factor, multiplier, actual=None):
    """Version 2 records of these, and of this rate in a blockette 100 after
    their others.
    """
    out = []
    for record in split(raw):
        record = bytearray(record)
        struct.pack_into(">hh", record, 32, factor, multiplier)
        if actual is not None:
            # it takes the 64 bytes the samples began at, and they the next,
            # over a frame that holds none
            assert struct.unpack_from(">HH", record, 44) == (64, 48)
            assert struct.unpack_from(">HH", record, 56) == (1001, 0)
            assert not any(record[-64:])
            record[39] += 1
            struct.pack_into(">H", record, 44, 128)
            struct.pack_into(">H", record, 58, 64)
            blockette = struct.pack(">HHfI", 100, 0, actual, 0).ljust(64, b"\0")
            record[64:] = blockette + record[64:-64]
        out.append(bytes(record))
    return b"".join(out)


def grid(rate, count, start=START):
    """The labels of `count` samples at an exact rate."""
    num, den = (10**9 / Fraction(rate)).as_integer_ratio()
    labels = [start + k * num // den for k in range(count)]
    return np.array(labels, "datetime64[ns]")


class TestRates:
    """Steps as files state their rates, where dascore counts them by the
    decimal of the rate's double.
    """

    @pytest.mark.parametrize("version", [2, 3])
    @pytest.mark.parametrize("rate", THIRDS + DECIMALS, ids=str)
    def test_read(self, tmp_path, rate, version):
        """The step is the rate's, and every sample at its time in the one
        patch of the recording; the file is spooled.
        """
        count = 5_000
        raw = station("A", rate=float(rate), count=count, version=version)
        path = write(tmp_path / "x.mseed", raw)
        patches = []
        assert counted(lambda: patches.extend(dasrust.read(path)))[0]
        (patch,) = patches
        # a ratio near the rate drifts from it by the samples' count
        stated = RATIOS.get(rate, rate) if version == 2 else rate
        assert patch.get_coord("time").step_exact == 1 / stated
        np.testing.assert_array_equal(patch.data[0], samples("steim2", count))
        off = np.abs(patch.get_array("time") - grid(stated, count))
        assert off.max().astype("int64") <= 1
        assert len(dasrust.spool(path).get_contents()) == 1

    @pytest.mark.parametrize("rate", THIRDS, ids=str)
    def test_obspy(self, tmp_path, rate):
        """Files obspy writes are read at the times obspy reads."""
        path = write(tmp_path / "x.mseed", obspy_written("steim2", 5_000, rate=rate))
        (trace,) = obspy.read(str(path))
        (patch,) = dasrust.read(path)
        times = patch.get_coord("time")
        assert times.step_exact == 1 / rate
        np.testing.assert_array_equal(np.asarray(patch.data)[0], trace.data)
        ends = [t.ns for t in (trace.stats.starttime, trace.stats.endtime)]
        read = [t.astype("int64") for t in (times.min(), times.max())]
        assert np.abs(np.subtract(read, ends)).max() <= 1

    @pytest.mark.parametrize(
        "factor, multiplier, rate",
        [
            (100, 1, 100),
            (25, 4, 100),
            (1000, -3, Fraction(1000, 3)),
            (-3, 2, Fraction(2, 3)),
            (-60, -1, Fraction(1, 60)),
            (-600, -1000, Fraction(1, 600_000)),
            (32_767, 5, 163_835),
        ],
    )
    def test_factor_and_multiplier(self, tmp_path, factor, multiplier, rate):
        """Each sign of them, with a blockette 100 of the same rate or none."""
        one = station("A", count=100, rate=30.0)
        for actual in (None, float(rate)):
            raw = stated(one, factor, multiplier, actual)
            (patch,) = dasrust.read(write(tmp_path / "x.mseed", raw))
            assert patch.get_coord("time").step_exact == 1 / Fraction(rate)
            if actual is not None:
                assert patch.attrs["sample_rate"] == np.float32(actual)

    def test_blockette_100(self, tmp_path):
        """Another rate in a blockette 100 is the record's."""
        raw = stated(station("A", count=100, rate=30.0), 30, 1, 30.25)
        (patch,) = dasrust.read(write(tmp_path / "x.mseed", raw))
        assert patch.get_coord("time").step_exact == Fraction(4, 121)

    @pytest.mark.parametrize("version", [2, 3])
    def test_beside_others(self, tmp_path, version):
        """A channel of one sample a minute leaves a file's others read."""
        raw = station("A", count=3_000, version=version)
        raw += station("B", count=3_000, version=version, rate=-60.0)
        path = write(tmp_path / "x.mseed", raw)
        spool = dasrust.spool(path)
        steps = {p.get_coord("time").step_exact for p in spool}
        assert (len(spool), steps) == (2, {Fraction(1, 100), Fraction(60)})
        with pytest.raises(Exception, match="exceeds the datetime64"):
            dascore.read(path)

    @pytest.mark.parametrize("rate", ["99.967", "142.857", "33.333", "39.99995"])
    def test_single_precision(self, tmp_path, rate):
        """A blockette 100's rate is the decimal it was stated as."""
        raw = obspy_written("steim2", 20_000, rate=rate)
        (patch,) = dasrust.read(write(tmp_path / "x.mseed", raw))
        assert patch.get_coord("time").step_exact == 1 / Fraction(rate)
        assert patch.attrs["sample_rate"] == np.float32(rate)

    @pytest.mark.parametrize(
        "stated, period",
        [(100.003, "100.003"), (123_457, "123457"), (1 / (1 / 49), "49")],
    )
    def test_period(self, tmp_path, stated, period):
        """The period version 3 states below 1 Hz is the step, and where it
        was worked out of a simple rate, the rate's.
        """
        raw = records(samples("int32", 100), rate=-stated, version=3)
        (patch,) = dasrust.read(write(tmp_path / "x.mseed", raw))
        assert patch.get_coord("time").step_exact == Fraction(period)

    def test_days(self, tmp_path):
        """Two days of a rate in single precision are one patch, each record
        within a microsecond of where it starts.
        """
        count = 2 * 8_637_149
        raw = obspy_written("steim2", count, rate=99.967, reclen=2**15)
        path = write(tmp_path / "x.mseed", raw)
        (patch,) = dasrust.spool(path)
        time = patch.get_coord("time")
        assert (len(time), time.step_exact) == (count, Fraction(1000, 99_967))
        starts = [r.starttime for r in pymseed.MS3Record.from_file(str(path))]
        assert len(starts) > 200
        away = np.array(starts) - starts[0]
        labels = patch.get_array("time")[np.round(away * 99.967e-9).astype("int64")]
        assert np.abs(labels.astype("int64") - starts).max() <= 1_000

    def test_files_joined(self, tmp_path):
        """Files of a rate of as many digits as a double has are joined."""
        made = tmp_path / "made"
        made.mkdir()
        for k in range(3):
            start = START + k * 3_600 * 3_000
            data = samples("steim2", 3_600, seed=k)
            raw = records(data, rate=1e6 / 3, version=3, start=start)
            write(made / f"{k}.mseed", raw)
        (patch,) = dasrust.spool(made).chunk(time=None)
        time = patch.get_coord("time")
        assert (len(time), time.step_exact) == (10_800, Fraction(3, 10**6))

    def test_measured(self, tmp_path):
        """A rate of as many digits as a double has, over many samples: its
        labels are the exact grid's to a nanosecond.
        """
        rate, count = 99.99923456789012, 200_000
        data = np.zeros(count, "int32")
        raw = records(data, rate=rate, version=3, reclen=4096)
        path = write(tmp_path / "x.mseed", raw)
        (patch,) = dasrust.read(path)
        labels = patch.coords.get_array("time")
        off = np.abs((labels - grid(str(rate), count)).astype("int64"))
        assert (len(labels), off.max() <= 1) == (count, True)
        with pytest.raises(Exception, match="exceeds the datetime64"):
            dascore.read(path)
        # fewer, which dascore reads, and does not index
        raw = records(data[:500], rate=rate, version=3)
        path = write(tmp_path / "y.mseed", raw)
        assert len(dasrust.spool(path).get_contents()) == 1
        assert run(lambda: dascore.spool(path).get_contents()).error


def at(*places, sid=SID, **kwargs):
    """A record of 100 samples at 100 Hz at each of these places, counted in
    samples from the start.
    """
    return b"".join(
        trace(
            100, "int32", seed=k, sid=sid, start=START + round(place * ms(10)), **kwargs
        )
        for k, place in enumerate(places)
    )


# Files of records, and how many recordings each holds: a record goes on the
# one before it in the file that ends within half a sample of its start.
RECORDINGS = {
    "drifting": (lambda: at(*(100.4 * k for k in range(50))), 1),
    "drifting_early": (lambda: at(*(99.6 * k for k in range(50))), 1),
    "jitter": (lambda: at(0, 100.2, 199.9, 300.4, 400.1), 1),
    "gap": (lambda: at(0, 100, 250, 350), 2),
    "just_a_gap": (lambda: at(0, 100.6, 200.6), 2),
    "overlap": (lambda: at(0, 100, 150, 250), 2),
    "windows": (lambda: at(0, 100, 200, 300, 200, 300, 400), 2),
    "later_window_first": (lambda: at(200, 300, 400, 0, 100, 200, 300), 2),
    "windows_apart": (lambda: at(0, 100, 200, 100.01, 200.01, 300.01), 2),
    "windows_early": (lambda: at(0, 100, 200, 99.99, 199.99, 299.99), 2),
    "stations": (
        lambda: interleaved(
            at(0, 100.3, 200.3), at(0, 100.2, 200.1, sid="FDSN:XX_B_00_H_S_F")
        ),
        2,
    ),
    "rates": (
        lambda: at(0, 100) + trace(100, "int32", start=START + ms(2000), rate=100.1),
        2,
    ),
    "encodings": (lambda: at(0) + trace(100, start=START + ms(1000)), 1),
    "lengths": (lambda: at(0) + at(100, reclen=1024), 1),
}


# The step of each recording over that of the rate it states, where its
# records span a fifth of a sample more or less than they hold.
STEPS = {
    "drifting": [(100.4 * 49 + 100) / 5000],
    "drifting_early": [(99.6 * 49 + 100) / 5000],
    "stations": [1, 300.3 / 300],
}


def recordings(patches):
    """Of each row of patches, the station, the start, the step in seconds and
    the samples.
    """
    return [
        (
            str(station),
            int(patch.coords.min("time").astype("int64")),
            patch.coords.step("time") / np.timedelta64(1, "s"),
            row.tolist(),
        )
        for patch in patches
        for station, row in zip(patch.get_array("station"), patch.data, strict=True)
    ]


def pymseed_place(path, k):
    """The start record `k` of a file states, as messages show it, and its
    place in the file.
    """
    place = 0
    for i, record in enumerate(pymseed.MS3Record.from_file(str(path))):
        if i == k:
            return pd.Timestamp(record.starttime), place
        place += record.reclen
    raise AssertionError(k)


class TestRecordings:
    """A recording is one patch, its records joined as ObsPy joins them,
    where dascore has a patch for each stretch on one grid.
    """

    @pytest.mark.parametrize("case", sorted(RECORDINGS))
    def test_obspy(self, tmp_path, case):
        """The recordings, their starts and samples are ObsPy's, and their
        rates where the recording ends on the grid of it.
        """
        made, count = RECORDINGS[case]
        path = write(tmp_path / "x.mseed", made())
        stream = obspy.read(str(path))
        theirs = sorted(
            (t.stats.station, t.stats.starttime.ns, t.stats.delta, t.data.tolist())
            for t in stream
        )
        ours = sorted(recordings(dasrust.read(path)))
        assert [x[:2] + x[3:] for x in ours] == [x[:2] + x[3:] for x in theirs]
        fitted = STEPS.get(case, [1] * count)
        steps = [x[2] * by for x, by in zip(theirs, fitted, strict=True)]
        np.testing.assert_allclose([x[2] for x in ours], steps, rtol=0, atol=1e-9)
        assert len(ours) == count

    @pytest.mark.parametrize("case", JOINED)
    def test_dascore(self, tmp_path, case):
        """The patch is the one dascore's pieces merge into."""
        path = write(tmp_path / "x.mseed", WRITTEN[case]())
        pieces = dascore.read(path)
        assert len(pieces) > 1
        (merged,) = pieces.chunk(time=None, conflict="drop")
        (patch,) = dasrust.read(path)
        np.testing.assert_array_equal(patch.data, merged.data)
        off = patch.get_array("time") - merged.get_array("time")
        assert np.abs(off.astype("int64")).max() <= 1_000
        for name in ("source_id", "network", "station", "location", "channel"):
            assert patch.get_array(name).tolist() == merged.get_array(name).tolist()

    @pytest.mark.parametrize("case", OVERLAPPING)
    def test_overlapping(self, tmp_path, case):
        """Each window is whole, where dascore cuts them where they overlap."""
        path = write(tmp_path / "x.mseed", WRITTEN[case]())
        found = recordings(dasrust.read(path))
        whole = samples("steim2", 600).tolist()
        assert [x[3] for x in found] == [whole] * OVERLAPPING[case]
        assert len(recordings(dascore.read(path))) > len(found)

    def test_a_channel_held_twice(self, tmp_path):
        """Each patch has a channel once, so a merge joins what a file holds
        twice, where dascore's patch has the channel in two rows.
        """

        def stations(patches):
            return [p.get_array("station").tolist() for p in patches]

        one, two = (station(name, count=100, seed=k) for k, name in enumerate("AB"))
        path = write(tmp_path / "x.mseed", one + one)
        assert stations(dascore.read(path)) == [["A", "A"]]
        spool = dasrust.spool(path)
        first, second = spool
        assert stations(spool) == [["A"], ["A"]]
        np.testing.assert_array_equal(first.data, second.data)
        (merged,) = spool.chunk(time=None)
        np.testing.assert_array_equal(merged.data, first.data)

        path = write(tmp_path / "y.mseed", one + two + two + two)
        assert stations(dascore.read(path)) == [["A", "B", "B", "B"]]
        assert stations(dasrust.read(path)) == [["A", "B"], ["B"], ["B"]]
        keys = [x.source_patch_key for x in dasrust.scan(path)]
        assert len(set(keys)) == 3
        (third,) = dasrust.read(path, source_patch_key=keys[2])
        assert third.shape == (1, 100)
        assert third.get_array("seed_id").tolist() == ["XX.B.00.HSF"]

    def test_the_second_stays_the_second(self, tmp_path):
        """The recordings of a channel over one time are numbered in the order
        the file begins them, so an index updated after the file grew has each
        under the key it had, also where records added complete another.
        """
        parts = [station("A", count=100, seed=k) for k in range(3)]
        later = station("A", count=100, start=START + ms(9000))

        def held(raw):
            write(tmp_path / "x.mseed", raw)
            spool = dasrust.spool(tmp_path).update(progress=None)
            keys = spool.get_contents()["source_patch_key"]
            firsts = [tuple(p.data[0, :5].tolist()) for p in spool]
            return dict(zip(keys, firsts, strict=True))

        two = held(parts[0] + parts[1])
        grown = held(parts[0] + parts[1] + later + parts[2])
        assert len(grown) == 4 and two.items() <= grown.items()

        # one that comes late, before the first of three
        three = held(b"".join(parts))
        grown = held(
            b"".join(parts) + station("A", count=100, seed=9, start=START - ms(1000))
        )
        assert len(three) == len(grown) == 3
        assert len(three.items() & grown.items()) == 2

        half = station("A", count=50, seed=3)
        rest = station("A", count=50, seed=4, start=START + ms(500))
        two = held(half + parts[0] + parts[1])
        grown = held(half + parts[0] + parts[1] + rest)
        assert len(two) == len(grown) == 3 and two.items() <= grown.items()

    @pytest.mark.parametrize(
        "encodings", ["steim2 float32 steim1", "float32 float64", "steim2 text"]
    )
    def test_stations_of_other_sample_types(self, tmp_path, encodings):
        """A patch holds samples of one type, as they are in the file, where
        dascore makes floats, or text, of them all.
        """
        written = dict(zip("ABC", encodings.split(), strict=False))
        raw = b"".join(station(n, encoding=e) for n, e in written.items())
        path = write(tmp_path / "x.mseed", raw)
        patches = dasrust.read(path)
        stated = [p.attrs["sample_type"] for p in patches]
        assert len(set(stated)) == len(stated) == 2 and len(dascore.read(path)) == 1
        for patch, kind in zip(patches, stated, strict=True):
            for name, row in zip(patch.get_array("station"), patch.data, strict=True):
                data = samples(written.pop(name), 600)
                assert SAMPLE_TYPES[str(data.dtype)] == kind
                assert row.dtype == data.dtype
                np.testing.assert_array_equal(row, data)
        assert not written

    @pytest.mark.parametrize("second", [1, 2])
    @pytest.mark.parametrize("name", ["A", "B"])
    def test_publication_version(self, tmp_path, name, second):
        """A patch has the publication version of its records where they all
        have one, and else none, where dascore's is the first record's.
        """
        start = START + ms(6000) * (name == "A")
        other = station(name, start=start, pubversion=second)
        path = write(tmp_path / "x.mseed", station("A", pubversion=1) + other)
        (patch,) = dasrust.read(path)
        stated = dict(patch.attrs).get("mseed_publication_version")
        assert stated == (1 if second == 1 else None)

    def test_half_a_sample(self, tmp_path):
        """Half a sample off the last end is on; a microsecond more is not."""
        for sign in (-1, 1):
            for off, count in ((0.5, 1), (0.5001, 2)):
                path = write(tmp_path / "x.mseed", at(0, 100 + sign * off))
                assert len(dasrust.read(path)) == count

    def test_out_of_order(self, tmp_path):
        """Records in no order of time are the recording still, as dascore
        sorts them, where ObsPy has a trace for each.
        """
        order = [3, 0, 4, 1, 2]
        parts = split(at(*(100 * k for k in range(5))))
        raw = b"".join(parts[k] for k in order)
        path = write(tmp_path / "x.mseed", raw)
        both(lambda dc: dc.read(path))
        (patch,) = dasrust.read(path)
        data = np.concatenate([samples("int32", 100, seed=k) for k in range(5)])
        np.testing.assert_array_equal(patch.data[0], data)

    def test_windows_in_time(self, tmp_path):
        """A window of a recording is read natively, and is its part of the
        whole; as is a spool's, from its index.
        """
        raw = station("A", rate=99.98, count=50_000)
        path = write(tmp_path / "x.mseed", raw)
        (whole,) = dasrust.read(path)
        found = []
        window = {"time": (40_000, 40_100), "samples": True}
        _, read = counted(lambda: found.extend(dasrust.read(path, **window)))
        assert read
        spool = dasrust.spool(tmp_path).update()
        assert len(spool) == 1
        ends = tuple(whole.get_array("time")[[40_000, 40_099]])
        found.extend(spool.select(time=ends))
        assert len(found) == 2
        for patch in found:
            np.testing.assert_array_equal(patch.data, whole.data[:, 40_000:40_100])
            np.testing.assert_array_equal(
                patch.get_array("time"), whole.get_array("time")[40_000:40_100]
            )

    def test_damaged_record(self, tmp_path):
        """A record that cannot unpack is named by a load of the recording; a
        window beside it loads.
        """
        parts = split(station("A", rate=99.98, count=50_000))
        parts[20] = unpackable(parts[20])
        path = write(tmp_path / "x.mseed", b"".join(parts))
        start, place = pymseed_place(path, 20)
        named = f"the record of {start} at byte {place}: "
        message = f"{re.escape(f'{path} was not read: {named}')}.*XX_A_00_H_S_F.*Steim2"
        with pytest.raises(InvalidFiberFileError, match=message):
            dasrust.read(path)
        (patch,) = dasrust.scan(path)
        assert patch.shape == (1, 50_000)
        for rest in ((0, 100), (49_900, 50_000)):
            (window,) = dasrust.read(path, time=rest, samples=True)
            expected = samples("steim2", 50_000)[slice(*rest)]
            np.testing.assert_array_equal(window.data[0], expected)

    @pytest.mark.usefixtures("dascores_keys")
    def test_damaged_beside(self, tmp_path):
        """Nor is another patch's row read in its place: dascore, where the
        damaged source drifts, has the one beside under the patch's key.
        """
        late = trace(100, sid=SID.replace("STA", "A"), start=START + ms(1001))
        first = at(0, sid=SID.replace("STA", "A"))
        beside = at(0, 100, sid=SID.replace("STA", "B"))
        path = write(tmp_path / "x.mseed", first + unpackable(late) + beside)
        assert [p.shape for p in dasrust.scan(path)] == [(2, 200)]
        with pytest.raises(InvalidFiberFileError, match="XX_A_00_H_S_F"):
            dasrust.read(path, seed_id=(0, 1), samples=True)

    @pytest.mark.usefixtures("dascores_keys")
    @pytest.mark.parametrize("dtype", ["float32", "bool"])
    def test_converted(self, tmp_path, dtype):
        """An array recorded with a conversion numpy makes is of the recording
        as well: dascore's reader has the records of station A apart, 99.98 Hz
        being off the microsecond, and station B, of one record, under the
        patch's key.
        """
        kwargs = {"count": 300, "encoding": "float64", "rate": 99.98}
        first = station("A", seed=1, **kwargs)
        beside = station("B", seed=2, reclen=4096, **kwargs)
        path = write(tmp_path / "x.mseed", first + beside)
        assert (len(split(first)), len(split(beside))) == (6, 1)
        (patch,) = dasrust.scan(path)
        stored = np.asarray([samples("float64", 300, seed) for seed in (1, 2)])
        for rows in ((0, 1), (1, 2), (0, 2)):
            shape = (rows[1] - rows[0], 300)
            source = ArraySource(
                path=str(path),
                format="MSEED",
                version="2",
                key=patch.source_patch_key,
                windows=(rows, (0, 300)),
                shape=shape,
                extent=(2, 300),
                dtype=stored.dtype,
            )
            array = LazyArray(Recipe.from_sources([source], dtype=dtype))
            expected = stored[slice(*rows)].astype(dtype)
            np.testing.assert_array_equal(np.asarray(array), expected)


def late(path, start=START, encoding="int32"):
    """A file of stations A and B, 200 samples each, the second record of A
    a microsecond late: dascore's reader has its records apart, and B alone
    under the key of the two.
    """
    raw = b""
    for k, (name, second) in enumerate((("A", 1_000), ("B", 0))):
        data = samples(encoding, 200, seed=k + start % 97)
        kwargs = {"sid": f"FDSN:XX_{name}_00_H_S_F", "encoding": encoding}
        raw += records(data[:100], start=start, **kwargs)
        raw += records(data[100:], start=start + ms(1000) + second, **kwargs)
    return write(path, raw)


@pytest.mark.usefixtures("dascores_keys")
class TestKeys:
    """The kernel's patches have keys of their own, by which dascore's reader
    has none, whatever asks it: it would have other rows by its own.
    """

    @pytest.mark.parametrize("backend", ["lazy", "lazy[numpy]"])
    def test_lazy_spool(self, tmp_path, backend):
        """A spool on another lazy backend hands out the kernel's rows."""
        for k in range(2):
            late(tmp_path / f"{k}.mseed", START + k * ms(2000))
        files = [dasrust.read(tmp_path / f"{k}.mseed")[0] for k in range(2)]
        whole = np.concatenate([p.data for p in files], axis=1)
        for spool, n in (
            (dasrust.spool(tmp_path / "0.mseed"), 1),
            (dasrust.spool(tmp_path).update(), 2),
        ):
            on = spool.set_backend(backend)
            assert [np.asarray(p.data).tolist() for p in on] == [
                p.data.tolist() for p in files[:n]
            ]
            row = on.select(seed_id=(0, 1), samples=True)[0]
            assert row.get_array("station").tolist() == ["A"]
            np.testing.assert_array_equal(np.asarray(row.data), files[0].data[:1])
            for time in (1, 2, None):
                pieces = [np.asarray(p.data) for p in on.chunk(time=time)]
                found = np.concatenate(pieces, axis=1)
                np.testing.assert_array_equal(found, whole[:, : n * 200])
                assert len(pieces) == (1 if time is None else n * 2 // time)

    def test_text_joined(self, tmp_path):
        """Files of text join, which dascore's reader reads to join them."""
        for k in range(2):
            late(tmp_path / f"{k}.mseed", START + k * ms(2000), encoding="text")
        parts = [dasrust.read(tmp_path / f"{k}.mseed")[0].data for k in range(2)]
        (merged,) = dasrust.spool(tmp_path).update().chunk(time=None)
        np.testing.assert_array_equal(merged.data, np.concatenate(parts, axis=1))

    @pytest.mark.parametrize("api", ["python", "rust"])
    def test_every_row_of_a_cut_member(self, tmp_path, api):
        """A member a merge cuts keeps each of its rows, not the first and
        last, whose labels its row in the index states as their range.
        """
        for k in range(2):
            raw = [
                station(name, encoding="int32", seed=s, start=START + k * ms(5000))
                for s, name in enumerate("ABC")
            ]
            write(tmp_path / f"{k}.mseed", b"".join(raw))
        cut = {"time": (np.datetime64(START + ms(1000), "ns"), None)}
        spool = dasrust.spool(tmp_path).update()
        if api == "python":
            once = spool.chunk(time=None)
            again = once.select(**cut).chunk(time=None)
            found = [np.asarray(p.data) for p in (*once, *again)]
        else:
            maps = dasrust.get_config().directory_index_map_dir
            merge = ("merge", "time")
            found = []
            for after in ([merge], [merge, ("select", cut), merge]):
                given = (tmp_path, [], False, maps, after, "iter")
                found += _engine._rust_api.open_spool(*given)["answers"]
            found = [p["data"] for p in found]
        rows = [samples("int32", 600, seed=s) for s in range(3)]
        whole = np.array([np.concatenate([row[:500], row]) for row in rows])
        assert len(found) == 2
        for data, start in zip(found, (0, 100), strict=True):
            assert data.shape == (3, 1100 - start)
            # either file's samples where the two overlap
            apart = np.r_[start:500, 600:1100]
            np.testing.assert_array_equal(data[:, apart - start], whole[:, apart])

    def test_codes_alike(self, tmp_path):
        """Two ids whose codes joined by dots are alike have a key each, where
        dascore gives the samples of the last for both.
        """
        one = trace(sid="FDSN:A_S1_B.C_H_S_F", version=3)
        two = trace(sid="FDSN:A.B_S2_C_H_S_F", version=3, seed=1)
        path = write(tmp_path / "x.mseed", one + two)
        wanted = [samples("steim2", 600, seed=k) for k in range(2)]
        for spool in (dasrust.spool(path), dasrust.spool(tmp_path).update()):
            found = {p.get_array("station")[0]: np.asarray(p.data) for p in spool}
            assert sorted(found) == ["S1", "S2"]
            for name, data in zip(("S1", "S2"), wanted, strict=True):
                np.testing.assert_array_equal(found[name], [data])

    def test_a_file_that_grows(self, tmp_path):
        """Records added at the end of a file change nothing of what a spool
        or a patch made before lists of it: a file of one piece, to which a
        gap comes, then one of two, whose last piece grows.
        """

        def piece(seconds, seed=0):
            start = START + seconds * 1_000_000_000
            return trace(600, "int32", seed, start=start)

        first = samples("int32", 600, 0)
        path = write(tmp_path / "x.mseed", piece(0))
        spool = dasrust.spool(tmp_path).update()
        windows = spool.chunk(time=2)
        held, merged = spool[0], spool.chunk(time=None)[0]
        raw = piece(0)
        for k, start in enumerate((20, 26, 60), start=1):
            raw += piece(start, seed=k)
            write(path, raw)
            for patch in (held, merged, spool[0], spool.chunk(time=None)[0]):
                np.testing.assert_array_equal(patch.data, [first])
            assert len(list(spool)) == 1
            parts = [patch.data for patch in windows]
            np.testing.assert_array_equal(np.hstack(parts), [first])
            held, merged = spool[0], spool.chunk(time=None)[0]
        spool = spool.update()
        assert [patch.shape for patch in spool] == [(1, 600), (1, 1200), (1, 600)]
        # the last piece grows: a patch, a window that ends there and a merge
        # with a file after it stay as they were until the next update
        write(tmp_path / "y.mseed", piece(66, seed=8))
        spool = spool.update()
        last, windows, merged = spool[2], spool.chunk(time=6), spool.chunk(time=None)
        wanted = [np.asarray(patch.data) for patch in merged]
        write(path, raw + piece(66, seed=9))
        for spool in (spool, dasrust.spool(tmp_path)):
            assert [p.shape[1] for p in spool] == [600, 1200, 600, 600]
            np.testing.assert_array_equal(spool[2].data, last.data)
        for k, seed in enumerate((0, 1, 2, 3, 8)):
            np.testing.assert_array_equal(
                windows[k].data, [samples("int32", 600, seed)]
            )
        assert len(windows) == 5
        for patch, held in zip(merged, wanted, strict=True):
            np.testing.assert_array_equal(patch.data, held)
        assert [p.shape[1] for p in spool.update()] == [600, 1200, 1200, 600]

    @pytest.mark.parametrize("how", ["snap", "client"])
    def test_pieces_dascore_scans(self, tmp_path, how):
        """A file dascore scans, under another snap or for a client, is read
        by its keys, the pieces of a recording too.
        """
        later = START + 9_000_000_000
        raw = trace(100, "int32", 0) + trace(100, "int32", 1, start=later)
        write(tmp_path / "x.mseed", raw)
        if how == "snap":
            spool = dasrust.spool(tmp_path, snap=False).update(progress=None)
        else:
            with ThreadPoolExecutor(1) as client:
                spool = dasrust.spool(tmp_path).update(progress=None, client=client)
        first, second = spool
        np.testing.assert_array_equal(first.data, [samples("int32", 100, 0)])
        np.testing.assert_array_equal(second.data, [samples("int32", 100, 1)])

    @pytest.mark.parametrize(
        "written",
        [
            pytest.param([(1, 600), (20, 600)], id="anew"),
            pytest.param([(0, 600), (20, 600), (-6, 600)], id="before the first"),
        ],
    )
    def test_a_file_written_anew(self, tmp_path, written):
        """A file that holds the patch no longer is refused, not skipped,
        with an error that says what to do.
        """

        def raw(pieces):
            starts = [(START + s * 1_000_000_000, n) for s, n in pieces]
            return b"".join(trace(n, "int32", start=at) for at, n in starts)

        path = write(tmp_path / "x.mseed", raw([(0, 600)]))
        spool = dasrust.spool(tmp_path).update()
        held, windows = spool[0], spool.chunk(time=2)
        write(path, raw(written))
        for read in (
            lambda: np.asarray(held.data),
            lambda: spool[0],
            lambda: list(spool),
            lambda: list(windows),
        ):
            with pytest.raises(DASCoreError, match=r"changed.*`update\(\)`"):
                read()

    @pytest.mark.parametrize("indexed", [False, True])
    def test_a_file_that_grew(self, tmp_path, indexed):
        """A patch whose file holds another station in its place by the time
        its samples are read is refused, not given that station's (#103),
        and the error says what to do.
        """
        path = write(tmp_path / "x.mseed", station("B", seed=1))

        def opened():
            return dasrust.spool(tmp_path).update() if indexed else dasrust.spool(path)

        patch = opened()[0]
        write(path, station("B", seed=1) + station("A"))
        with pytest.raises(InvalidFiberFileError, match=r"changed.*`update\(\)`"):
            np.asarray(patch.data)
        (patch,) = opened()
        wanted = [samples("steim2", 600, seed=k) for k in range(2)]
        np.testing.assert_array_equal(patch.data, wanted)

    def test_a_file_swapped_for_another(self, tmp_path):
        """Files renamed for each other, of one size and time, are not read
        under the other's labels.
        """
        paths = {name: tmp_path / f"{name}.mseed" for name in "ABCD"}
        for k, (name, path) in enumerate(paths.items()):
            write(path, station(name, encoding="int32", seed=k))
            os.utime(path, ns=(START, START))
        patches = list(dasrust.spool(tmp_path).update())
        paths["C"].rename(tmp_path / "away")
        paths["D"].rename(paths["C"])
        (tmp_path / "away").rename(paths["D"])
        for patch in patches:
            (name,) = patch.get_array("station")
            if name in "AB":
                wanted = samples("int32", 600, seed="ABCD".index(name))
                np.testing.assert_array_equal(patch.data, [wanted])
                continue
            with pytest.raises(InvalidFiberFileError, match="set its time to now"):
                np.asarray(patch.data)

    def test_dascores_reader(self, tmp_path):
        """Neither has a patch by a key of the other's."""
        path = late(tmp_path / "x.mseed")
        (ours,), theirs = dasrust.scan(path), dascore.scan(path)
        assert len(theirs) == 3
        assert ours.source_patch_key not in {x.source_patch_key for x in theirs}
        assert len(dascore.read(path, source_patch_key=ours.source_patch_key)) == 0
        for one in theirs:
            assert len(dasrust.read(path, source_patch_key=one.source_patch_key)) == 0

    @pytest.mark.parametrize("native", [True, False])
    def test_index_of_the_other_reader(self, tmp_path, native):
        """An index one reader made is built again, with a warning, when the
        other opens it, and read as it stands after.
        """
        late(tmp_path / "0.mseed")
        shutil.copy(fetch("h5_simple_1.h5"), tmp_path / "x.h5")
        with dasrust.native_readers(native):
            first = dasrust.spool(tmp_path).update()
            assert len(first) == (2 if native else 4)
        names = (
            "dasrust's readers",
            "dascore's readers, as under native_readers(False)",
        )
        made_by, opened_by = names if native else names[::-1]
        said = re.escape(
            f"was scanned by {made_by}; rescanning its files by {opened_by}."
        )
        with dasrust.native_readers(not native):
            spool = dasrust.spool(tmp_path)
            # opened, not read: the spool of the first readers keeps its rows
            assert len(first) == (2 if native else 4)
            with pytest.warns(UserWarning, match=said):
                assert len(spool) == (4 if native else 2)
            rows = [p for p in spool if "station" in p.coords.coord_map]
            alone = dasrust.read(tmp_path / "0.mseed")
            assert len(alone) == (3 if native else 1)
            assert sorted(p.data.tolist() for p in rows) == sorted(
                p.data.tolist() for p in alone
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                assert len(dasrust.spool(tmp_path)) == len(spool)

    @pytest.mark.parametrize("native", [True, False])
    def test_kept_index_of_the_other_reader(self, tmp_path, native):
        """Where it cannot be written it is as none, and left as it is."""
        root = tmp_path / "archive"
        root.mkdir()
        path = late(root / "0.mseed")
        with dasrust.native_readers(native):
            assert len(dasrust.spool(root).update()) == (1 if native else 3)
        made = (root / ".dasrust_index.sqlite3").read_bytes()
        try:
            root.chmod(0o555)
            if os.access(root, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            with dasrust.native_readers(not native):
                found = sorted(p.data.tolist() for p in dasrust.spool(root))
                assert found == sorted(p.data.tolist() for p in dasrust.read(path))
                assert len(found) == (3 if native else 1)
        finally:
            root.chmod(0o755)
        assert (root / ".dasrust_index.sqlite3").read_bytes() == made


# Two files of 50 records of 400 samples at 100 Hz, each this many samples
# off the grid of that rate at its end.
DRIFTS = [0.1, 0.19, -0.19, 0.25, -0.25, 0.6, -0.6, 1.2, -1.2, 5, -5]


def drifting(path, drift, ends, sid=SID, start=START):
    """A recording in records that end at these samples, whose clock drifts
    evenly by `drift` samples to its end; with the true time of each sample.
    """
    count = ends[-1]
    times = start + np.arange(count) * ms(10) * (1 + drift / count)
    raw = b""
    for a, z in zip([0, *ends[:-1]], ends, strict=True):
        at_ = round(times[a] / 1000) * 1000
        raw += records(np.arange(a, z, dtype="int32"), sid, at_, reclen=4096)
    with open(path, "ab") as file:
        file.write(raw)
    return times


class TestDrift:
    """A recording whose last record ends more than a fifth of a sample from
    the grid of the rate it states has the step from its start to its end.
    """

    @pytest.mark.parametrize("drift", DRIFTS)
    def test_files_joined(self, tmp_path, drift):
        """Files of a drifting recording join as before, no sample lost, each
        labelled to a fraction of a sample.
        """
        ends, start, times = list(range(400, 20_001, 400)), START, []
        for k in range(2):
            path = tmp_path / f"{k}.mseed"
            times.append(drifting(path, drift, ends, start=start))
            start = times[-1][-1] + times[-1][1] - times[-1][0]
            (patch,) = dasrust.read(path)
            stated = np.timedelta64(10, "ms")
            assert (patch.coords.step("time") == stated) == (abs(drift) <= 0.2)
            assert patch.attrs.sample_rate == 100.0
        (joined,) = dasrust.spool(tmp_path).update().chunk(time=None)
        assert joined.shape == (1, 40_000)
        np.testing.assert_array_equal(joined.data[0], np.tile(np.arange(20_000), 2))
        off = joined.get_array("time").astype("int64") - np.concatenate(times)
        # the records of a fitted one start on the microsecond
        most = 0.4 if abs(drift) <= 0.2 else 0.25
        assert np.abs(off).max() < most * ms(10)

    def test_channels(self, tmp_path):
        """The components of one digitizer, whose last records differ in
        length, are one patch; one that does not drift with them is its own,
        by a key of its own.
        """
        path = tmp_path / "x.mseed"
        for k, name in enumerate("ABCD"):
            ends = [*range(390 + 7 * k, 20_000, 390 + 7 * k), 20_000]
            drift = 5 if name != "C" else 0
            drifting(path, drift, ends, sid=f"FDSN:XX_{name}_00_H_S_F")
        patches = {
            tuple(p.get_array("station")): p.coords.step("time")
            for p in dasrust.read(path)
        }
        assert set(patches) == {("A", "B", "D"), ("C",)}
        # the samples of the last record are counted at the rate it states
        off = patches["A", "B", "D"] - np.timedelta64(10_002_500, "ns")
        assert abs(off) <= np.timedelta64(50, "ns")
        assert patches[("C",)] == np.timedelta64(10, "ms")
        keys = {p.source_patch_key for p in dasrust.scan(path)}
        assert len(keys) == 2
        for patch in dasrust.spool(path):
            assert tuple(patch.get_array("station")) in patches
            np.testing.assert_array_equal(patch.data[0], np.arange(20_000))

    def test_stations_apart(self, tmp_path):
        """A station whose clock keeps the rate it states has its own times
        beside one whose clock does not, however near the two end.
        """
        path = tmp_path / "x.mseed"
        ends = list(range(50, 201, 50))
        late = drifting(path, 0.2668, ends, sid=SID.replace("STA", "A"))
        exact = drifting(path, 0, ends, sid=SID.replace("STA", "B"))
        first, second = dasrust.read(path)
        for patch, name, times in ((first, "A", late), (second, "B", exact)):
            assert patch.get_array("station").tolist() == [name]
            off = patch.get_array("time").astype("int64") - times
            assert np.abs(off).max() < ms(1)
        np.testing.assert_array_equal(second.get_array("time").astype("int64"), exact)

    def test_components(self, tmp_path):
        """The channel codes of one digitizer are a patch each, of one step,
        though their last records differ in length.
        """
        path = tmp_path / "x.mseed"
        for k, code in enumerate("ENZ"):
            ends = [*range(390 + 7 * k, 20_000, 390 + 7 * k), 20_000]
            drifting(path, 5, ends, sid=f"FDSN:XX_A_00_H_H_{code}")
        patches = dasrust.read(path)
        codes = [p.get_array("channel")[0] for p in patches]
        assert codes == ["HHE", "HHN", "HHZ"]
        times = [p.get_coord("time") for p in patches]
        assert times[0].step != np.timedelta64(10, "ms")
        assert times[0] == times[1] == times[2]
        for patch in dasrust.spool(path):
            assert patch.get_coord("time") == times[0]
            np.testing.assert_array_equal(patch.data[0], np.arange(20_000))

    @pytest.mark.parametrize("drift", DRIFTS)
    def test_written_again(self, tmp_path, drift):
        """It is read back as it was, at the rate the recorder stated, but for
        the drift of one sample and the rounding of version 2 to microseconds,
        each time it is written. A clock that drifts by 250 parts in a million
        is written at the rate of its labels, which version 2 rounds, and is
        read back from it within a fifth of a sample.
        """
        drifting(tmp_path / "x.mseed", drift, list(range(400, 20_001, 400)))
        (there,) = dasrust.read(tmp_path / "x.mseed")
        far = abs(drift) == 5
        for version in (2, 3):
            back = there
            for k in range(3):
                each = abs(drift) / 20_000 * ms(10) + 501
                most = 0.21 * ms(10) if far and version == 2 else (k + 1) * each
                again = tmp_path / f"{version}_{k}.mseed"
                _engine._rust_api.write_mseed(back, again, version=version)
                (back,) = dasrust.read(again)
                assert (back.attrs.sample_rate == 100.0) == (not far)
                np.testing.assert_array_equal(there.data, back.data)
                off = there.get_array("time") - back.get_array("time")
                assert np.abs(off.astype("int64")).max() <= most


def random_file(seed):
    """
    A file of a few sources, each a run of traces with gaps and overlaps
    between, their records shuffled: rates, counts, starts, encodings,
    versions and record lengths drawn so that some sources merge. And the
    recordings in it: a source, a start, and the samples from it on.
    """
    rng = np.random.default_rng(seed)
    out, recordings = [], []
    for name in rng.choice(list("ABCDEFG"), rng.integers(1, 5), replace=False):
        rate = float(rng.choice([1.0, 100.0, 250.0, 1000.0, 1024.0]))
        version = int(rng.choice([2, 3]))
        encoding = str(rng.choice(["steim1", "steim2", "int32", "float32"]))
        start = START + ms(int(rng.choice([0, 0, 0, 40])))
        apart = True
        for _ in range(rng.integers(1, 4)):
            count = int(rng.choice([1, 300, 600, 1200]))
            reclen = int(rng.choice([256, 512, 1024]))
            drawn = int(rng.integers(1000))
            raw = station(
                name,
                count=count,
                encoding=encoding,
                rate=rate,
                version=version,
                reclen=reclen,
                start=start,
                seed=drawn,
            )
            out.extend(split(raw))
            if apart:
                recordings.append([name, start, []])
            recordings[-1][2].extend(samples(encoding, count, drawn))
            step = round(count * 1e9 / rate)
            # a third of one sample, or a hundred of them and more
            off = int(rng.choice([0, 0, step // 3, -step // 3]))
            start += step + off
            apart = abs(off) * rate > 0.5e9
    order = rng.permutation(len(out))
    return b"".join(out[i] for i in order), recordings


class TestRandom:
    """Seeded files of sources merging or not."""

    @pytest.mark.parametrize("drawn", range(12))
    def test_recordings(self, tmp_path, drawn):
        """Each seed's file holds its recordings, to every scan and read."""
        raw, held = random_file(drawn)
        path = write(tmp_path / f"random_{drawn}.mseed", raw)
        spool = dasrust.read(path)
        # a version 2 start is whole microseconds
        found = [(name, at, row) for name, at, _, row in recordings(spool)]
        found, held = (
            sorted((name, round(at, -4), list(row)) for name, at, row in x)
            for x in (found, held)
        )
        assert found == held
        assert [p.shape for p in spool] == [p.shape for p in dasrust.scan(path)]
        assert list(dasrust.spool(path)) == list(spool)


def mutated(seed):
    """Two sources' records with a few bytes changed, most in the fixed
    headers; version 3 records resealed, so their CRCs hold, and the last
    digits of their rates kept, as dasrust steps by those otherwise
    (`TestRates`).
    """
    rng = np.random.default_rng(seed)
    version = 3 if seed % 2 else 2
    raw = interleaved(
        station("A", count=700, version=version),
        station("B", count=700, version=version, encoding="int32"),
    )
    parts = [bytearray(r) for r in split(raw)]
    for _ in range(rng.integers(1, 4)):
        record = parts[rng.integers(len(parts))]
        at = int(rng.integers(60 if rng.random() < 0.8 else len(record)))
        if version == 3 and (16 <= at < 22 or 28 <= at < 32):
            continue
        record[at] ^= int(rng.integers(1, 256))
    if version == 3:
        parts = [resealed(r) for r in parts]
    return b"".join(parts)


# Draw 21's header claims 3 * 10^9 samples, 11 GiB, which Linux and macOS
# leave untouched and Windows commits, or refuses.
HUGE = pytest.mark.skipif(sys.platform == "win32", reason="11 GiB may be refused")


# Those of a start moved by less than half a sample.
NEAR = {6, 22}
# Those of a record whose encoding became one that is not read.
UNREAD = {18, 23, 37}
# That of a last record that states more bytes than are left.
CUT = {31}


class TestMutated:
    """Seeded files of records with header bytes changed: each library's
    scans and reads alike, wherever the kernel takes or leaves the file.
    """

    @pytest.mark.parametrize("drawn", sorted(set(range(40)) - NEAR - UNREAD - CUT))
    def test_scans(self, tmp_path, drawn):
        """A scan."""
        path = write(tmp_path / f"mutated_{drawn}.mseed", mutated(drawn))
        both(lambda dc: dc.scan(path))

    @pytest.mark.parametrize(
        "drawn",
        [
            pytest.param(d, marks=HUGE) if d == 21 else d
            for d in sorted(set(range(40)) - NEAR - UNREAD - CUT)
        ],
    )
    def test_reads(self, tmp_path, drawn):
        """A read of every patch's data."""
        path = write(tmp_path / f"mutated_{drawn}.mseed", mutated(drawn))
        load = lambda dc: [np.asarray(p.data) for p in dc.read(path)]  # noqa: E731
        if run(lambda: dascore.scan(path)).value and run(lambda: load(dascore)).error:
            # records with samples that do not unpack
            with pytest.raises(InvalidFiberFileError, match="was not read: "):
                load(dasrust)
        else:
            both(load)

    @pytest.mark.parametrize("drawn", sorted(NEAR))
    def test_near(self, tmp_path, drawn):
        """A start less than half a sample off, at which dascore starts a patch."""
        path = write(tmp_path / f"mutated_{drawn}.mseed", mutated(drawn))
        ours, theirs = (dc.read(path) for dc in (dasrust, dascore))
        assert len(ours) < len(theirs)
        assert len({sum(p.data.size for p in spool) for spool in (ours, theirs)}) == 1

    @pytest.mark.parametrize("drawn", sorted(UNREAD))
    def test_unread(self, tmp_path, drawn):
        """A record in an encoding that is not read, which dascore refuses the
        file for, is left out alone, with a warning.
        """
        path = write(tmp_path / f"mutated_{drawn}.mseed", mutated(drawn))
        with pytest.raises(TypeError, match="data type ''"):
            dascore.read(path)
        with pytest.warns(UserWarning, match=r"left out: XX\.B\.00\.HSF \(encoding"):
            found = list(dasrust.spool(path))
        counts = {name: 0 for name in "AB"}
        for patch in found:
            for name in patch.get_array("station"):
                counts[name] += patch.shape[1]
        assert counts["A"] == 700 and 0 < counts["B"] < 700


def unpackable(record):
    """A Steim-2 record of version 2 whose first frame's fourth word holds a
    code Steim-2 lacks (nibble 10, dnib 00).
    """
    record = bytearray(record)
    (at,) = struct.unpack(">H", record[44:46])
    (nibbles,) = struct.unpack(">I", record[at : at + 4])
    struct.pack_into(">I", record, at, nibbles & ~(3 << 24) | 2 << 24)
    (word,) = struct.unpack(">I", record[at + 12 : at + 16])
    struct.pack_into(">I", record, at + 12, word & 0x3FFFFFFF)
    return bytes(record)


class TestErrors:
    """Where the kernel errs, its error names the file and the record."""

    def test_named_record(self, tmp_path):
        """Two patches, each with a record that cannot unpack, the second
        patch's first in the file: dascore's read meets that one first,
        dasrust's reads the first patch first. A spool's patch, read alone,
        names its own in both.
        """
        made = split(
            interleaved(
                station("S0", count=1500, seed=1),
                station("S1", count=1500, seed=2, start=START + ms(1)),
            )
        )
        made[1], made[4] = unpackable(made[1]), unpackable(made[4])
        path = write(tmp_path / "unpackable.mseed", b"".join(made))
        named = {}
        errors = {dascore: pymseed.MiniSEEDError, dasrust: InvalidFiberFileError}
        for dc, error in errors.items():
            calls = [
                lambda: [np.asarray(p.data) for p in dc.read(path)],
                lambda: np.asarray(dc.spool(path)[0].data),
                lambda: np.asarray(dc.spool(path)[1].data),
            ]
            raised = [run(call).error for call in calls]
            assert {type(e) for e in raised} == {error}
            named[dc] = [re.search(r"XX_(S\d)_", str(e))[1] for e in raised]
        assert named == {dascore: ["S1", "S0", "S1"], dasrust: ["S0", "S0", "S1"]}


def windows_file(path):
    """Three stations of 1500 samples, a record of 512 bytes at a time, each
    of an encoding of its own.
    """
    raw = interleaved(
        station("A", count=1500, seed=1),
        station("B", count=1500, seed=2, encoding="steim1"),
        station("C", count=1500, seed=3, encoding="int32"),
    )
    return write(path, raw)


class TestFill:
    """Windows of a patch's rows read as dascore's, natively."""

    @pytest.mark.parametrize(
        "select",
        [
            {"time": (0, 5)},
            {"time": (100, 1300)},
            {"time": (1499, 1500), "seed_id": (1, 3)},
            {"time": (700, 701), "seed_id": (0, 1)},
            {"seed_id": (2, 3)},
            {"time": (10, 10)},
        ],
    )
    def test_windows(self, tmp_path, select):
        """Within a record, across records, at the ends, by channel, empty."""
        path = windows_file(tmp_path / "w.mseed")
        _, read = counted(
            lambda: both(lambda dc: dc.read(path, samples=True, **select))
        )
        assert read or select.get("time") == (10, 10)

    def test_spool_windows(self, tmp_path):
        """A spool's rows selected in time and channel, each read natively."""
        path = windows_file(tmp_path / "w.mseed")
        start = np.datetime64(START, "ns")

        def selected(dc):
            spool = dc.spool(path).select(time=(start, start + np.timedelta64(4, "s")))
            return [p.select(seed_id=(1, 2), samples=True) for p in spool]

        _, read = counted(lambda: both(selected))
        assert read


# Spools of files a source's gaps and overlaps split, selected by channel
# and chunked in time.
SELECTED = [
    "gap",
    "gaps_apart",
    "overlap_of_records",
    "unmerged",
    "merged",
]
SPOOLED = {
    "channels": lambda dc, p: list(dc.spool(p).select(seed_id=(1, 2), samples=True)),
    "one_channel": lambda dc, p: list(dc.spool(p).select(seed_id=(0, 1), samples=True)),
    "selected_contents": lambda dc, p: (
        dc.spool(p).select(seed_id=(1, 2), samples=True).get_contents()
    ),
    "chunked": lambda dc, p: list(dc.spool(p).chunk(time=2)),
    "merged": lambda dc, p: list(dc.spool(p).chunk(time=None)),
    "overlapping": lambda dc, p: list(
        dc.spool(p).chunk(time=2.5, overlap=0.5, keep_partial=True)
    ),
    "chunked_contents": lambda dc, p: dc.spool(p).chunk(time=2).get_contents(),
    "selected_chunked": lambda dc, p: list(
        dc.spool(p).select(seed_id=(0, 2), samples=True).chunk(time=3)
    ),
}


class TestSpoolSelection:
    """Spools of MiniSEED files selected and chunked as dascore's, each
    patch read natively.
    """

    @pytest.mark.parametrize("call", sorted(SPOOLED))
    @pytest.mark.parametrize("case", SELECTED)
    def test_spooled(self, tmp_path, case, call):
        """Rows by channel, chunks of time, merges across them."""
        path = write(tmp_path / f"{case}.mseed", WRITTEN[case]())
        found = []
        _, read = counted(
            lambda: found.append(both(lambda dc: SPOOLED[call](dc, path)))
        )
        value = found[0].value
        holds = isinstance(value, list) and any(p.data.size for p in value)
        assert read or not holds


class TestParsedOnce:
    """A read parses the file once, however many patches or fill bands it
    reads.
    """

    def _parses(self, path):
        """The kernel reads and parses of a read of every patch's data,
        equal to dascore's.
        """
        before = _engine.kernel_parses()
        _, read = counted(
            lambda: both(lambda dc: [np.asarray(p.data) for p in dc.read(path)])
        )
        return read, _engine.kernel_parses() - before

    def test_many_patches(self, tmp_path):
        """Forty stations a millisecond apart, a patch each."""
        raw = interleaved(
            *(station(f"S{i}", start=START + ms(i), seed=i) for i in range(40))
        )
        assert self._parses(write(tmp_path / "many.mseed", raw)) == (40, 1)

    def test_bands(self, tmp_path):
        """One patch past a fill band (4 MiB) of samples."""
        raw = interleaved(*(station(f"S{i}", count=600_000) for i in range(2)))
        read, parses = self._parses(write(tmp_path / "bands.mseed", raw))
        assert read > 1
        assert parses == 1

    FORMS = ("patch", "file", "directory", "chunks", "read")

    @pytest.fixture(scope="class")
    def days(self, tmp_path_factory):
        """A recording for each form, written some seconds ago: one written
        in the last three is scanned each time, and no call sets when a file
        changed.
        """
        days = tmp_path_factory.mktemp("days")
        for form in self.FORMS:
            (days / form).mkdir()
            write(days / form / "day.mseed", station("A", count=20_000))
        sleep(3.1)
        return days

    @pytest.mark.skipif(
        sys.platform == "win32", reason="a file is not told from one in its place"
    )
    @pytest.mark.parametrize("form", FORMS)
    def test_windows(self, days, form):
        """Windows of a recording scan its file's records no more, once a
        patch of it was made, until the file changes.
        """
        path = days / form / "day.mseed"
        spool = dasrust.spool(path.parent if form == "directory" else path)
        held = spool[0]
        chunks = spool.chunk(time=10)
        cut = {
            "patch": lambda **window: held.select(**window),
            "file": lambda **window: spool[0].select(**window),
            "directory": lambda **window: spool[0].select(**window),
            "chunks": lambda time, **_: chunks[time[0] // 1000],
            "read": lambda **window: dasrust.read(path, **window)[0],
        }[form]
        data = samples("steim2", 20_000)
        before = _engine.kernel_parses()
        for start in range(0, 20_000, 1000):
            patch = cut(time=(start, start + 1000), samples=True)
            wanted = data[start : start + 1000]
            np.testing.assert_array_equal(patch.data, [wanted])
        assert _engine.kernel_parses() == before
        write(path, station("A", count=20_000, seed=1))
        np.testing.assert_array_equal(
            dasrust.read(path)[0].data, [samples("steim2", 20_000, seed=1)]
        )
        assert _engine.kernel_parses() == before + 1


class TestSwitch:
    """With native readers off, the MiniSEED readers are dascore's (a
    reader's replaced methods are tested of the registry's file, in
    test_kernels.py).
    """

    def test_switch(self, tmp_path):
        """With native readers off nothing is read natively."""
        path = write(tmp_path / "x.mseed", station("A"))
        with dasrust.native_readers(False):
            decoded, read = counted(
                lambda: [
                    dasrust.read(path),
                    dasrust.scan(path),
                    dasrust.spool(path)[0].data,
                ]
            )
        assert (decoded, read) == (0, 0)


def test_a_file_gone_since_the_index(tmp_path, monkeypatch):
    """Named as missing, also where pymseed is not installed."""
    path = write(tmp_path / "a.mseed", station("AAA"))
    spool = dasrust.spool(tmp_path).update(progress=None)
    path.unlink()
    monkeypatch.setitem(sys.modules, "pymseed", None)
    with pytest.raises(FileNotFoundError, match=r"a\.mseed"):
        spool[0].load()
