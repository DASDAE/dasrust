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
import re
import struct
import sys
from fractions import Fraction

import dascore
import numpy as np
import obspy
import pymseed
import pytest
from dascore.exceptions import UnknownFiberFormatError
from dascore.utils.downloader import fetch
from pymseed import DataEncoding

import dasrust
from boundary import both, run
from dasrust import _engine
from parity import alike, channel_reads, counted, directory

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


def split(raw):
    """The records of `raw`, apart."""
    out, at = [], 0
    for record in pymseed.MS3Record.from_buffer(raw, unpack_data=False):
        out.append(raw[at : at + record.reclen])
        at += record.reclen
    return out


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
    "repeated": lambda: station("A") * 2,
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


# Those of them whose channel has fewer than three characters, as a source
# id spells it, and the code it stands for.
SHORT = {"padded_channel": ("H_S_", "HS"), "blank_channel": ("__", "")}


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
    "cut_short": lambda: cut(station("A"), 100),
    "trailing_bytes": lambda: station("A") + b"\x00" * 20,
    "bad_crc": lambda: flipped(station("A", version=3), 200),
    "zero_rate": lambda: station("A", rate=0.0, version=3, encoding="int32"),
    # a version 2 record whose blockette 1000 states another encoding
    "unmapped_encoding": lambda: flipped(station("A", encoding="int32"), 52),
    "no_blockette_1000": lambda: unblocked(station("A", encoding="int32")),
    # two groups of one key, of which dascore keeps the last for both
    "keyed_alike": lambda: (
        trace(sid="FDSN:A_S1_B.C_H_S_F", version=3)
        + trace(sid="FDSN:A.B_S2_C_H_S_F", version=3, seed=1)
    ),
    # one patch of text and numbers, its dtype "S11"
    "text_with_numbers": lambda: station("A") + station("B", encoding="text"),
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

    @pytest.mark.parametrize("case", sorted(set(WRITTEN) - set(SHORT)))
    def test_parity(self, tmp_path, case):
        """Detection, scans, reads and rows equal dascore's, natively."""
        path = write(tmp_path / f"{case}.mseed", WRITTEN[case]())
        assert _engine.native_format(path) == tuple(dasrust.get_format(path))
        same(path)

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

    @pytest.mark.parametrize("case", SHORT)
    def test_short_channels(self, tmp_path, case):
        """A channel of fewer than three characters is the code its file
        holds, in the coordinate, the tag and the index, where dascore has
        it as the source id spells it; all else is dascore's.
        """
        path = write(tmp_path / "x.mseed", WRITTEN[case]() + station("B"))
        keys, ours = (
            [scanned.source_patch_key for scanned in lib.scan(path)]
            for lib in (dascore, dasrust)
        )
        assert keys == ours and len(set(keys)) == 2
        theirs, patch = (
            {p.attrs.tag: p for p in lib.read(path)}[f"XX.00.{channel}"]
            for lib, channel in zip((dascore, dasrust), SHORT[case], strict=True)
        )
        for one, channel in zip((theirs, patch), SHORT[case], strict=True):
            assert one.get_array("seed_channel").tolist() == [channel]
        stated, read = (
            {k: v for k, v in dict(p.attrs).items() if k != "tag"}
            for p in (theirs, patch)
        )
        assert stated == read
        for name in set(theirs.coords.coord_map) - {"seed_channel"}:
            stated, read = (p.get_array(name) for p in (theirs, patch))
            np.testing.assert_array_equal(stated, read)
        np.testing.assert_array_equal(theirs.data, patch.data)
        spool = dasrust.spool(tmp_path).update()
        assert list(spool.select(tag=patch.attrs.tag)) == [patch]

    @pytest.mark.parametrize("codes", ["XX__00", "_STA_00", "__"])
    def test_blank_codes(self, tmp_path, codes):
        """A version 2 file of no station or network is found to be
        MiniSEED, and read as dascore reads it when told so.
        """
        path = write(tmp_path / "x.mseed", trace(sid=f"FDSN:{codes}_H_S_F"))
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
        cases = sorted(set(WRITTEN) - set(SHORT))
        paths = [write(made / f"{c}.mseed", WRITTEN[c]()) for c in cases]
        # but patches of one key, which fail to index under another
        # exception class than dascore's (the index's, a follow-up)
        declined = sorted(set(DECLINED) - {"keyed_alike"})
        paths += [write(made / f"{c}.mseed", DECLINED[c]()) for c in declined]
        others = ("etna_9n_3chan_10s.mseed", "small_channel_patch.sgy")
        paths += [fetch(name) for name in (*others, "kolsass_dts_netcdf3.nc")]
        decoded, read = directory(tmp_path, paths)
        assert decoded >= len(cases) + len(others) and read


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
        """The step is the rate's, and every sample at its time, in the
        pieces a version 2 file's microseconds leave; the file is spooled.
        """
        count = 5_000
        raw = station("A", rate=float(rate), count=count, version=version)
        path = write(tmp_path / "x.mseed", raw)
        patches = []
        assert counted(lambda: patches.extend(dasrust.read(path)))[0]
        step, most = 1 / rate, 501 if version == 2 else 1
        if version == 2 and rate in RATIOS:
            # which the samples of a record drift by
            step, most = 1 / RATIOS[rate], 100_000
        assert {p.get_coord("time").step_exact for p in patches} == {step}
        patches.sort(key=lambda p: p.coords.min("time"))
        data = np.concatenate([np.asarray(p.data)[0] for p in patches])
        np.testing.assert_array_equal(data, samples("steim2", count))
        labels = np.concatenate([p.coords.get_array("time") for p in patches])
        off = np.abs((labels - grid(rate, count)).astype("int64"))
        assert off.max() <= most
        assert version == 2 or len(patches) == 1
        contents = dasrust.spool(path).get_contents()
        assert len(contents) == len(patches)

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
        patches = dasrust.read(write(tmp_path / "x.mseed", raw))
        steps = {p.get_coord("time").step_exact for p in patches}
        assert steps == {1 / Fraction(rate)}
        assert {p.attrs["sample_rate"] for p in patches} == {np.float32(rate)}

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

    def test_days_joined(self, tmp_path):
        """Two days of a rate in single precision, read a record a patch,
        are joined, each record within a microsecond of where it starts.
        """
        count = 2 * 8_637_149
        raw = obspy_written("steim2", count, rate=99.967, reclen=2**15)
        spool = dasrust.spool(write(tmp_path / "x.mseed", raw))
        (patch,) = spool.chunk(time=None)
        time = patch.get_coord("time")
        assert (len(time), time.step_exact) == (count, Fraction(1000, 99_967))
        pieces = spool.get_contents().sort_values("time_min")
        starts = pieces["time_min"].to_numpy()
        assert len(starts) > 200
        away = (starts - starts[0]).astype("int64")
        samples_before = np.round(away * 99.967e-9).astype("int64")
        labels = patch.coords.get_array("time")[samples_before]
        assert np.abs((labels - starts).astype("int64")).max() <= 1_000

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

    @pytest.mark.parametrize("off", range(-2, 3))
    @pytest.mark.parametrize("rate", [1 / 3, 1 / 60, 200 / 3, 100.0])
    def test_touching(self, tmp_path, rate, off):
        """Records nanoseconds off each other's ends join where dascore
        joins them.
        """
        ends = START + round(10 * 10**9 / Fraction(rate).limit_denominator(1000))
        raw = station("A", count=10, rate=rate, version=3)
        raw += station("A", count=10, rate=rate, version=3, start=ends + off)
        path = write(tmp_path / "x.mseed", raw)
        shapes = [[p.shape for p in lib.read(path)] for lib in (dasrust, dascore)]
        assert shapes[0] == shapes[1]
        assert len(shapes[0]) == (1 if abs(off) <= (rate != 100.0) else 2)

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


def random_file(seed):
    """
    A file of a few sources, each a run of traces with gaps and overlaps
    between, their records shuffled: rates, counts, starts, encodings,
    versions and record lengths drawn so that some sources merge.
    """
    rng = np.random.default_rng(seed)
    out = []
    for name in rng.choice(list("ABCDEFG"), rng.integers(1, 5), replace=False):
        rate = float(rng.choice([1.0, 100.0, 250.0, 1000.0, 1024.0]))
        version = int(rng.choice([2, 3]))
        encoding = str(rng.choice(["steim1", "steim2", "int32", "float32"]))
        start = START + ms(int(rng.choice([0, 0, 0, 40])))
        for _ in range(rng.integers(1, 4)):
            count = int(rng.choice([1, 300, 600, 1200]))
            reclen = int(rng.choice([256, 512, 1024]))
            raw = station(
                name,
                count=count,
                encoding=encoding,
                rate=rate,
                version=version,
                reclen=reclen,
                start=start,
                seed=int(rng.integers(1000)),
            )
            out.extend(split(raw))
            step = round(count * 1e9 / rate)
            start += step + int(rng.choice([0, 0, step // 3, -step // 2]))
    order = rng.permutation(len(out))
    return b"".join(out[i] for i in order)


class TestRandom:
    """Seeded files of sources merging or not, read as dascore reads them."""

    @pytest.mark.parametrize("drawn", range(12))
    def test_parity(self, tmp_path, drawn):
        """Each seed's file through every scan and read form."""
        path = write(tmp_path / f"random_{drawn}.mseed", random_file(drawn))
        same(path)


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
        station("B", count=700, version=version, encoding="float32"),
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


# Draw 21's header claims 3 * 10^9 samples, 11 GiB. The engine allocates them
# before dascore's reader does and refuses the file; Windows commits what Linux
# and macOS leave untouched, and the second array is refused.
DOUBLED = pytest.mark.skipif(
    sys.platform == "win32", reason="two arrays of 11 GiB are refused"
)


class TestMutated:
    """Seeded files of records with header bytes changed: each library's
    scans and reads alike, wherever the kernel takes or leaves the file.
    """

    @pytest.mark.parametrize("drawn", range(40))
    def test_scans(self, tmp_path, drawn):
        """A scan."""
        path = write(tmp_path / f"mutated_{drawn}.mseed", mutated(drawn))
        both(lambda dc: dc.scan(path))

    @pytest.mark.parametrize(
        "drawn", [pytest.param(d, marks=DOUBLED) if d == 21 else d for d in range(40)]
    )
    def test_reads(self, tmp_path, drawn):
        """A read of every patch's data."""
        path = write(tmp_path / f"mutated_{drawn}.mseed", mutated(drawn))
        both(lambda dc: [np.asarray(p.data) for p in dc.read(path)])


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
    """Where the kernel errs, dascore's reader reads what it failed to."""

    def test_named_record(self, tmp_path):
        """Two patches, each with a record that cannot unpack, the second
        patch's first in the file: dascore's read meets that one first,
        dasrust's reads the first patch first and asks dascore for that
        patch alone, which names its record. A spool's patch, read alone,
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
        for dc in (dascore, dasrust):
            calls = [
                lambda: [np.asarray(p.data) for p in dc.read(path)],
                lambda: np.asarray(dc.spool(path)[0].data),
                lambda: np.asarray(dc.spool(path)[1].data),
            ]
            raised = [run(call).error for call in calls]
            assert {type(e) for e in raised} == {pymseed.MiniSEEDError}
            assert all(e.args == raised[0].args for e in raised)
            named[dc] = [re.search(r"XX_(S\d)_", str(e))[1] for e in raised]
        assert named == {dascore: ["S1", "S0", "S1"], dasrust: ["S0", "S0", "S1"]}


def windows_file(path):
    """Three stations of 1500 samples a record of 512 bytes at a time, one
    of them float32, so their patch is float64.
    """
    raw = interleaved(
        station("A", count=1500, seed=1),
        station("B", count=1500, seed=2, encoding="float32"),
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
            {"time": (1499, 1500), "channel": (1, 3)},
            {"time": (700, 701), "channel": (0, 1)},
            {"channel": (2, 3)},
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
            return [p.select(channel=(1, 2)) for p in spool]

        _, read = counted(lambda: both(selected))
        assert read


# Spools of files a source's gaps and overlaps split, selected by channel
# and chunked in time.
SELECTED = ["gap", "gaps_apart", "overlap", "unmerged", "merged", "repeated"]
SPOOLED = {
    "channels": lambda dc, p: list(dc.spool(p).select(channel=(1, 2))),
    "one_channel": lambda dc, p: list(dc.spool(p).select(channel=(0, 0))),
    "selected_contents": lambda dc, p: (
        dc.spool(p).select(channel=(1, 2)).get_contents()
    ),
    "chunked": lambda dc, p: list(dc.spool(p).chunk(time=2)),
    "merged": lambda dc, p: list(dc.spool(p).chunk(time=None)),
    "overlapping": lambda dc, p: list(
        dc.spool(p).chunk(time=2.5, overlap=0.5, keep_partial=True)
    ),
    "chunked_contents": lambda dc, p: dc.spool(p).chunk(time=2).get_contents(),
    "selected_chunked": lambda dc, p: list(
        dc.spool(p).select(channel=(0, 1)).chunk(time=3)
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
