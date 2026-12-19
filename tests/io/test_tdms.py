"""
The native TDMS kernel reads as dascore's reader does.

Both TDMS files of the test data, and layouts an editor made of the
smaller (decimated chunks, more segments, a short last segment, float32
samples, properties renamed, blanked or of a type the reader refuses, a
file cut short), through `get_format`, `scan`, `scan_to_df`, `read` and
spools, against dascore: native where the kernel reads the file, dascore's
results where it declines.
"""

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from dasrust import _engine
from parity import alike, counted, directory

REGISTRY = ["iDAS005_tdms_example.626.tdms", "sample_tdms_file_v4713.tdms"]
SMALL = "sample_tdms_file_v4713.tdms"


def layout(raw):
    """Where the first segment keeps what the reader parses: each property's
    (name, offset of its type code), and the channel's data type code.
    """
    at = 28 + 4
    (length,) = struct.unpack_from("<i", raw, at)
    at += 4 + length + 4
    (count,) = struct.unpack_from("<i", raw, at)
    at += 4
    props = {}
    for _ in range(count):
        (length,) = struct.unpack_from("<i", raw, at)
        name = raw[at + 4 : at + 4 + length].decode()
        at += 4 + length
        props[name] = at
        (kind,) = struct.unpack_from("<i", raw, at)
        at += 4
        if kind == 0x20:
            (length,) = struct.unpack_from("<i", raw, at)
            at += 4 + length
        else:
            at += {1: 1, 2: 2, 3: 4, 4: 8, 5: 1, 6: 2, 7: 4, 8: 8, 9: 4, 10: 8}.get(
                kind, {0x21: 1, 0x44: 16}.get(kind, 0)
            )
    (length,) = struct.unpack_from("<i", raw, at)
    at += 4 + length + 8
    (length,) = struct.unpack_from("<i", raw, at)
    at += 4 + length + 4
    return props, at


def _edited(tmp_path, edit, name=SMALL):
    raw = bytearray(fetch(name).read_bytes())
    raw = edit(raw)
    path = tmp_path / f"edited_{name}"
    path.write_bytes(bytes(raw))
    return path


def _decimated(raw):
    raw[4] &= ~0b0010_0000
    return raw


def _segments(raw):
    return raw + raw


def _short_last(raw):
    return raw + raw + raw[: len(raw) // 3]


def _float32(raw):
    _, at = layout(raw)
    raw[at : at + 4] = struct.pack("<i", 9)
    return raw


def _int32(raw):
    _, at = layout(raw)
    raw[at : at + 4] = struct.pack("<i", 3)
    return raw


def _renamed(old, new):
    def edit(raw):
        props, _ = layout(raw)
        start = props[old] - len(old)
        raw[start : props[old]] = new.encode()
        return raw

    return edit


def _blank_host(raw):
    props, _ = layout(raw)
    at = props["SystemInfomation.OS.HostName"] + 4
    (length,) = struct.unpack_from("<i", raw, at)
    raw[at + 4 : at + 4 + length] = b" " * length
    return raw


def _type(name, kind):
    def edit(raw):
        props, _ = layout(raw)
        raw[props[name] : props[name] + 4] = struct.pack("<i", kind)
        return raw

    return edit


def _no_time(raw):
    props, _ = layout(raw)
    at = props["GPSTimeStamp"] + 4
    raw[at : at + 16] = bytes(16)
    return raw


def _unused_time_past_range(raw):
    """CPUTimeStamp, which the reader parses but does not use, past the
    times Python holds.
    """
    props, _ = layout(raw)
    at = props["CPUTimeStamp"] + 4
    raw[at : at + 16] = struct.pack("<Qq", 0, 2**63 - 1)
    return raw


def _cut_in_data(raw):
    return raw[: len(raw) - 12_345]


def _cut_in_header(raw):
    return raw[:2_000]


def _measure_length(raw):
    """A MeasureLength[m] stating twice the channels, of which dascore warns."""
    props, _ = layout(raw)
    at = props["MeasureLength[m]"]
    (kind,) = struct.unpack_from("<i", raw, at)
    form = {3: "<i", 4: "<q", 7: "<I", 9: "<f", 10: "<d"}[kind]
    (value,) = struct.unpack_from(form, raw, at + 4)
    struct.pack_into(form, raw, at + 4, value * 2)
    return raw


def _other_version(raw):
    """A lead-in stating another version, which the reader still reads."""
    raw[8:12] = struct.pack("<i", 4712)
    return raw


# Edits of the smaller file: each reads as dascore's, native where the
# kernel reads it.
EDITS = {
    "decimated": (_decimated, True),
    "segments": (_segments, True),
    "short_last": (_short_last, True),
    "decimated_segments": (lambda r: _segments(_decimated(r)), True),
    "decimated_short_last": (lambda r: _short_last(_decimated(r)), True),
    "float32": (_float32, True),
    "blank_host": (_blank_host, True),
    "no_host": (
        _renamed("SystemInfomation.OS.HostName", "SystemInfomation.OS.HostNaxx"),
        True,
    ),
    "cut_in_data": (_cut_in_data, True),
    "int32": (_int32, False),
    "no_gps_time": (_renamed("GPSTimeStamp", "GPSTimeStaxx"), False),
    "zero_gps_time": (_no_time, False),
    "unused_time_past_range": (_unused_time_past_range, False),
    "property_with_unit": (_type("PulseWidth[ns]", 0x19), False),
    "unknown_property_type": (_type("PulseWidth[ns]", 0x55), False),
    "no_multiplier": (
        _renamed("Fibre Length Multiplier", "Fibre Length Multiplxxx"),
        False,
    ),
    "cut_in_header": (_cut_in_header, False),
    "no_start": (_renamed("StartPosition[m]", "StartPositionxxx"), True),
    "measure_length": (_measure_length, False),
    "other_version": (_other_version, True),
}


class TestRegistry:
    """Every TDMS file of the test data reads natively, as dascore's."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_parity(self, name):
        """Detection, scans, reads and rows equal dascore's, natively."""
        alike(fetch(name))

    def test_directory(self, tmp_path):
        """A directory of them, indexed and read by each library."""
        decoded, read = directory(tmp_path, [fetch(x) for x in REGISTRY])
        assert decoded >= len(REGISTRY) and read


class TestEdited:
    """Layouts an editor made read as dascore's."""

    def test_decimated_last_chunk(self, tmp_path):
        """Decimated samples ending in a short chunk (1000 samples in chunks
        of 455) read natively.
        """
        path = _edited(tmp_path, _decimated, name=REGISTRY[0])
        alike(path)

    @pytest.mark.parametrize("edit", sorted(EDITS))
    def test_edited(self, tmp_path, edit):
        """Detection, scans, reads and rows equal dascore's."""
        how, native = EDITS[edit]
        path = _edited(tmp_path, how)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert bool(decoded) is native, edit
        if native:
            alike(path)
        else:
            both(lambda dc: dc.read(path))


class TestFill:
    """Windows of the samples read as dascore's, natively."""

    @pytest.mark.parametrize("edit", ["none", "decimated", "short_last"])
    def test_windows(self, tmp_path, edit):
        """Within a segment, across segments and chunks, and at the ends."""
        path = fetch(SMALL) if edit == "none" else _edited(tmp_path, EDITS[edit][0])
        cases = [
            {"time": (0, 5)},
            {"time": (100, 300), "distance": (7, 900)},
            {"time": (210, 230), "distance": (2431, 2432)},
            {"time": (215, 216)},
            {"distance": (0, 1)},
            {"time": (3, 3)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select.get("time") == (3, 3)


class TestParsedOnce:
    """Reads parse the file once while it is held."""

    def test_bands(self, tmp_path):
        """Five segments of the smaller file, past a fill band (4 MiB), read
        whole: the bands' reads share one parse.
        """
        path = _edited(tmp_path, lambda raw: raw * 5)
        before = _engine.kernel_parses()
        _, read = counted(
            lambda: both(lambda dc: [np.asarray(p.data) for p in dc.read(path)])
        )
        assert read > 1
        assert _engine.kernel_parses() - before == 1


class TestDetection:
    """TDMS detection, as dascore's, natively under the format's extension."""

    @pytest.mark.parametrize("ext", [".tdms", "", ".dat", ".h5"])
    def test_extensions(self, tmp_path, ext):
        """The answer is dascore's under every extension; native under .tdms."""
        path = tmp_path / f"x{ext}"
        path.symlink_to(fetch(SMALL))
        both(lambda dc: dc.get_format(path))
        if ext == ".tdms":
            assert _engine.native_format(path) == ("TDMS", "4713")

    @pytest.mark.parametrize(
        "head", [b"TDSh", b"tdsm", b"\xff\xfeDS", b"TDSm" + bytes(10)]
    )
    def test_lead_ins(self, tmp_path, head):
        """A lead-in TDMS's detector refuses, or a file too short for one."""
        raw = fetch(SMALL).read_bytes()
        path = tmp_path / "x.tdms"
        path.write_bytes(head + raw[4:] if len(head) == 4 else head)
        both(lambda dc: dc.get_format(path))

    def test_other_version(self, tmp_path):
        """Another version number is claimed as it is, as dascore claims it."""
        raw = bytearray(fetch(SMALL).read_bytes())
        raw[8:12] = struct.pack("<i", 4712)
        path = tmp_path / "x.tdms"
        path.write_bytes(bytes(raw))
        both(lambda dc: dc.get_format(path))
        both(lambda dc: dc.scan(path))


# Two processes whose hash seeds order dascore's set of attr names apart,
# each comparing a file's attrs and columns against dascore's.
SEEDED = """
import sys
from boundary import both
import dascore
path = sys.argv[1]
both(lambda dc: (dc.scan_to_df(path), list(dc.scan(path)[0].attrs.model_dump())))
named = ("interrogator.name", "pulse_width")
print([c for c in dascore.scan_to_df(path).columns if c in named])
"""


class TestPropertyAttrs:
    """An attr a property names falls among the others where dascore's set
    of names puts it, which the process's hash seed orders.
    """

    def test_values(self, tmp_path):
        """The attrs, columns and data, in this process."""
        path = _edited(tmp_path, _renamed("GaugeLength", "pulse_width"))
        both(lambda dc: (dc.scan_to_df(path), dc.scan(path)[0].attrs.model_dump()))
        both(lambda dc: [p.data for p in dc.read(path)])

    def test_order_follows_the_seed(self, tmp_path):
        """Under seeds that order the set apart, each process's order."""
        path = _edited(tmp_path, _renamed("GaugeLength", "pulse_width"))
        tests = str(Path(__file__).parents[1])
        orders = set()
        for seed in ("0", "3"):
            env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": tests}
            run = [sys.executable, "-c", SEEDED, str(path)]
            done = subprocess.run(
                run, env=env, capture_output=True, text=True, check=True
            )
            orders.add(done.stdout.strip().splitlines()[-1])
        assert len(orders) == 2
