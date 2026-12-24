"""
Detection of files that are not HDF5, as dascore's `get_format`.

The engine judges a file h5py cannot open: the HDF5 readers say no, the
byte-reading detectors (SAC, TDMS, SEG-Y, MiniSEED, Arrow patches) answer
as their readers' detectors do, and any other reader of such files makes the call
dascore's. A file holding the signature past a userblock is dascore's.
"""

import os
import struct

import dascore as dc
import pytest
from dascore.io.core import FiberIO
from dascore.utils.downloader import fetch, fetcher

from boundary import both
from dasrust import _engine

SIGNATURE = b"\x89HDF\r\n\x1a\n"
BYTE_FORMATS = {"DASARROW", "SAC", "TDMS", "segy", "MSEED"}


def _registry():
    out = []
    for name in sorted(fetcher.registry):
        path = fetch(name)
        if os.path.isfile(path) and os.path.getsize(path) <= 8_000_000:
            out.append(name)
    return out


FILES = _registry()


def _not_hdf5(name):
    with open(fetch(name), "rb") as f:
        return f.read(8) != SIGNATURE


def _byte_readers():
    """The readers whose detectors the engine runs on any file."""
    FiberIO.manager.load_plugins()
    out = []
    for name, versions in sorted(FiberIO.manager._format_version.items()):
        if name in {x.upper() for x in BYTE_FORMATS}:
            out += [(name, v, io) for v, io in sorted(versions.items())]
    return out


READERS = _byte_readers()


def _same(path, **kwargs):
    """DASRust's answer equals dascore's; the engine's own, where it has one,
    too.
    """
    both(lambda dc: dc.get_format(path, **kwargs))
    native = _engine.native_format(path, **kwargs)
    if native not in (None, "unknown"):
        assert tuple(native) == tuple(dc.get_format(path, **kwargs))
    return native


def _format(path):
    """The format dascore gives a file, None for none."""
    try:
        return dc.get_format(path)[0]
    except Exception:
        return None


class TestRegistry:
    """The registry files, as they are."""

    @pytest.mark.parametrize("name", [x for x in FILES if _not_hdf5(x)])
    def test_formats(self, name, tmp_path):
        """Under its own name, no extension and a foreign one, dasrust
        answers as dascore; a byte format's file natively under its own.
        """
        for ext in ("", ".xyz", None):
            path = fetch(name)
            if ext is not None:
                path = tmp_path / f"{os.path.splitext(name)[0]}{ext}"
                path.symlink_to(fetch(name))
            native = _same(path)
            if ext is None and _format(path) in BYTE_FORMATS:
                assert native is not None, name

    @pytest.mark.parametrize("name", FILES)
    def test_answers(self, name):
        """Each byte reader's own answer, on every file, is its
        get_version's.
        """
        path = fetch(name)
        for fmt, version, io in READERS:
            expected = io.get_format(path)
            native = _engine.native_format(path, fmt, version)
            if native is None:
                continue
            if native == "unknown":
                assert expected is False, (name, fmt, version)
            else:
                assert tuple(native) == tuple(expected), (name, fmt, version)


class TestFiles:
    """Files of no format, and signatures past a userblock."""

    def test_unknown(self, tmp_path):
        """A file of no format is dascore's to call unknown."""
        path = tmp_path / "x.dat"
        path.write_bytes(b"\x00" * 5000)
        assert _same(path) is None

    def test_format_given(self, tmp_path):
        """A byte format given for another file is unknown, natively."""
        path = tmp_path / "x.dat"
        path.write_bytes(b"\x00" * 5000)
        assert _same(path, file_format="TDMS") == "unknown"
        assert _same(path, file_format="DASDAE") == "unknown"

    @pytest.mark.parametrize("at", [512, 1024, 4096])
    def test_userblock_signature(self, tmp_path, at):
        """The signature at a userblock's end leaves the file to dascore."""
        raw = bytearray(fetch("sample_tdms_file_v4713.tdms").read_bytes())
        raw[at : at + 8] = SIGNATURE
        path = tmp_path / "x.tdms"
        path.write_bytes(bytes(raw))
        assert _engine.native_format(path) is None
        _same(path)

    def test_signature_elsewhere(self, tmp_path):
        """The signature where libhdf5 does not look is not HDF5."""
        raw = bytearray(fetch("sample_tdms_file_v4713.tdms").read_bytes())
        raw[700:708] = SIGNATURE
        path = tmp_path / "x.tdms"
        path.write_bytes(bytes(raw))
        assert _same(path) == ("TDMS", "4713")

    def test_julia_userblock(self):
        """A JLD2 file (HDF5 past a 512-byte header) is dascore's."""
        path = fetch("das_vader_1.jld2")
        assert _engine.native_format(path) is None
        _same(path)


def _mseed2(**edits):
    """A MiniSEED 2 fixed header, its fields as given."""
    fields = {
        "sequence": b"000001",
        "quality": b"D",
        "reserved": b" ",
        "station": b"ST01 ",
        "location": b"00",
        "channel": b"HSF",
        "network": b"XX",
        "time": struct.pack(">HHBBBBH", 2024, 33, 4, 5, 6, 0, 789),
        "samples": struct.pack(">H", 100),
        "rest": bytes(12),
        "offsets": struct.pack(">HH", 64, 48),
    }
    fields.update(edits)
    return b"".join(fields.values()).ljust(512, b"\x00")


class TestMiniSeed:
    """MiniSEED headers are judged as dascore's detector judges them."""

    @pytest.mark.parametrize(
        "edits",
        [
            {},
            {"sequence": b"00000a"},
            {"quality": b"X"},
            {"reserved": b"!"},
            {"station": b"st01 "},
            {"channel": b"H  "},
            {"channel": b"   "},
            {"channel": b"H S"},
            {"time": struct.pack(">HHBBBBH", 1899, 33, 4, 5, 6, 0, 789)},
            {"time": struct.pack(">HHBBBBH", 2024, 367, 4, 5, 6, 0, 789)},
            {"time": struct.pack(">HHBBBBH", 2024, 33, 24, 5, 6, 0, 789)},
            {"time": struct.pack(">HHBBBBH", 2024, 33, 4, 5, 61, 0, 789)},
            {"time": struct.pack(">HHBBBBH", 2024, 33, 4, 5, 6, 0, 10_000)},
            {"samples": struct.pack(">H", 0)},
            {"offsets": struct.pack(">HH", 40, 48)},
            {"offsets": struct.pack(">HH", 64, 20)},
            {"offsets": struct.pack(">HH", 64, 0)},
            # little-endian numbers, as some writers store them
            {
                "time": struct.pack("<HHBBBBH", 2024, 33, 4, 5, 6, 0, 789),
                "samples": struct.pack("<H", 100),
                "offsets": struct.pack("<HH", 64, 48),
            },
            {
                "time": struct.pack("<HHBBBBH", 2024, 367, 4, 5, 6, 0, 789),
                "samples": struct.pack("<H", 100),
                "offsets": struct.pack("<HH", 64, 48),
            },
        ],
    )
    def test_version_2(self, tmp_path, edits):
        """A fixed header, each field plausible or not: the detector's own
        answer is dascore's, and so is detection in its order.
        """
        path = tmp_path / "x.mseed"
        path.write_bytes(_mseed2(**edits))
        assert _same(path, file_format="MSEED") is not None
        _same(path)

    def test_registry_files_taken(self):
        """No registry file but the miniSEED one is taken for miniSEED."""
        taken = [
            name
            for name in fetcher.registry
            if _engine.native_format(fetch(name), "MSEED") not in (None, "unknown")
        ]
        assert taken == ["etna_9n_3chan_10s.mseed"]

    @pytest.mark.parametrize("head", [b"MS\x03", b"MS\x02", b"MS"])
    def test_version_3(self, tmp_path, head):
        """Version 3 by its marker alone, however short the file."""
        path = tmp_path / "x.mseed"
        path.write_bytes(head)
        assert _same(path, file_format="MSEED") is not None
        _same(path)

    def test_registry_file_native(self):
        """The registry's MiniSEED file is claimed natively; its scan and read
        equal dascore's.
        """
        path = fetch("etna_9n_3chan_10s.mseed")
        assert _engine.native_format(path) == ("MSEED", "2")
        both(lambda dc: dc.scan(path))
        both(lambda dc: dc.read(path))
