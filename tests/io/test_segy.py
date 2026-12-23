"""
The native SEG-Y kernel reads as dascore's reader does.

Both SEG-Y files of the test data, files dascore's writer makes of every
revision, and layouts written with the trace library (each sample format
it reads, little-endian, extended textual headers, Silixa's textual
header lines in ASCII and EBCDIC, trace positions and their scalars) or
edited (a non-standard minor revision, trailing bytes, an invalid date,
a trace count disagreeing with the binary header, other sample formats),
through `get_format`, `scan`, `scan_to_df`, `read` and spools, against
dascore: native where the kernel reads the file, dascore's results where
it declines.
"""

import struct
import warnings

import dascore
import dascore as dc
import numpy as np
import pytest
import segyio
from dascore.utils.downloader import fetch

import dasrust
from boundary import both
from dasrust import _engine
from parity import alike, counted, directory

REGISTRY = ["conoco_segy_1.sgy", "small_channel_patch.sgy"]
VERSIONS = ["0.0", "0.100", "1.0", "2.0", "2.1"]
TEXT_LINES = [
    "C 1 written for a test",
    "C11 UTC Time stamp: 2021/03/04 05:06:07.891011 (UTC)",
    "C14 AMPLITUDE VALUES PROPORTIONAL TO STRAINRATE; SC= X11600 TO NM/M/S",
]


def _patch():
    patch = dc.get_example_patch()
    patch = patch.rename_coords(distance="channel")
    return patch.update_coords(channel=np.arange(patch.shape[0]))


def written(path, version):
    """A file dascore's writer makes of the example patch."""
    _patch().io.write(path, "segy", file_version=version)
    return path


def made(
    path,
    data,
    fmt=5,
    endian="big",
    ext_headers=0,
    text=None,
    headers=None,
    revision=(1, 0),
):
    """A file the trace library makes of (channel, time) `data`."""
    spec = segyio.spec()
    spec.format = fmt
    spec.samples = np.arange(data.shape[1])
    spec.tracecount = data.shape[0]
    spec.endian = endian
    spec.ext_headers = ext_headers
    with segyio.create(str(path), spec) as f:
        f.bin.update(
            {
                segyio.BinField.Interval: 500,
                segyio.BinField.Samples: data.shape[1],
                segyio.BinField.SEGYRevision: revision[0],
                segyio.BinField.SEGYRevisionMinor: revision[1],
            }
        )
        if text is not None:
            f.text[0] = text
        for i, trace in enumerate(data):
            header = {
                segyio.TraceField.TRACE_SAMPLE_COUNT: data.shape[1],
                segyio.TraceField.TRACE_SAMPLE_INTERVAL: 500,
                segyio.TraceField.YearDataRecorded: 2021,
                segyio.TraceField.DayOfYear: 63,
                segyio.TraceField.HourOfDay: 5,
                segyio.TraceField.MinuteOfHour: 6,
                segyio.TraceField.SecondOfMinute: 7,
            }
            header.update((headers or {}).get(i, {}))
            f.header[i] = header
            f.trace[i] = trace
    return path


def _ascii_text():
    """A textual header in ASCII, as some writers leave it."""
    lines = [line.ljust(80).encode() for line in TEXT_LINES]
    return b"".join(lines).ljust(3200, b" ")


def _ints(rng, dtype, shape=(6, 50)):
    info = np.iinfo(dtype)
    return rng.integers(info.min, info.max, shape, dtype=dtype, endpoint=True)


def _positions(field_x, field_y, scalar):
    """Trace headers placing each trace, the first unlocated."""
    out = {}
    for i in range(6):
        out[i] = {
            field_x: 0 if i == 0 else 1000 * i + 7,
            field_y: 0 if i == 0 else -300 * i,
            segyio.TraceField.SourceGroupScalar: scalar,
            segyio.TraceField.ReceiverGroupElevation: 25 * i,
            segyio.TraceField.ElevationScalar: -10,
        }
    return out


RNG = np.random.default_rng(42)
FLOATS = RNG.normal(size=(6, 50)).astype(np.float32)
TF = segyio.TraceField

# Files the trace library makes: each read natively.
MADE = {
    "ieee_big": lambda p: made(p, FLOATS),
    "ieee_little": lambda p: made(p, FLOATS, endian="little"),
    "ibm_big": lambda p: made(p, FLOATS, fmt=1),
    "ibm_little": lambda p: made(p, FLOATS, fmt=1, endian="little"),
    "int32": lambda p: made(p, _ints(RNG, np.int32), fmt=2),
    "int16": lambda p: made(p, _ints(RNG, np.int16), fmt=3),
    "float64": lambda p: made(p, FLOATS.astype(np.float64), fmt=6),
    "int8": lambda p: made(p, _ints(RNG, np.int8), fmt=8),
    "int64": lambda p: made(p, _ints(RNG, np.int64), fmt=9),
    "uint32": lambda p: made(p, _ints(RNG, np.uint32), fmt=10),
    "uint16": lambda p: made(p, _ints(RNG, np.uint16), fmt=11),
    "uint64": lambda p: made(p, _ints(RNG, np.uint64), fmt=12),
    "uint8": lambda p: made(p, _ints(RNG, np.uint8), fmt=16),
    "ext_headers": lambda p: made(p, FLOATS, ext_headers=2),
    "ebcdic_text": lambda p: made(
        p, FLOATS, text="".join(x.ljust(80) for x in TEXT_LINES)
    ),
    "group_positions": lambda p: made(
        p, FLOATS, headers=_positions(TF.GroupX, TF.GroupY, -100)
    ),
    "cdp_positions": lambda p: made(
        p, FLOATS, headers=_positions(TF.CDP_X, TF.CDP_Y, 10)
    ),
    "revision_2_1": lambda p: made(p, FLOATS, revision=(2, 1)),
    "revision_0_100": lambda p: made(p, FLOATS, revision=(0, 100)),
}


def _edit_bytes(path, edits):
    raw = bytearray(path.read_bytes())
    for at, value in edits:
        raw[at : at + len(value)] = value
    path.write_bytes(bytes(raw))
    return path


def _ascii(path):
    made(path, FLOATS)
    return _edit_bytes(path, [(0, _ascii_text())])


def _minor(path, minor, trailing=b""):
    made(path, FLOATS)
    _edit_bytes(path, [(3200 + 301, bytes([minor]))])
    path.write_bytes(path.read_bytes() + trailing)
    return path


def _random_ibm(path):
    """IBM words of every kind: zeros, tiny, huge and NaN-like bit patterns."""
    words = RNG.integers(0, 2**32, (6, 50), dtype=np.uint64).astype(np.uint32)
    words[0, :4] = [0, 0x80000000, 0x7FFFFFFF, 0x00100000]
    made(path, np.zeros((6, 50), np.float32), fmt=1)
    raw = bytearray(path.read_bytes())
    for i, trace in enumerate(words):
        at = 3600 + i * (240 + 200) + 240
        raw[at : at + 200] = trace.astype(">u4").tobytes()
    path.write_bytes(bytes(raw))
    return path


def _ext_little(path, revision):
    """A little-endian file stating an extended sample count of 77, its
    revision bytes as given.
    """
    made(path, FLOATS, endian="little")
    edits = [(3200 + 68, struct.pack("<i", 77)), (3200 + 300, bytes(revision))]
    return _edit_bytes(path, edits)


def _stamped(stamp):
    """A textual header stating Silixa's time stamp `stamp`."""
    lines = [TEXT_LINES[0], f"C11 UTC Time stamp: {stamp} (UTC)", TEXT_LINES[2]]
    return "".join(x.ljust(80) for x in lines)


def _undated(year, day, text=None):
    """A file whose first trace header states `year` and `day`."""
    edit = {TF.YearDataRecorded: year, TF.DayOfYear: day}
    return lambda p: made(p, FLOATS, text=text, headers={0: edit})


EDITED = {
    "ascii_text": _ascii,
    "minor_80_whole": lambda p: _minor(p, 80),
    "random_ibm": _random_ibm,
    # dates dascore warns of, the time then relative to the first sample,
    # a Silixa stamp in the textual header left unread
    "invalid_date": _undated(99, 63),
    "no_date": _undated(0, 0),
    "day_past_the_year": _undated(2021, 400),
    "no_date_stamped": _undated(0, 0, _stamped("1970/01/01 00:00:00.891011")),
    # bytes unassigned before revision 2 holding a number, as Silixa's
    # exports hold the trace count there
    "ext_samples": lambda p: _edit_bytes(
        made(p, FLOATS), [(3200 + 68, struct.pack(">i", 50))]
    ),
    # revision 2 as a little-endian word's low byte: the count unread
    "ext_little_low_2": lambda p: _ext_little(p, (2, 0)),
    "ext_unassigned": lambda p: _edit_bytes(
        made(p, FLOATS, revision=(0, 0)), [(3200 + 68, struct.pack(">i", 1984))]
    ),
}

# Edits dascore refuses, or reads by rules the kernel leaves to it.
DECLINED = {
    "minor_80_trailing": lambda p: _minor(p, 80, b"x" * 7),
    "trailing_bytes": lambda p: _minor(p, 0, b"x" * 7),
    "trace_count": lambda p: made(p, FLOATS, headers={0: {TF.TRACE_SAMPLE_COUNT: 49}}),
    # every trace stating fewer samples than the binary header, which warns
    "trace_counts": lambda p: made(
        p, FLOATS, headers={i: {TF.TRACE_SAMPLE_COUNT: 49} for i in range(6)}
    ),
    "fixed_point": lambda p: _edit_bytes(
        made(p, FLOATS), [(3200 + 24, struct.pack(">h", 4))]
    ),
    # an extended sample count at revision 2, which the trace library reads,
    # and at revisions it reads off a little-endian word's high byte
    "ext_samples_revised": lambda p: _edit_bytes(
        made(p, FLOATS, revision=(2, 0)), [(3200 + 68, struct.pack(">i", 77))]
    ),
    "ext_samples_little_100": lambda p: _ext_little(p, (0, 100)),
    "ext_samples_little_2": lambda p: _ext_little(p, (0, 2)),
}


class TestRegistry:
    """Every SEG-Y file of the test data reads natively, as dascore's."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_parity(self, name):
        """Detection, scans, reads and rows equal dascore's, natively."""
        alike(fetch(name))

    def test_directory(self, tmp_path):
        """A directory of them, indexed and read by each library."""
        decoded, read = directory(tmp_path, [fetch(x) for x in REGISTRY])
        assert decoded >= len(REGISTRY) and read


class TestWritten:
    """Files dascore's writer and the trace library make read natively."""

    @pytest.mark.parametrize("version", VERSIONS)
    def test_writer(self, tmp_path, version):
        """Each revision dascore writes."""
        path = written(tmp_path / f"w{version}.sgy", version)
        alike(path)

    @pytest.mark.parametrize("case", sorted(MADE) + sorted(EDITED))
    def test_made(self, tmp_path, case):
        """Each layout the trace library makes, or an edit of one."""
        path = (MADE | EDITED)[case](tmp_path / f"{case}.sgy")
        alike(path)

    @pytest.mark.parametrize("case", sorted(DECLINED))
    def test_declined(self, tmp_path, case):
        """A file dascore refuses, or reads by rules left to it, is
        dascore's: its results and warnings, nothing decoded natively.
        """
        path = DECLINED[case](tmp_path / f"{case}.sgy")
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert decoded == 0
        both(lambda dc: dc.read(path))

    def test_directory(self, tmp_path):
        """A directory of written files, indexed and read by each library."""
        source = tmp_path / "source"
        source.mkdir()
        paths = [written(source / f"w{v}.sgy", v) for v in VERSIONS]
        paths += [MADE[c](source / f"{c}.sgy") for c in ("ibm_little", "int16")]
        decoded, read = directory(tmp_path, paths)
        assert decoded >= len(paths) and read


class TestFill:
    """Windows of the traces read as dascore's, natively."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_windows(self, name):
        """Within, at the ends, one trace, and empty."""
        path = fetch(name)
        cases = [
            {"time": (0, 5)},
            {"time": (3, 17), "channel": (2, 9)},
            {"channel": (0, 1)},
            {"time": (19, 20)},
            {"time": (4, 4)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select.get("time") == (4, 4)

    def test_spans(self, tmp_path):
        """A file the fill reads in slabs of rows on the pool, read whole,
        by spool rows, and in windows of a few samples of each trace.
        """
        data = np.random.default_rng(7).normal(size=(300, 8000)).astype(np.float32)
        path = made(tmp_path / "spans.sgy", data, endian="little")
        cases = [{}, {"time": (100, 140)}, {"time": (0, 7990), "channel": (5, 299)}]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read
        _, read = counted(lambda: both(lambda dc: list(dc.spool(path))))
        assert read


class TestWarnings:
    """The warnings of undated files: dascore's class and text, from the
    caller's line; and where they repeat and in what order they come in an
    update (docs/deviations.md).
    """

    @staticmethod
    def given(call, action):
        """The warnings `call` gives under the filter `action`: category,
        message, file and line, in order.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter(action)
            call()
        return [(w.category, str(w.message), w.filename, w.lineno) for w in caught]

    def test_where(self, tmp_path):
        """A scan and a read give dascore's warnings, from the caller's line."""
        path = _undated(0, 0)(tmp_path / "undated.sgy")

        def calls(dc):
            return lambda: (dc.scan(path), dc.read(path))

        expected = self.given(calls(dascore), "always")
        decoded, _ = counted(lambda: self.given(calls(dasrust), "always"))
        actual = self.given(calls(dasrust), "always")
        assert expected and decoded
        assert [w[:2] for w in actual] == [w[:2] for w in expected]
        assert {w[2] for w in actual} == {__file__}

    def test_snap_where(self):
        """A native read's snap warning comes from the first frame outside
        dascore and dasrust, as dascore's comes from the first outside dascore.
        """
        path = fetch("terra15_v5_test_file.hdf5")

        def calls(dc):
            return lambda: dc.read(path)

        expected = self.given(calls(dascore), "always")
        decoded, _ = counted(lambda: self.given(calls(dasrust), "always"))
        assert decoded and any("snap_coords" in w[1] for w in expected)
        assert self.given(calls(dasrust), "always") == expected

    def test_repeats(self, tmp_path):
        """Repeated scans and reads under the default filter give dascore's
        warnings, at least as often as dascore does.
        """
        path = _undated(0, 0)(tmp_path / "undated.sgy")

        def calls(dc):
            def run():
                for _ in range(3):
                    dc.scan(path)
                    dc.read(path)

            return run

        expected = self.given(calls(dascore), "default")
        decoded, _ = counted(lambda: self.given(calls(dasrust), "default"))
        actual = self.given(calls(dasrust), "default")
        assert decoded and {w[:2] for w in actual} == {w[:2] for w in expected}
        assert len(actual) >= len(expected) > 0

    def test_update_order(self, tmp_path):
        """A directory of an undated file dascore reads (its traces stating
        another sample count) before one read natively: the same warnings,
        the native file's first.
        """
        folder = tmp_path / "mixed"
        folder.mkdir()
        undated = {TF.YearDataRecorded: 99, TF.DayOfYear: 63}
        counts = {i: {TF.TRACE_SAMPLE_COUNT: 49, **undated} for i in range(6)}
        made(folder / "a.sgy", FLOATS, headers=counts)
        _undated(0, 0)(folder / "b.sgy")

        def update(dc):
            index = tmp_path / f"{dc.__name__}.db"
            return lambda: dc.spool(folder, index=index).update(progress=None)

        expected = [x[:2] for x in self.given(update(dascore), "always")]
        actual = [x[:2] for x in self.given(update(dasrust), "always")]
        assert sorted(map(str, actual)) == sorted(map(str, expected))
        # dascore walks in the directory's listing order, which varies by
        # filesystem; the native file's warning is the one naming its date.
        native = [x for x in expected if "(year 0, day 0)" in x[1]]
        assert len(expected) == 3 and native == actual[:1]


def _binary(path, **fields):
    """A written file with binary header fields set, big-endian."""
    at = {"samples": 20, "interval": 16, "code": 24, "traces": 12, "fixed": 302}
    edits = [(3200 + at[k], struct.pack(">h", v)) for k, v in fields.items()]
    return _edit_bytes(made(path, FLOATS), edits)


class TestDetection:
    """SEG-Y detection, as dascore's, natively under the format's
    extensions.
    """

    @pytest.mark.parametrize("ext", [".sgy", ".segy", "", ".dat", ".h5"])
    def test_extensions(self, tmp_path, ext):
        """The answer is dascore's under every extension."""
        path = tmp_path / f"x{ext}"
        path.symlink_to(fetch(REGISTRY[1]))
        both(lambda dc: dc.get_format(path))
        if ext in (".sgy", ".segy"):
            assert _engine.native_format(path) == ("segy", "2.1")

    @pytest.mark.parametrize(
        "fields",
        [
            {"samples": 0},
            {"interval": -1},
            {"code": 0},
            {"code": 17},
            {"traces": -1},
            {"fixed": 2},
        ],
    )
    def test_binary_headers(self, tmp_path, fields):
        """A binary header the detector refuses in either byte order."""
        path = _binary(tmp_path / "x.sgy", **fields)
        both(lambda dc: dc.get_format(path))

    @pytest.mark.parametrize("revision", [(4, 0), (0, 1), (3, 0)])
    def test_revisions(self, tmp_path, revision):
        """Revisions past those read, and a little-endian word."""
        path = made(tmp_path / "x.sgy", FLOATS, endian="little", revision=revision)
        both(lambda dc: dc.get_format(path))

    def test_hdf5_signature(self, tmp_path):
        """A file opening with the HDF5 signature is not SEG-Y."""
        signature = [(0, b"\x89HDF\r\n\x1a\n")]
        path = _edit_bytes(made(tmp_path / "x.sgy", FLOATS), signature)
        both(lambda dc: dc.get_format(path))

    def test_short(self, tmp_path):
        """A file shorter than the headers is not SEG-Y."""
        path = tmp_path / "x.sgy"
        path.write_bytes(fetch(REGISTRY[1]).read_bytes()[:3500])
        both(lambda dc: dc.get_format(path))
