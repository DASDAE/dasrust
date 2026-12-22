"""
The native SAC kernel reads as dascore's reader does.

The test data hold no SAC file, so the files here are written: by obspy in
either byte order, and field by field for what obspy does not write
(version 7 footers, undefined reference times, codes and B, fields that
roll over, latin-1 text). Each goes through `get_format`, `scan`,
`scan_to_df`, `read` and spools, against dascore: native where the kernel
reads the file, dascore's results where it declines (spectral, unevenly
sampled and out-of-range files, which dascore refuses).
"""

import numpy as np
import obspy
import pytest
from dascore.io.core import FiberIO

import dasrust
from boundary import assert_same, both, run
from dasrust import _engine
from parity import alike, counted, directory

UNDEFINED = -12345
# Where the header keeps the fields written here: 70 floats, 40 ints, then
# 24 strings of 8 bytes.
FLOAT_AT = {"delta": 0, "b": 5}
INT_AT = {
    "nzyear": 0,
    "nzjday": 1,
    "nzhour": 2,
    "nzmin": 3,
    "nzsec": 4,
    "nzmsec": 5,
    "nvhdr": 6,
    "npts": 9,
    "iftype": 15,
    "leven": 35,
}
TEXT_AT = {"kstnm": 0, "khole": 3, "kcmpnm": 20, "knetwk": 21}
STATED = {
    "delta": 0.02,
    "b": 0.0,
    "nzyear": 2023,
    "nzjday": 200,
    "nzhour": 13,
    "nzmin": 14,
    "nzsec": 15,
    "nzmsec": 160,
    "iftype": 1,
    "leven": 1,
    "knetwk": b"NT",
    "kstnm": b"ABC",
    "khole": b"10",
    "kcmpnm": b"HSF",
}


def write(path, samples=40, order="<", version=6, footer=None, sections=1, **given):
    """A SAC binary file of `samples` (a count or the values), every header
    field undefined but those stated or given (None leaves one undefined).
    """
    data = np.arange(samples) if np.isscalar(samples) else np.asarray(samples)
    fields = {**STATED, "nvhdr": version, "npts": len(data), **given}
    floats = np.full(70, UNDEFINED, f"{order}f4")
    ints = np.full(40, UNDEFINED, f"{order}i4")
    texts = np.full(24, b"-12345", "S8")
    for name, value in fields.items():
        if value is None:
            continue
        if name in FLOAT_AT:
            floats[FLOAT_AT[name]] = value
        elif name in INT_AT:
            ints[INT_AT[name]] = value
        else:
            texts[TEXT_AT[name]] = value
    body = np.tile(data.astype(f"{order}f4"), sections).tobytes()
    tail = b""
    if version == 7:
        doubles = np.full(22, UNDEFINED, f"{order}f8")
        doubles[:2] = footer if footer is not None else (fields["delta"], fields["b"])
        tail = doubles.tobytes()
    raw = floats.tobytes() + ints.tobytes() + texts.astype("S8").tobytes()
    path.write_bytes(raw + body + tail)
    return path


def obspy_written(path, order):
    """A SAC file obspy writes of a trace."""
    trace = obspy.Trace(
        np.sin(np.arange(300, dtype="float32") / 7),
        header={
            "network": "XX",
            "station": "STA",
            "location": "00",
            "channel": "HHZ",
            "sampling_rate": 250.0,
            "starttime": obspy.UTCDateTime(2024, 2, 3, 4, 5, 6, 789000),
        },
    )
    trace.write(str(path), format="SAC", byteorder=order)
    return path


# Files the kernel reads: each a way to write one.
WRITTEN = {
    "obspy_little": lambda p: obspy_written(p, "<"),
    "obspy_big": lambda p: obspy_written(p, ">"),
    "v7_little": lambda p: write(p, version=7, footer=(1 / 3, 0.25)),
    "v7_big": lambda p: write(p, order=">", version=7, footer=(1 / 3, -1.5)),
    "big": lambda p: write(p, order=">"),
    "relative": lambda p: write(p, nzyear=None),
    "no_begin": lambda p: write(p, b=None),
    "begin_eighth": lambda p: write(p, b=0.125),
    "begin_decimal": lambda p: write(p, b=1.1),
    "delta_milli": lambda p: write(p, delta=0.001),
    "delta_third": lambda p: write(p, delta=np.float32(1 / 3)),
    "rollover": lambda p: write(p, nzjday=400, nzsec=75, nzmsec=1500),
    "blank_codes": lambda p: write(p, knetwk=None, kstnm=None, khole=None, kcmpnm=None),
    "two_letter_channel": lambda p: write(p, kcmpnm=b"HZ"),
    "padded_text": lambda p: write(p, knetwk=b" XX\x00tail", kstnm=b"\xc9T\xa0 "),
    "no_samples": lambda p: write(p, samples=0),
}

# Files dascore's reader refuses, or that are not SAC at all: declined.
DECLINED = {
    "spectral": lambda p: write(p, iftype=2, sections=2),
    "amplitude_phase": lambda p: write(p, iftype=3, sections=2),
    "uneven": lambda p: write(p, leven=0, sections=2),
    "footer_delta_zero": lambda p: write(p, version=7, footer=(0.0, 0.0)),
    "start_out_of_range": lambda p: write(p, nzyear=3000),
    "begin_nan": lambda p: write(p, b=np.nan),
}


class TestWritten:
    """SAC files read natively, as dascore's reader reads them."""

    @pytest.mark.parametrize("case", sorted(WRITTEN))
    def test_parity(self, tmp_path, case):
        """Detection, scans, reads and rows equal dascore's, natively."""
        path = WRITTEN[case](tmp_path / f"{case}.sac")
        assert _engine.native_format(path) == dasrust.get_format(path)
        alike(path)

    @pytest.mark.parametrize("case", sorted(DECLINED))
    def test_declined(self, tmp_path, case):
        """A file dascore refuses is left to dascore: its errors and
        warnings, nothing decoded natively.
        """
        path = DECLINED[case](tmp_path / f"{case}.sac")
        # each is a SAC header, claimed natively; its reading is refused
        assert _engine.native_format(path) == tuple(dasrust.get_format(path))
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert decoded == 0
        both(lambda dc: dc.read(path))

    def test_directory(self, tmp_path):
        """A directory of them, indexed and read by each library."""
        made = tmp_path / "made"
        made.mkdir()
        paths = [WRITTEN[c](made / f"{c}.sac") for c in sorted(WRITTEN)]
        decoded, read = directory(tmp_path, paths)
        assert decoded >= len(paths) and read


class TestFill:
    """Windows of the trace read as dascore's, natively."""

    @pytest.mark.parametrize("order", "<>")
    def test_windows(self, tmp_path, order):
        """Within, at the ends, empty, and of no channel."""
        path = write(tmp_path / "w.sac", samples=np.linspace(-3, 3, 97), order=order)
        cases = [
            {"time": (0, 5)},
            {"time": (40, 97)},
            {"time": (96, 97), "seed_id": (0, 1)},
            {"time": (10, 10)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select["time"][0] == select["time"][1]


class TestDetection:
    """SAC detection, as dascore's, natively under the format's extension."""

    @pytest.mark.parametrize("version", [6, 7])
    def test_extensions(self, tmp_path, version):
        """Native under .sac; dascore's answer under the others."""
        for ext in (".sac", "", ".SAC", ".h5"):
            path = write(tmp_path / f"x{ext}", version=version)
            both(lambda dc, p=path: dc.get_format(p))
            if ext == ".sac":
                assert _engine.native_format(path) == ("SAC", str(version))

    @pytest.mark.parametrize(
        "edit",
        [
            {"nvhdr": 8},
            {"delta": 0.0},
            {"delta": -0.01},
            {"delta": np.inf},
            {"npts": 41},
            {"npts": -1},
        ],
    )
    def test_not_sac(self, tmp_path, edit):
        """A header SAC's detector refuses is unknown, as dascore says."""
        path = write(tmp_path / "x.sac", **edit)
        both(lambda dc: dc.get_format(path))

    def test_short(self, tmp_path):
        """A file shorter than a header is not SAC."""
        path = tmp_path / "x.sac"
        path.write_bytes(write(tmp_path / "y.sac").read_bytes()[:600])
        both(lambda dc: dc.get_format(path))


class TestBuiltin:
    """The SAC readers are the engine's whatever replaces their methods; with
    native readers off, dascore's.
    """

    @pytest.mark.parametrize("version", ["6", "7"])
    def test_replaced_not_followed(self, tmp_path, monkeypatch, version):
        """Methods replaced on a reader's class are not run."""
        path = write(tmp_path / "x.sac", version=int(version))
        expected = run(lambda: list(dasrust.read(path)))
        cls = type(FiberIO.manager.get_fiberio(format="SAC", version=version))

        def replaced(self, *args, **kwargs):
            raise AssertionError("a replaced method ran")

        for method in ("get_metadata", "read_array"):
            monkeypatch.setattr(cls, method, replaced)
        found = []
        decoded, read = counted(
            lambda: found.append(run(lambda: list(dasrust.read(path))))
        )
        assert_same(expected, found[0])
        assert decoded and read

    def test_switch(self, tmp_path):
        """With native readers off nothing is read natively."""
        path = write(tmp_path / "x.sac")
        with dasrust.native_readers(False):
            decoded, read = counted(
                lambda: [
                    dasrust.read(path),
                    dasrust.scan(path),
                    dasrust.spool(path)[0].data,
                ]
            )
        assert (decoded, read) == (0, 0)
