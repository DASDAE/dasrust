"""
The native kernel of DASCore's Arrow patch format reads as dascore does.

dascore writes the patches here, each as an Arrow file or a stream, and
pyarrow makes of them what its writer never does: other batches, documents
and fields, and files cut short. Each goes through `get_format`, `scan`,
`read` and spools, against dascore: natively where the kernel reads the
file, with dascore's results where it declines.
"""

import json
import struct
import sys
from dataclasses import replace
from functools import partial
from itertools import cycle, pairwise

import dascore as dc
import numpy as np
import pyarrow as pa
import pytest
from dascore.core.coords import concat_coords, get_coord
from dascore.exceptions import (
    MissingOptionalDependencyError,
    UnknownFiberFormatError,
)
from dascore.units import get_quantity
from dascore.utils.downloader import fetch

import dasrust
from boundary import assert_same, both, run
from dasrust import _engine
from parity import NATIVE_FILES, alike, claimed, counted, directory, reads

KEY = b"dascore:patch"
T0 = np.datetime64("2024-02-03T04:05:06.789", "ns")
MS = np.timedelta64(1, "ms")
TIME = get_coord(start=T0, step=(1, 1024), shape=40, units="s")
RNG = np.random.default_rng(0)


def patch_of(data=None, distance=None, attrs=None, **coords):
    """A patch of 40 times by the labels of `distance`."""
    distance = np.arange(5.0) if distance is None else distance
    shape = (len(TIME), len(distance))
    if data is None:
        data = np.arange(np.prod(shape), dtype="f4").reshape(shape)
    coords = {"time": TIME, "distance": distance, **coords}
    return dc.Patch(data=data, coords=coords, dims=("time", "distance"), attrs=attrs)


def written(patch, path, **options):
    """The patch as dascore writes it."""
    dc.write(patch, path, "DASARROW", **options)
    return path


def parts(patch, tmp_path):
    """The document and the values dascore writes of a patch."""
    path = written(patch, tmp_path / "parts.arrow")
    with pa.ipc.open_file(path) as reader:
        table = reader.read_all()
    return json.loads(table.schema.metadata[KEY]), table["data"].combine_chunks()


def made(path, doc, values, cuts=(), fields=None, **options):
    """An Arrow file, or a stream (`.arrows`), of a document and the values
    in batches ending at `cuts`.
    """
    text = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    fields = fields or [pa.field("data", values.type, nullable=False)]
    schema = pa.schema(fields, metadata={KEY: text})
    new = pa.ipc.new_stream if path.suffix == ".arrows" else pa.ipc.new_file
    with new(path, schema, options=pa.ipc.IpcWriteOptions(**options)) as writer:
        for first, last in pairwise((0, *cuts, len(values))):
            columns = [values[first:last]] * len(fields)
            writer.write_batch(pa.record_batch(columns, schema=schema))
    return path


# Coordinates of each kind, as a dimension's.
COORDS = {
    "exact": get_coord(start=T0, step=(1, 1024), shape=400),
    "strided": get_coord(start=T0, step=(1, 1024), shape=400)[1::3],
    "reversed": get_coord(start=T0, step=3 * MS, shape=40)[::-1],
    "integers": get_coord(start=0, stop=10, step=1, units="m"),
    "small_integers": get_coord(data=np.arange(5, dtype="u1")),
    "float": get_coord(start=0.0, stop=1.0, step=0.1, units="m"),
    "float_strided": get_coord(start=0.0, stop=1.0, step=0.1)[1::3],
    "float32": get_coord(
        start=np.float32(0.1), stop=np.float32(2.0), step=np.float32(0.1)
    )[2::5],
    "float_mixed": get_coord(start=np.float32(9.512447), step=0.7613785, shape=72),
    "jittered": get_coord(data=np.array([0.0, 1.1, 1.95, 3.02]), step=1.0),
    "gapped": concat_coords(
        get_coord(start=0, stop=10, step=1), get_coord(start=15, stop=25, step=1)
    ),
    "unsorted": get_coord(data=np.array([3, 1, 7, 2])),
    "missing": get_coord(data=np.array([0.0, np.nan, 7.0])),
    "largest": get_coord(data=np.array([2**63, 2**63 + 5, 2**64 - 1], "u8")),
    "microseconds": get_coord(
        data=T0.astype("M8[us]") + np.array([0, 976, 1953], "m8[us]")
    ),
    "seconds": get_coord(
        start=np.datetime64("2020-01-01", "s"), step=np.timedelta64(3, "s"), shape=5
    ),
    "unit_multiple": get_coord(data=np.arange(4).astype("M8[10ms]")),
    "durations": get_coord(data=np.array([0, 5, 9], "m8[ms]"), units="ms"),
    "not_a_time": get_coord(data=np.array([T0, np.datetime64("NaT"), T0 + MS])),
    "text": get_coord(data=np.array(["a", "bcd", "é😀"])),
    "flags": get_coord(data=np.arange(4) % 2 == 0),
    "byte_swapped": get_coord(data=np.array([0, 5, 7, 20], ">f8")),
    "blank": get_coord(shape=(4,)),
    "blank_start": get_coord(shape=(4,), start=T0, units="s"),
    "blank_stop": get_coord(shape=(4,), stop=9.0),
    "blank_step": get_coord(shape=(4,), step=5 * MS, units="s"),
    "one": get_coord(data=np.array([2.5])),
    "none": get_coord(data=np.array([], "f8")),
}
# Coordinates of two dimensions, of none, and beside a dimension.
BESIDE = {
    "square": (("time", "distance"), RNG.random((40, 5))),
    "depth": ((), 42.0),
    "name": ((), "abc"),
    "names": ("distance", np.array(["a", "b", "cd", "", "e"])),
    "pick": ("distance", get_coord(data=T0 + np.arange(5) ** 2 * MS)),
}
DTYPES = "b1 i1 i2 i4 i8 u1 u2 u4 u8 f4 f8 M8[s] M8[ms] M8[us] M8[ns] m8[ms] m8[ns]"
# Attrs of each kind JSON holds, and of those it does not.
ATTRS = {
    "tag": "é😀",
    "shot": np.datetime64("2024-01-01T00:00:01.5", "ns"),
    "length": np.timedelta64(5, "ns"),
    "gain": 0.1,
    "whole": 1e22,
    "count": 2**60,
    "on": False,
    "missing": float("nan"),
    "endless": -np.inf,
    "nothing": None,
    "history": ["one", "two"],
}
MORE_ATTRS = {
    "data_units": "m/s",
    "speed": get_quantity("5 m/s"),
    "unit": get_quantity("m/s").units,
    "seconds": np.timedelta64(5, "s"),
    "finer": np.timedelta64(1500, "ps"),
    "single": np.float32(0.1),
    "small": np.int16(-3),
    "flag": np.bool_(True),
    "largest": 2**64 - 1,
}


def _data(dtype):
    """Values of a dtype with every bit in use, NaN, inf and NaT among them."""
    raw = RNG.integers(0, 2**8, (40, 5, 8), dtype="u1")
    return raw[..., 0] > 99 if dtype == "b1" else raw.view(dtype)[..., 0]


PATCHES = {
    **{f"along_{name}": patch_of(distance=coord) for name, coord in COORDS.items()},
    **{f"of_{dtype}": patch_of(_data(dtype)) for dtype in DTYPES.split()},
    "beside": patch_of().update_coords(**BESIDE),
    "attrs": patch_of(attrs=ATTRS),
    "more_attrs": patch_of(attrs=ATTRS | MORE_ATTRS),
    "no_samples": patch_of().select(time=(0, 0), samples=True),
}
# What a writer may do, each patch written with the next.
LAYOUTS = cycle(
    [
        {},
        {"stream": True},
        {"compression": "zstd"},
        {"stream": True, "compression": "lz4"},
    ]
)
# Files the kernel reads: each a way to write one.
WRITTEN = {
    name: partial(written, patch, **next(LAYOUTS)) for name, patch in PATCHES.items()
}


def declined(path):
    """The file is dascore's to judge: nothing of it is decoded natively."""
    decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
    assert not decoded
    both(lambda dc: dc.get_format(path))
    both(lambda dc: dc.read(path))


class TestWritten:
    """What dascore writes reads natively, as its own reader reads it."""

    @pytest.mark.parametrize("case", sorted(WRITTEN))
    def test_parity(self, tmp_path, case):
        """Detection, scans, reads and rows equal dascore's, natively."""
        path = WRITTEN[case](tmp_path / "x.arrow")
        assert _engine.native_format(path) == ("DASARROW", "1")
        alike(path)

    @pytest.mark.parametrize("name", NATIVE_FILES)
    def test_registry(self, tmp_path, name):
        """A patch of each native format, with its reader's class of attrs."""
        patch = dc.read(fetch(name))[0]
        dims = {d: (int(n > 1), 60) for d, n in zip(patch.dims, patch.shape)}
        patch = patch.select(samples=True, **dims)
        alike(written(patch, tmp_path / "x.arrow"))

    def test_blank_rate(self, tmp_path):
        """A blank dimension stepped by a fraction is left to dascore."""
        patch = patch_of(distance=get_coord(shape=(4,), step=(1, 40)))
        declined(written(patch, tmp_path / "x.arrow"))

    @pytest.mark.parametrize("name", ["exact", "jittered", "gapped", "missing", "text"])
    def test_snapped(self, tmp_path, name):
        """Labels put on a grid where a snap asked for finds one, else kept
        with dascore's warning, which here says what file they are of.
        """
        path = written(patch_of(distance=COORDS[name]), tmp_path / "x.arrow")

        def stated(snap):
            out = run(dc.read, path, snap=snap)
            named = [(w, t.replace("a file:", f"{path}:")) for w, t in out.warnings]
            return replace(out, warnings=tuple(named))

        def read(snap):
            assert_same(
                stated(snap), run(dasrust.read, path, snap=snap), lambda: stated(snap)
            )

        for snap in (True, ("distance",), ("time",)):
            assert counted(lambda s=snap: read(s))[0]

    def test_half_floats(self, tmp_path):
        """Half floats, which the engine reads and computes nothing with."""
        data = np.arange(200, dtype="f2").reshape(40, 5) / 7
        alike(written(patch_of(data), tmp_path / "x.arrow"), native=False)

    def test_directory(self, tmp_path):
        """A directory of files, indexed and read by each library."""
        (tmp_path / "made").mkdir()
        paths = [
            write(tmp_path / "made" / f"{case.replace('[', '_')}.arrow")
            for case, write in sorted(WRITTEN.items())
        ]
        decoded, read = directory(tmp_path, paths)
        assert decoded >= len(paths) and read

    def test_needs_no_pyarrow(self, tmp_path, monkeypatch):
        """Read where pyarrow is not installed, which dascore's reader needs."""
        path = written(patch_of(), tmp_path / "x.arrow")
        expected = dc.read(path)[0].data
        monkeypatch.setitem(sys.modules, "pyarrow", None)
        with pytest.raises(MissingOptionalDependencyError):
            dc.read(path)
        assert np.array_equal(dasrust.read(path)[0].data, expected)


class TestBatches:
    """Values in batches dascore's writer does not make."""

    @pytest.mark.parametrize("suffix", [".arrow", ".arrows"])
    @pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
    @pytest.mark.parametrize("dtype", ["f4", "?"])
    def test_cuts(self, tmp_path, dtype, compression, suffix):
        """Batches ending inside rows, empty ones, and of a few values."""
        data = RNG.integers(-1, 2, (40, 5))
        doc, values = parts(patch_of(data.astype(dtype)), tmp_path)
        for n, cuts in enumerate([(0,), (3, 3, 12, 13, 57), (*range(7, 200, 7), 200)]):
            path = tmp_path / f"{n}{suffix}"
            alike(made(path, doc, values, cuts, compression=compression))

    @pytest.mark.parametrize("compression", ["zstd", "lz4"])
    def test_stored_as_it_is(self, tmp_path, compression):
        """A batch of a compressed file that says its values are not."""
        data = RNG.integers(-(2**63), 2**63 - 1, (40, 5))
        doc, values = parts(patch_of(data), tmp_path)
        path = made(tmp_path / "x.arrow", doc, values, compression=compression)
        raw, frame = path.read_bytes(), pa.compress(data, compression, asbytes=True)
        length, stored = (struct.pack("<q", n + 8) for n in (len(frame), data.nbytes))
        size = struct.pack("<q", data.nbytes)
        for old, new in [
            (length, stored),
            (size + frame, b"\xff" * 8 + data.tobytes().ljust(len(frame), b"\0")),
        ]:
            assert raw.count(old) == 1
            raw = raw.replace(old, new)
        path.write_bytes(raw)
        alike(path)

    def test_windows_decode_what_they_reach(self, tmp_path):
        """A window of a compressed file reads past a damaged batch it does
        not reach, for which dascore refuses the file.
        """
        data = RNG.random((40, 5))
        doc, values = parts(patch_of(data), tmp_path)
        path = made(tmp_path / "x.arrow", doc, values, (100,), compression="zstd")
        raw = bytearray(path.read_bytes())
        frame = b"\x28\xb5\x2f\xfd"
        second = raw.index(frame, raw.index(frame) + 4)
        raw[second + 4 : second + 90] = bytes(86)
        path.write_bytes(bytes(raw))
        window = {"time": (0, 20), "samples": True}
        assert np.array_equal(dasrust.read(path, **window)[0].data, data[:20])
        assert run(lambda: dc.read(path, **window)[0].data).error is not None
        both(lambda dc: dc.read(path)[0].data)


def _doc(**edits):
    """An edit of the document, `...` leaving a name out."""

    def edit(doc):
        return {n: v for n, v in (doc | edits).items() if v is not ...}

    return edit


def _coord(**edits):
    """An edit of the document's distances."""

    def edit(doc):
        doc["coords"]["distance"] |= edits
        return doc

    return edit


def _labels(dtype, values):
    """An edit of the document's distances into labels."""
    return _coord(runs=[{"$array": [dtype, values]}])


# Documents dascore reads and those it refuses, by the edit that makes them.
DOCUMENTS = {
    "format": _doc(format="other.patch"),
    "no_format": _doc(format=...),
    "version_2": _doc(version="2"),
    "version_1_3": _doc(version="1.3"),
    "version_whole": _doc(version=1),
    "unknown_name": _doc(extra=[1]),
    "no_dims": _doc(dims=[]),
    "dims_repeat": _doc(dims=["time", "time"]),
    "dim_unnamed": _doc(dims=["time", ""]),
    "dims_text": _doc(dims="time"),
    "shape_short": _doc(shape=[200]),
    "shape_float": _doc(shape=[40.0, 5]),
    "shape_flag": _doc(shape=[True, 200]),
    "shape_negative": _doc(shape=[-40, -5]),
    "shape_other": _doc(shape=[5, 40]),
    "shape_huge": _doc(shape=[2**62, 2**62]),
    "dtype": _doc(dtype="<f8"),
    "dtype_named": _doc(dtype="float32"),
    "no_dtype": _doc(dtype=...),
    "no_coords": _doc(coords=...),
    "no_attrs": _doc(attrs=...),
    "attr_object": _doc(attrs={"a": {"b": 1, "c": 2}}),
    "attr_array": _doc(attrs={"a": {"$array": ["<f8", [1.5]]}}),
    "attr_list": _doc(attrs={"a": [1.5]}),
    "attr_past_64_bits": _doc(attrs={"a": 2**64}),
    "class_unknown": _doc(attrs_class="NoSuchAttrs"),
    "class_missing": _doc(attrs_class=...),
    "coord_dims": _coord(dims=["time"]),
    "coord_units": _coord(units="no unit"),
    "coord_dtype": _coord(dtype="<f4"),
    "coord_step": _coord(step={"$scalar": ["<f8", 2.0]}),
    "coord_no_runs": _coord(runs=[]),
    "coord_run_unknown": _coord(runs=[{"origin": 0}]),
    "labels": _labels("<f8", [0.0, 1.0, 5.0, 3.0, 4.0]),
    "labels_whole": _labels("<f8", [0, 1, 5, 3, 4]),
    "labels_few": _labels("<f8", [0.0, 1.0]),
    "labels_ragged": _labels("<f8", [[0.0, 1.0], [2.0]]),
    "labels_text": _labels("<f8", ["a"] * 5),
    "labels_object": _labels("|O", [0, 1, 2, 3, 4]),
    "labels_past_dtype": _labels("|u1", [0, 1, 2, 3, 256]),
}


class TestMalformed:
    """Files dascore refuses are refused as it refuses them."""

    @pytest.mark.parametrize("name", sorted(DOCUMENTS))
    def test_documents(self, tmp_path, name):
        """A document edited: read as dascore reads it, or refused."""
        doc, values = parts(patch_of(), tmp_path)
        path = made(tmp_path / "x.arrow", DOCUMENTS[name](doc), values)
        for call in ("get_format", "scan", "read"):
            both(lambda dc, name=call: getattr(dc, name)(path))

    @pytest.mark.parametrize("text", [b"", b"{", b"[]", b"3", b"\xff", b'{"a": NaN}'])
    def test_not_a_document(self, tmp_path, text):
        """Metadata that is no document."""
        _, values = parts(patch_of(), tmp_path)
        declined(made(tmp_path / "x.arrow", text, values))

    def test_fields(self, tmp_path):
        """Columns other than one of the values, holding no nulls."""
        doc, values = parts(patch_of(), tmp_path)
        field = pa.field("data", pa.float32(), nullable=False)
        cases = [
            [pa.field("values", pa.float32(), nullable=False)],
            [pa.field("data", pa.float32())],
            [field.with_metadata({"a": "b"})],
            [field, pa.field("more", pa.float32(), nullable=False)],
        ]
        for n, fields in enumerate(cases):
            declined(made(tmp_path / f"{n}.arrow", doc, values, fields=fields))

    @pytest.mark.parametrize(
        "kind",
        [pa.timestamp("ns", "UTC"), pa.string(), pa.decimal128(9), pa.date64()],
        ids=str,
    )
    def test_types(self, tmp_path, kind):
        """A column of a type no patch has."""
        doc, _ = parts(patch_of(), tmp_path)
        values = pa.array([None] * 200, kind)
        declined(made(tmp_path / "x.arrow", doc | {"dtype": "<M8[ns]"}, values))

    def test_values(self, tmp_path):
        """Nulls, and more or fewer values than the shape holds: a scan reads
        none of them, a read is refused.
        """
        doc, values = parts(patch_of(), tmp_path)
        nulls = pa.array([None, *range(199)], pa.float32())
        for n, bad in enumerate([nulls, values[:199], pa.concat_arrays([values] * 2)]):
            path = made(tmp_path / f"{n}.arrow", doc, bad, (100,))
            both(lambda dc, p=path: dc.scan(p))
            both(lambda dc, p=path: dc.read(p)[0].data)

    @pytest.mark.parametrize("suffix", [".arrow", ".arrows"])
    def test_cut_short(self, tmp_path, suffix):
        """A file cut anywhere."""
        doc, values = parts(patch_of(), tmp_path)
        whole = made(tmp_path / f"whole{suffix}", doc, values, (80,)).read_bytes()
        path = tmp_path / f"x{suffix}"
        for end in (0, 4, 8, 9, 200, *range(400, len(whole) - 1, 97), len(whole) - 1):
            path.write_bytes(whole[:end])
            both(lambda dc: dc.get_format(path))
            both(lambda dc: [p.data for p in dc.read(path)])


class TestDetection:
    """An Arrow patch is told natively, whatever its file is called."""

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("name", ["x.arrow", "x.arrows", "x.ARROW", "x", "x.dat"])
    def test_names(self, tmp_path, name, stream):
        """Under the format's extensions, others and none."""
        path = written(patch_of(), tmp_path / name, stream=stream)
        both(lambda dc: dc.get_format(path))
        if path.suffix in (".arrow", ".arrows"):
            assert _engine.native_format(path) == ("DASARROW", "1")

    @pytest.mark.parametrize("suffix", [".arrow", ".arrows"])
    def test_other_tables(self, tmp_path, suffix):
        """An Arrow table that is no patch is not claimed."""
        table = pa.table({"data": np.arange(4.0), "kind": ["a", "b", "a", "c"]})
        table = table.set_column(1, "kind", table["kind"].dictionary_encode())
        path = tmp_path / f"x{suffix}"
        new = pa.ipc.new_stream if suffix == ".arrows" else pa.ipc.new_file
        with new(path, table.schema) as writer:
            writer.write_table(table)
        assert _engine.native_format(path, "DASARROW") == "unknown"
        both(lambda dc: dc.get_format(path))
        both(lambda dc: dc.read(path))

    @pytest.mark.parametrize("name", ["x.arrow", "x.feather", "x"])
    def test_tables_need_no_pyarrow(self, tmp_path, monkeypatch, name):
        """A Feather file is of no format, which dasrust tells without
        pyarrow, where dascore takes it for a patch.
        """
        path, table = tmp_path / name, pa.table({"data": np.arange(4.0)})
        with pa.ipc.new_file(path, table.schema) as writer:
            writer.write_table(table)
        assert claimed(path, "DASARROW") == []
        monkeypatch.setitem(sys.modules, "pyarrow", None)
        assert dc.get_format(path) == ("DASARROW", "1")
        with pytest.raises(UnknownFiberFormatError):
            dasrust.get_format(path)

    def test_native_readers_off(self, tmp_path):
        """With native readers off dascore's reader reads the file."""
        path = written(patch_of(), tmp_path / "x.arrow")
        with dasrust.native_readers(False):
            for read in reads(path):
                assert counted(lambda r=read: both(r)) == (0, 0)
