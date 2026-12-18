"""
Corners of the readers: format detection, HDF5 storage layouts and
edited files of each native format, each compared with dascore at the pin.
"""

import shutil
from fractions import Fraction

import dascore
import h5py
import numpy as np
import pytest

import dasrust
from boundary import both
from dasrust import _engine
from h5edits import del_attr, edited, replace, set_attr
from parity import counted

STR = h5py.string_dtype()
F16 = np.float16(1)
PUNIU = ("PUNIU", "1")


def _made(root, builds, **kwargs):
    """Each build's file, written once into `root` by name."""
    out = {}
    for name, build in builds.items():
        path = root / f"{name}.h5"
        with h5py.File(path, "w", **kwargs) as h5:
            build(h5)
        out[name] = path
    return out


def _dataset(h5, name="x"):
    """A small dataset no format claims."""
    h5.create_dataset(name, data=np.zeros(2))


def _puniu(version=1, fmt="differential", shape=(4, 3), drop=None, group=False):
    """A PUNIU dataset whose version, format, shape or one attr is edited."""

    def build(h5):
        if group:
            node = h5.create_group("default")
            _dataset(node)
        else:
            node = h5.create_dataset("default", data=np.zeros(shape, "f4"))
        attrs = dict(
            version=version,
            format=fmt,
            row_major_order=1,
            column_major_order=0,
            channel_count=3,
            start_channel=0,
            end_channel=2,
            step=1,
            sampling_rate=100.0,
            epoch=1600000000,
            ns=0,
            spatial_sampling_rate=1.0,
            spatial_resolution=1.0,
        )
        for key, value in attrs.items():
            if key != drop:
                node.attrs[key] = value

    return build


def _asdf(fmt="ASDF", version="1.0.3"):
    def build(h5):
        h5.attrs["file_format"] = fmt
        if version is not None:
            h5.attrs["file_format_version"] = version
        h5.create_group("Waveforms")
        _dataset(h5)

    return build


def _dashdf5(conventions, groups=True):
    def build(h5):
        h5.attrs["Conventions"] = conventions
        for name in ("channel", "das", "t", "trace", "x", "y", "z") if groups else ():
            h5.create_group(name)
        _dataset(h5, "data")

    return build


def _dasvader(*fields):
    def build(h5):
        h5.create_dataset("dDAS", data=np.zeros(2, [(f, "f8") for f in fields]))

    return build


def _gdr(raw="PRODML v2.2", meta_dataset=False):
    def build(h5):
        if meta_dataset:
            _dataset(h5, "DasMetadata")
        else:
            meta = h5.create_group("DasMetadata")
            meta.create_group("Interrogator/Acquisition")
            meta.attrs["MetadataStandard"] = "DAS-RCN v1.10"
            meta.attrs["RawDataStandard"] = raw
        _dataset(h5, "DasRawData/DasTimeArray")
        _dataset(h5, "DasRawData/RawData")

    return build


def _h5simple_format(fmt):
    def build(h5):
        _dataset(h5, "data")
        _dataset(h5, "time")
        h5.attrs["format"] = fmt

    return build


def _conventions(value):
    def build(h5):
        h5.attrs["Conventions"] = value
        _dataset(h5)

    return build


def _optodas(version):
    def build(h5):
        for name in ("acqSpec", "header", "cableSpec"):
            h5.create_group(name)
        _dataset(h5, "data")
        version(h5)

    return build


def _g1(value):
    def build(h5):
        for name in ("bsl_data", "distances", "end_times", "start_times"):
            _dataset(h5, name)
        _dataset(h5, "temperatures")
        for name in ("channel", "fiberFrom", "fiberTo", "mode"):
            h5.attrs[name] = 1
        h5.attrs["formatVersion"] = "1.0"
        h5.attrs["odd"] = value

    return build


def _t1(dataset):
    def build(h5):
        if dataset:
            _dataset(h5, "Data")
        else:
            _dataset(h5, "Data/Distance")

    return build


def _terra15(h5):
    """Terra15's attrs, its version bytes Python escapes in their repr."""
    for name in ("acoustic_bandwidth_end", "amplifier_incoming_current"):
        h5.attrs[name] = 1
    h5.attrs["file_start_computer_time"] = 1
    h5.attrs["file_version"] = np.bytes_(b"a\\b\tc\nd\re")
    _dataset(h5)


def _odd_attrs(h5):
    """An ASDF root holding attrs of types h5py maps otherwise: an int of
    three bytes, an enum, an empty dataspace and an array of bools.
    """
    tid = h5py.h5t.STD_I32LE.copy()
    tid.set_size(3)
    aid = h5py.h5a.create(h5.id, b"three", tid, h5py.h5s.create(h5py.h5s.SCALAR))
    aid.write(np.array(5, dtype="<i4"))
    enum = h5py.enum_dtype({"a": 0, "b": 1, "c": 2}, basetype="i1")
    h5.attrs.create("enum", 1, dtype=enum)
    h5.attrs["empty"] = h5py.Empty("f8")
    h5.attrs["flags"] = np.array([True, False])
    _asdf()(h5)


# A file of each layout, by name: (build, the engine's own answer), where
# None is a file the engine leaves dascore to judge.
DETECTED = {
    "puniu": (_puniu(), PUNIU),
    "puniu bool version": (_puniu(version=np.bool_(True)), PUNIU),
    "puniu float version": (_puniu(version=1.0), PUNIU),
    "puniu text version": (_puniu(version="1"), PUNIU),
    "puniu bytes version": (_puniu(version=np.bytes_(b"1")), PUNIU),
    "puniu one-element version": (_puniu(version=np.array([1])), PUNIU),
    "puniu undecodable version": (_puniu(version=np.bytes_(b"\xff")), "unknown"),
    "puniu version array": (_puniu(version=np.array([1, 2])), "unknown"),
    "puniu version texts": (
        _puniu(version=np.array(["1", "2"], dtype=STR)),
        "unknown",
    ),
    "puniu float16 version": (_puniu(version=F16), None),
    "puniu word version": (_puniu(version="abc"), None),
    "puniu dotted version": (_puniu(version="1.5.2"), "unknown"),
    "puniu version 2": (_puniu(version=2), "unknown"),
    "puniu bytes format": (_puniu(fmt=np.bytes_(b"differential")), PUNIU),
    "puniu undecodable format": (_puniu(fmt=np.bytes_(b"\xff")), "unknown"),
    "puniu float16 format": (_puniu(fmt=F16), None),
    "puniu number format": (_puniu(fmt=5), "unknown"),
    "puniu other format": (_puniu(fmt="other"), "unknown"),
    "puniu flat": (_puniu(shape=(4,)), "unknown"),
    "puniu group": (_puniu(group=True), "unknown"),
    "puniu attr missing": (_puniu(drop="ns"), "unknown"),
    "asdf": (_asdf(), ("ASDF", "1.0")),
    "asdf bytes": (_asdf(fmt=np.bytes_(b"ASDF")), ("ASDF", "1.0")),
    "asdf version 2": (_asdf(version="2.0"), "unknown"),
    "asdf no version": (_asdf(version=None), "unknown"),
    "dashdf5 fixed texts": (_dashdf5(np.array([b"CF-1.7", b"DAS-HDF5-1.0"])), None),
    "dashdf5 numbers": (_dashdf5(np.array([1, 2])), None),
    "dashdf5 float16": (_dashdf5(F16), None),
    "dashdf5 no groups": (
        _dashdf5(np.array(["CF-1.7", "DAS-HDF5-1.0"], dtype=STR), groups=False),
        None,
    ),
    "dasvader": (_dasvader("htime", "offset", "time", "data"), ("DASVader", "1")),
    "dasvader no data": (_dasvader("htime", "offset", "time"), "unknown"),
    "dasvader group": (lambda h5: _dataset(h5.create_group("dDAS")), "unknown"),
    "gdr float16 standard": (_gdr(raw=F16), None),
    "gdr metadata dataset": (_gdr(meta_dataset=True), "unknown"),
    "h5simple float16 format": (_h5simple_format(F16), None),
    "conventions bytes": (_conventions(np.bytes_(b"CF-1.8")), None),
    "conventions number": (_conventions(5), "unknown"),
    "conventions text": (_conventions("ABC"), "unknown"),
    "optodas version group": (
        _optodas(lambda h5: h5.create_group("fileVersion")),
        "unknown",
    ),
    "optodas float16 version": (
        _optodas(lambda h5: h5.create_dataset("fileVersion", data=F16)),
        None,
    ),
    "optodas unwritten version": (
        _optodas(lambda h5: h5.create_dataset("fileVersion", shape=(), dtype="S4")),
        "unknown",
    ),
    "g1 float16 attr": (_g1(F16), None),
    "terra15 bytes version": (_terra15, ("TERRA15", "b'a\\\\b\\tc\\nd\\re'")),
    "attrs of unread types": (_odd_attrs, ("ASDF", "1.0")),
    "t1 data dataset": (_t1(True), "unknown"),
    "t1 data short": (_t1(False), "unknown"),
}


@pytest.fixture(scope="module")
def detected(tmp_path_factory):
    """The files of DETECTED, written once."""
    root = tmp_path_factory.mktemp("detected")
    out = _made(root, {k: v[0] for k, v in DETECTED.items()})
    soft = root / "soft.h5"
    with h5py.File(soft, "w", libver="latest") as h5:
        _dataset(h5)
        h5["y"] = h5py.SoftLink("/x")
    out["soft link"] = soft
    return out


class TestDetection:
    """Near misses of formats the test data hold no file of."""

    @pytest.mark.parametrize("name", sorted(DETECTED))
    def test_answer(self, detected, name):
        """get_format answers as dascore's; the engine as stated."""
        path = detected[name]
        both(lambda dc: dc.get_format(path))
        native = _engine.native_format(path)
        expected = DETECTED[name][1]
        assert (tuple(native) if isinstance(native, list) else native) == expected

    def test_soft_link(self, detected):
        """A soft link in a group's compact links is dascore's to follow."""
        path = detected["soft link"]
        both(lambda dc: dc.get_format(path))
        assert _engine.native_format(path) is None


@pytest.fixture(scope="module")
def dasdae_base(tmp_path_factory):
    """A small DASDAE file of uneven distances, a 2-D and a text coordinate."""
    path = tmp_path_factory.mktemp("dasdae") / "base.h5"
    patch = dascore.get_example_patch().select(
        time=(0, 6), distance=(0, 4), samples=True
    )
    patch = patch.update_coords(
        distance=np.array([0.0, 1, 3, 7]),
        foo=(("distance", "time"), np.zeros((4, 6))),
        name=("distance", np.array(["a", "bb", "c", "d"])),
    )
    dascore.write(patch, path, "DASDAE")
    return path


def _group(h5):
    """The path of a DASDAE file's one patch group."""
    return f"waveforms/{next(iter(h5['waveforms']))}"


def _in_group(edit, where=""):
    """An edit of the patch group, or of a member of it."""
    return lambda h5: edit(f"{_group(h5)}{where}")(h5)


def _node(name):
    return f"/_coord_{name}"


def _drop(where):
    def edit(h5):
        del h5[where]

    return edit


def _scalar_patch(h5):
    """A patch group of no dims holding one scalar."""
    group = h5[_group(h5)]
    for key in [k for k in group.attrs if k.startswith("_cdims")]:
        del group.attrs[key]
    for key in list(group):
        del group[key]
    group.attrs["_dims"] = ""
    group.create_dataset("data", data=np.float64(1))


def _waveforms_dataset(h5):
    del h5["waveforms"]
    _dataset(h5, "waveforms")


def _attr(where, name, value):
    return _in_group(lambda p: set_attr(p, name, value), where)


def _no_attr(where, name):
    return _in_group(lambda p: del_attr(p, name), where)


def _replaced(where, value):
    return _in_group(lambda p: replace(p, value), where)


DIST, NAME, TIME = _node("distance"), _node("name"), _node("time")
# DASDAE edits: (edits, the kernel decodes it, a native fill reads it).
DASDAE_EDITS = {
    "separate as text": ([set_attr("/", "__attrs_coords_separate__", "yes")], 1, 1),
    "separate as bytes": (
        [set_attr("/", "__attrs_coords_separate__", np.bytes_(b"y"))],
        1,
        1,
    ),
    "separate as array": (
        [set_attr("/", "__attrs_coords_separate__", np.array([1, 2]))],
        0,
        0,
    ),
    "no dims": ([_no_attr("", "_dims")], 0, 0),
    "dims a number": ([_attr("", "_dims", 5)], 0, 0),
    "dim without coordinate": ([_attr("", "_dims", "distance,time,bar")], 0, 0),
    "cdims a number": ([_attr("", "_cdims_foo", 5)], 0, 0),
    "declared twice": ([_attr("", "_cdims_time_cdims_", "time")], 0, 1),
    "no waveforms": ([_drop("waveforms")], 0, 0),
    "waveforms a dataset": ([_waveforms_dataset], 0, 0),
    "another member": (
        [_in_group(lambda p: lambda h5: _dataset(h5, p), "/extra")],
        1,
        1,
    ),
    "no data": ([_in_group(_drop, "/data")], 0, 0),
    "scalar patch": ([_scalar_patch], 0, 1),
    "range start text": ([_attr(TIME, "start", "abc")], 0, 0),
    "range length fraction": ([_attr(TIME, "length", 2.5)], 0, 0),
    "range dtype unknown": ([_attr(TIME, "dtype", "foo")], 0, 0),
    "range dtype text": ([_attr(TIME, "dtype", "<U3")], 0, 0),
    "range without step": ([_no_attr(TIME, "step_numerator")], 0, 0),
    "range of a zero step": (
        [_no_attr(TIME, "step_numerator"), _attr(TIME, "step", 0)],
        1,
        1,
    ),
    "units a number": ([_attr(TIME, "units", 5)], 0, 1),
    "step not whole": (
        [_attr(DIST, "step", 1.5), _attr(DIST, "step_is_timedelta64", True)],
        0,
        0,
    ),
    "text with a step": (
        [
            _attr(NAME, "step", 1),
            _attr(NAME, "is_string", False),
            _no_attr(NAME, "object_type"),
        ],
        0,
        0,
    ),
    "float32 times with a step": (
        [
            _replaced(DIST, np.array([0, 1, 2, 3], "f4")),
            _attr(DIST, "step", 1),
            _attr(DIST, "is_datetime64", True),
            _no_attr(DIST, "object_type"),
        ],
        0,
        0,
    ),
    "float32 times": (
        [
            _replaced(DIST, np.array([0, 1, 3, 7], "f4")),
            _attr(DIST, "is_datetime64", True),
        ],
        0,
        0,
    ),
    "numbers as text": ([_attr(DIST, "is_string", True)], 0, 0),
    "empty text": ([_replaced(NAME, np.array([], "S2"))], 0, 0),
    "text of no stated dtype": ([_no_attr(NAME, "original_string_dtype")], 1, 1),
    "text of a bytes dtype": ([_attr(NAME, "original_string_dtype", "S5")], 0, 1),
    "range length a whole float": ([_attr(TIME, "length", 6.0)], 1, 1),
    "range length a bool": ([_attr(TIME, "length", np.bool_(True))], 0, 0),
}


def _first(dc, path):
    """A spool's first patch, or None where it holds none."""
    spool = dc.spool(path)
    return spool[0] if len(spool) else None


def _check(path, native, filled):
    """A file's scan and first row equal dascore's, the kernel decoding and
    filling as stated.
    """
    decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
    assert bool(decoded) == bool(native)
    _, read = counted(lambda: both(_first, path))
    assert bool(read) == bool(filled)


class TestDasdae:
    """DASDAE files an editor made read as dascore's."""

    @pytest.mark.parametrize("name", sorted(DASDAE_EDITS))
    def test_edited(self, dasdae_base, tmp_path, name):
        """Scans and reads equal dascore's; the kernel decodes and fills as
        stated.
        """
        edits, native, filled = DASDAE_EDITS[name]
        path = tmp_path / "edited.h5"
        shutil.copy(dasdae_base, path)
        with h5py.File(path, "a") as h5:
            for edit in edits:
                edit(h5)
        _check(path, native, filled)

    def test_float16_labels(self, dasdae_base, tmp_path):
        """Float16 labels are dascore's to scan (reading them is logged)."""
        path = tmp_path / "edited.h5"
        shutil.copy(dasdae_base, path)
        with h5py.File(path, "a") as h5:
            _replaced(DIST, np.array([0, 1, 3, 7], "f2"))(h5)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert not decoded

    def test_attrs_in_creation_order(self, dasdae_base, tmp_path):
        """A root listing its attrs in creation order is dascore's to scan."""
        path = tmp_path / "ordered.h5"
        with (
            h5py.File(dasdae_base) as src,
            h5py.File(path, "w", track_order=True) as h5,
        ):
            for key, value in src.attrs.items():
                h5.attrs[key] = value
            src.copy("waveforms", h5)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        _, read = counted(lambda: both(_first, path))
        assert not decoded and read

    def test_two_dimensional_coordinate(self, dasdae_base):
        """A 2-D coordinate reads natively, as dascore's."""
        decoded, read = counted(lambda: both(_first, dasdae_base))
        assert decoded and read


SAMPLES = np.arange(24, dtype="f4").reshape(6, 4)
EPOCHS = 1.6e9 + np.arange(6) * 0.5


def _raw(**kwargs):
    """H5Simple samples stored as `kwargs` say."""
    return lambda h5: h5.create_dataset("raw", data=SAMPLES, **kwargs)


def _compact(h5):
    """H5Simple samples in the object header."""
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_layout(h5py.h5d.COMPACT)
    space = h5py.h5s.create_simple(SAMPLES.shape)
    dsid = h5py.h5d.create(h5.id, b"raw", h5py.h5t.IEEE_F32LE, space, dcpl=dcpl)
    dsid.write(h5py.h5s.ALL, h5py.h5s.ALL, SAMPLES)


# H5Simple files storing their samples in each layout: (build, file
# options, filled natively).
STORAGE = {
    "single chunk": (_raw(chunks=(6, 4)), "latest", True),
    "single deflated chunk": (_raw(chunks=(6, 4), compression="gzip"), "latest", True),
    "extensible array": (_raw(chunks=(2, 4), maxshape=(None, 4)), "latest", True),
    "deflated extensible array": (
        _raw(chunks=(2, 4), maxshape=(None, 4), compression="gzip"),
        "latest",
        True,
    ),
    "version 2 b-tree": (_raw(chunks=(2, 2), maxshape=(None, None)), "latest", False),
    "compact": (_compact, None, True),
    "big-endian": (
        lambda h5: h5.create_dataset("raw", data=SAMPLES.astype(">f4")),
        None,
        True,
    ),
}


def _external(root):
    """An H5Simple file whose samples lie in another file."""
    path = root / "external.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("timestamp", data=EPOCHS)
        h5.create_dataset(
            "raw",
            data=SAMPLES,
            external=[(str(root / "samples.bin"), 0, h5py.h5f.UNLIMITED)],
        )
    return path


def _corrupt(root):
    """Deflated chunks, the second zeroed."""
    path = root / "corrupt.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("timestamp", data=EPOCHS)
        h5.create_dataset("raw", data=SAMPLES, chunks=(2, 4), compression="gzip")
        info = h5["raw"].id.get_chunk_info(1)
    with open(path, "r+b") as f:
        f.seek(info.byte_offset)
        f.write(b"\x00" * info.size)
    return path


def _past_end(root):
    """Chunks the index of which places the last past the end of the file."""
    path = root / "past_end.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("timestamp", data=EPOCHS)
        h5.create_dataset("raw", data=SAMPLES, chunks=(2, 2))
        at = h5["raw"].id.get_chunk_info(5).byte_offset
    raw = bytearray(path.read_bytes())
    stated = int(at).to_bytes(8, "little")
    assert raw.count(stated) == 1
    where = raw.index(stated)
    raw[where : where + 8] = (len(raw) - 4).to_bytes(8, "little")
    path.write_bytes(bytes(raw))
    return path


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """The files of STORAGE, and those a builder edits, written once."""
    root = tmp_path_factory.mktemp("stored")
    out = {}
    for name, (build, libver, _) in STORAGE.items():
        path = root / f"{name}.h5"
        with h5py.File(path, "w", libver=libver) as h5:
            build(h5)
            h5.create_dataset("timestamp", data=EPOCHS)
        out[name] = path
    for make in (_external, _corrupt, _past_end):
        out[make.__name__] = make(root)
    return out


def _window(dc, path):
    """A window of rows of the file's spool, its samples read."""
    return np.asarray(dc.spool(path).select(time=(1, 4), samples=True)[0].data)


class TestStorage:
    """Samples in each layout and index HDF5 stores them in read as h5py's."""

    @pytest.mark.parametrize("name", sorted(STORAGE))
    def test_layout(self, stored, name):
        """Scans, reads and windows equal dascore's; filled as stated."""
        path = stored[name]
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        _, read = counted(lambda: both(lambda dc: dc.read(path)))
        _, windowed = counted(lambda: both(_window, path))
        assert decoded and bool(read) == bool(windowed) == STORAGE[name][2]

    def test_an_implicit_chunk_index(self, tmp_path):
        """
        Chunks placed when the dataset was made (an implicit index) read the
        values dascore's do, through dascore's reader, and a scan states no
        byte offsets for them, where dascore's states each chunk's.
        """
        path = tmp_path / "implicit.h5"
        with h5py.File(path, "w", libver="latest") as h5:
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_chunk((2, 4))
            dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            space = h5py.h5s.create_simple(SAMPLES.shape)
            dsid = h5py.h5d.create(h5.id, b"raw", h5py.h5t.IEEE_F32LE, space, dcpl=dcpl)
            dsid.write(h5py.h5s.ALL, h5py.h5s.ALL, SAMPLES)
            h5.create_dataset("timestamp", data=EPOCHS)
        offsets = [len(dc.scan(path)[0].data_offsets) for dc in (dascore, dasrust)]
        assert offsets == [3, 0]
        _, read = counted(lambda: both(lambda dc: np.asarray(dc.read(path)[0].data)))
        _, windowed = counted(lambda: both(_window, path))
        assert not read and not windowed

    @pytest.mark.parametrize("name", ["_external", "_corrupt", "_past_end"])
    def test_declined(self, stored, name):
        """Samples the engine does not read go to dascore's reader, errors
        and all.
        """
        path = stored[name]
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        _, read = counted(lambda: both(lambda dc: dc.read(path)))
        assert decoded and not read


SOURCE, ZONE = "fa1/Source1", "fa1/Source1/Zone1"
TIMES = f"{SOURCE}/time"


def _a1(h5):
    """A Febus A1 file: one zone of three blocks of ten rows, two padded."""
    common = dict(
        AmpliPower=np.array([28], "i1"),
        BlockOverlap=np.array([25], "i4"),
        BlockRate=np.array([1000], "i4"),
        GaugeLength=np.array([10.0]),
        Hostname=np.bytes_(b"fa1"),
        Origin=np.array([0.0, -525.0, 0.0]),
        PulseWidth=np.array([10], "i1"),
        SamplingRate=np.array([125000000], "i4"),
        Version=np.bytes_(b"2.3.5"),
        Extent=np.array([0, 3, 0, 9, 0, 0], "i4"),
        Spacing=np.array([1.6, 25.0, 1.0]),
    )
    source = h5.create_group(SOURCE)
    zone = source.create_group("Zone1")
    for key, value in common.items():
        source.attrs[key] = zone.attrs[key] = value
    source.attrs["WholeExtent"] = common["Extent"]
    zone.create_dataset("StrainRate", data=np.arange(120, dtype="f4").reshape(3, 10, 4))
    source.create_dataset("time", data=1.7e9 + np.arange(3.0))


def _spacing(*values):
    return set_attr(ZONE, "Spacing", np.array(values))


def _extent(*values, dtype="i4"):
    return set_attr(ZONE, "Extent", np.array(values, dtype))


# Edits of the A1 file: (edits, the kernel decodes it, a native fill reads it).
A1_EDITS = {
    "as made": ([], 1, 1),
    "extent text": ([set_attr(ZONE, "Extent", "abc")], 0, 0),
    "block rate a scalar": ([set_attr(ZONE, "BlockRate", np.int32(1000))], 1, 1),
    "block rate of two": ([set_attr(ZONE, "BlockRate", np.array([1, 2], "i4"))], 0, 0),
    "zone of two datasets": (
        [lambda h5: h5.create_dataset(f"{ZONE}/Other", data=np.zeros(2))],
        0,
        0,
    ),
    "spacing a third": ([_spacing(1.6, 1 / 3, 1.0)], 1, 1),
    "spacing nan": ([_spacing(1.6, np.nan, 1.0)], 0, 1),
    "spacing past range": ([_spacing(1.6, 1e20 / 3, 1.0)], 0, 0),
    "spacing zero, rows removed": (
        [_spacing(1.6, 0.0, 1.0), _extent(0, 3, 1, 9, 0, 0)],
        0,
        0,
    ),
    "spacing whole": ([_spacing(2, 25, 1)], 0, 1),
    "distance step zero": ([_spacing(0.0, 25.0, 1.0)], 1, 1),
    "times 2-D, no block rate": (
        [del_attr(ZONE, "BlockRate"), replace(TIMES, np.zeros((3, 2)))],
        0,
        0,
    ),
    "times float32, no block rate": (
        [del_attr(ZONE, "BlockRate"), replace(TIMES, np.arange(3, dtype="f4"))],
        0,
        0,
    ),
    "times float32": ([replace(TIMES, np.arange(3, dtype="f4"))], 0, 1),
    "times empty": ([replace(TIMES, np.zeros(0))], 0, 0),
    "times past range": ([replace(TIMES, 1e20 + np.arange(3.0))], 0, 0),
    "extent float": ([_extent(0, 3, 0, 9, 0, 0, dtype="f8")], 0, 0),
    "blocks of one row": ([_extent(0, 3, 9, 9, 0, 0)], 0, 0),
    "more rows unpadded": (
        [set_attr(ZONE, "BlockRate", np.array([1], "i4")), _extent(0, 3, 1, 10, 0, 0)],
        0,
        0,
    ),
    "positive time offset": ([set_attr(ZONE, "Origin", np.array([0, 525.0, 0]))], 0, 0),
    "no host": ([del_attr(SOURCE, "Hostname")], 0, 0),
    "host blank text": ([set_attr(SOURCE, "Hostname", "  ")], 1, 1),
    "host a number": ([set_attr(SOURCE, "Hostname", 5)], 1, 1),
    "host float16": ([set_attr(SOURCE, "Hostname", F16)], 0, 1),
}
BSL = "febusg1_C2_2026-06-03T17.18.13+0200.bsl.h5"
MTX = "febus-g1-spectra_C2_2026-06-03T17.28.13+0200.mtx.h5"
DTS = "febus_dts.h5"
# Edits of the G1 and T1 files: (file, edits, decoded, filled).
G1_T1_EDITS = {
    "mode float16": (BSL, [set_attr("/", "mode", F16)], 0, 1),
    "mode text": (BSL, [set_attr("/", "mode", "abc")], 1, 1),
    "mode of two": (BSL, [set_attr("/", "mode", np.array([1, 2]))], 0, 0),
    "start times 2-D": (BSL, [replace("start_times", np.zeros((120, 1)))], 0, 0),
    "end times short": (BSL, [replace("end_times", np.arange(119.0))], 0, 0),
    "start times float32": (BSL, [replace("start_times", np.zeros(120, "f4"))], 0, 1),
    "spans past range": (BSL, [replace("end_times", np.full(120, 1e300))], 0, 0),
    "spans nan": (BSL, [replace("end_times", np.full(120, np.nan))], 1, 1),
    "distances nan": (BSL, [replace("distances", np.full(100, np.nan))], 1, 1),
    "mtx 2-D": (MTX, [replace("mtx", np.zeros((68, 100), "f4"))], 0, 0),
    "frequency step text": (MTX, [set_attr("/", "freq_step", "0.5")], 1, 1),
    "distance 2-D": (DTS, [replace("Data/Distance", np.zeros((1103, 1)))], 0, 0),
    "times nan": (DTS, [replace("Data/Time", np.full((12, 1), np.nan))], 0, 1),
    "distances nan, dts": (
        DTS,
        [replace("Data/Distance", np.full(1103, np.nan))],
        1,
        1,
    ),
}


@pytest.fixture(scope="module")
def a1_base(tmp_path_factory):
    """The A1 file, written once."""
    path = tmp_path_factory.mktemp("febus") / "a1.h5"
    with h5py.File(path, "w") as h5:
        _a1(h5)
    return path


class TestFebus:
    """Febus files an editor made read as dascore's."""

    @pytest.mark.parametrize("name", sorted(A1_EDITS))
    def test_a1(self, a1_base, tmp_path, name):
        """An A1 zone's edits scan and read as dascore's."""
        edits, native, filled = A1_EDITS[name]
        path = tmp_path / "a1.h5"
        shutil.copy(a1_base, path)
        with h5py.File(path, "a") as h5:
            for edit in edits:
                edit(h5)
        _check(path, native, filled)

    def test_a_zone_keeping_no_rows(self, a1_base, tmp_path):
        """
        A zone whose blocks keep no rows reads as dascore's empty patch, its
        empty time grid holding the Fraction step a blank keeps
        (docs/deviations.md), where dascore's manager holds its text.
        """
        path = tmp_path / "a1.h5"
        shutil.copy(a1_base, path)
        with h5py.File(path, "a") as h5:
            set_attr(ZONE, "BlockRate", np.array([1_000_000_000], "i4"))(h5)
            _extent(0, 3, 1, 10, 0, 0)(h5)
        theirs, ours = (dc.spool(path)[0] for dc in (dascore, dasrust))
        assert ours.shape == (0, 4) and theirs.equals(ours)
        steps = theirs.get_coord("time").step, ours.get_coord("time").step
        assert steps == ("1/40", Fraction(1, 40))

    @pytest.mark.parametrize("name", sorted(G1_T1_EDITS))
    def test_g1_t1(self, tmp_path, name):
        """A G1 or T1 file's edits scan and read as dascore's."""
        source, edits, native, filled = G1_T1_EDITS[name]
        _check(edited(tmp_path, source, *edits), native, filled)


ACQ, FIBER = "DasMetadata/Interrogator/Acquisition", "DasMetadata/Cable/Fiber"
GDR, FBE = "gdr_1.h5", "prodml_fbe_1.h5"
FBE_NODE = "Acquisition/Processed/Fbe[0]"
PRODML, RAW = "prodml_2.0.h5", "Acquisition/Raw[0]"
RAW_TIME = f"{RAW}/RawDataTime"


def _gdr_dims(*names):
    return set_attr("DasRawData/RawData", "DasDimensions", np.array(names, dtype=STR))


# Edits of the registry's files: (file, edits, decoded, filled).
KERNEL_EDITS = {
    "gdr gauge bytes": (GDR, [set_attr(ACQ, "GaugeLength", np.bytes_(b"10"))], 1, 1),
    "gdr gauge undecodable": (
        GDR,
        [set_attr(ACQ, "GaugeLength", np.bytes_(b"\xff"))],
        0,
        0,
    ),
    "gdr gauge in an array": (
        GDR,
        [set_attr(ACQ, "GaugeLength", np.array(["10"], dtype=STR))],
        1,
        1,
    ),
    "gdr gauge float16": (GDR, [set_attr(ACQ, "GaugeLength", F16)], 0, 1),
    "gdr three dims": (GDR, [_gdr_dims("time step", "locus", "time x")], 0, 0),
    "gdr times 2-D": (
        GDR,
        [replace("DasRawData/DasTimeArray", np.zeros((10000, 1), "u8"))],
        0,
        0,
    ),
    "gdr data 1-D": (GDR, [replace("DasRawData/RawData", np.zeros(10, "f4"))], 0, 0),
    "gdr no fiber": (GDR, [_drop(FIBER)], 1, 1),
    "gdr no fiber start": (GDR, [del_attr(FIBER, "FiberStartLocation")], 1, 1),
    "gdr fiber start a word": (
        GDR,
        [set_attr(FIBER, "FiberStartLocation", "abc")],
        0,
        1,
    ),
    "gdr fiber start dotted": (
        GDR,
        [set_attr(FIBER, "FiberStartLocation", "1.5.2")],
        1,
        1,
    ),
    "gdr fiber start inf": (GDR, [set_attr(FIBER, "FiberStartLocation", "inf")], 1, 1),
    "gdr fiber start array": (
        GDR,
        [set_attr(FIBER, "FiberStartLocation", np.array([1.0, 2.0]))],
        1,
        1,
    ),
    "gdr fiber start float16": (
        GDR,
        [set_attr(FIBER, "FiberStartLocation", F16)],
        0,
        1,
    ),
    "gdr fiber start infinite": (
        GDR,
        [set_attr(FIBER, "FiberStartLocation", np.inf)],
        1,
        1,
    ),
    "silixa data 1-D": (
        "silixa_h5_1.hdf5",
        [replace("Acoustic", np.zeros(10, "i2"))],
        0,
        0,
    ),
    "odh4 units a number": (
        "optasense_odh4_1.h5",
        [set_attr("/", "raw_data_units", 5)],
        0,
        1,
    ),
    "nokia data 1-D": (
        "nokia_ofdr_downsampled_1.h5",
        [replace("data", np.zeros(10))],
        0,
        0,
    ),
    "ap sensing data 1-D": (
        "ap_sensing_1.hdf5",
        [replace("DAS", np.zeros(10, "i4"))],
        0,
        0,
    ),
    "neubrex data 1-D": (
        "neubrex_das_1.h5",
        [replace("Acoustic", np.zeros(10, "f4"))],
        0,
        0,
    ),
    "neubrex gauge text": (
        "neubrex_das_1.h5",
        [set_attr("Acoustic", "GaugeLength", "abc")],
        1,
        1,
    ),
    "neubrex rfs depth 2-D": (
        "neubrex_dts_forge.h5",
        [replace("depth", np.zeros((6183, 1), "f4"))],
        0,
        0,
    ),
    "prodml flat data 1-D": (
        "prodml_flat_1.h5",
        [replace("DAS", np.zeros(10, "i2"))],
        0,
        0,
    ),
    "fbe data without dims": (
        FBE,
        [del_attr(f"{FBE_NODE}/FbeData[0]", "Dimensions")],
        1,
        1,
    ),
    "fbe no start index": (FBE, [del_attr(FBE_NODE, "StartLocusIndex")], 1, 1),
    "fbe another processed group": (
        FBE,
        [lambda h5: h5.create_group("Acquisition/Processed/Other")],
        1,
        1,
    ),
    "fbe unknown units": (FBE, [set_attr(FBE_NODE, "FbeDataUnit", "UNKNOWN")], 1, 1),
    "prodml dims a number": (
        PRODML,
        [set_attr(f"{RAW}/RawData", "Dimensions", 5)],
        0,
        0,
    ),
    "prodml facility text": (
        PRODML,
        [set_attr("Acquisition", "FacilityId", "abc")],
        1,
        1,
    ),
    "prodml facility a number": (
        PRODML,
        [set_attr("Acquisition", "FacilityId", 5)],
        0,
        0,
    ),
    "prodml spacing of no unit": (
        PRODML,
        [del_attr("Acquisition", "SpatialSamplingIntervalUnit")],
        1,
        1,
    ),
    "prodml times 2-D": (PRODML, [replace(RAW_TIME, np.zeros((10, 1), "i8"))], 0, 0),
    "prodml times of another unit, unstarted": (
        PRODML,
        [set_attr(RAW_TIME, "Uom", "abc"), del_attr(RAW_TIME, "PartStartTime")],
        1,
        1,
    ),
    "prodml start a word": (
        PRODML,
        [set_attr(RAW_TIME, "Uom", "abc"), set_attr(RAW_TIME, "PartStartTime", "abc")],
        0,
        0,
    ),
    "prodml two time arrays": (
        PRODML,
        [lambda h5: h5.create_dataset(f"{RAW}/OtherDataTime", data=np.zeros(3, "i8"))],
        0,
        0,
    ),
    "prodml times empty": (PRODML, [replace(RAW_TIME, np.zeros(0, "i8"))], 0, 0),
    "prodml units not ascii": (PRODML, [set_attr(RAW, "RawDataUnit", "µε")], 0, 1),
    "prodml description a number": (PRODML, [set_attr(RAW, "RawDescription", 5)], 0, 0),
    "prodml two data arrays": (
        PRODML,
        [lambda h5: h5.create_dataset(f"{RAW}/ExtraData", data=np.zeros(3))],
        0,
        0,
    ),
    "prodml times float16": (
        PRODML,
        [replace(RAW_TIME, np.zeros(10, "f2")), set_attr(RAW_TIME, "Uom", "us")],
        0,
        0,
    ),
}


class TestKernelEdits:
    """Edits of the registry's HDF5 files read as dascore's."""

    @pytest.mark.parametrize("name", sorted(KERNEL_EDITS))
    def test_edited(self, tmp_path, name):
        """Scans and first rows equal dascore's, decoded and filled as stated."""
        source, edits, native, filled = KERNEL_EDITS[name]
        _check(edited(tmp_path, source, *edits), native, filled)


def _simple(data=None, times=EPOCHS, attrs=(), extra=()):
    """An H5Simple file of the samples, times, root attrs and other arrays."""

    def build(h5):
        h5.create_dataset("raw", data=SAMPLES if data is None else data)
        h5.create_dataset("timestamp", data=times)
        for key, value in dict(attrs).items():
            h5.attrs[key] = value
        for key, value in dict(extra).items():
            h5.create_dataset(key, data=value)

    return build


def _partly_written(h5):
    """Samples in three chunks, one written."""
    h5.create_dataset("raw", shape=(6, 4), chunks=(2, 4), dtype="f4")[0:2] = 1.0
    h5.create_dataset("timestamp", data=EPOCHS)


# H5Simple layouts: (build, decoded, filled).
H5SIMPLE = {
    "units an array": (_simple(attrs={"units": np.array(["m", "s"], dtype=STR)}), 0, 1),
    "data units a number": (_simple(attrs={"data_units": 5}), 0, 1),
    "square samples": (_simple(data=np.zeros((6, 6), "f4")), 0, 0),
    "two arrays of a length": (
        _simple(extra={"aaa": np.arange(4.0), "bbb": np.arange(4.0)}),
        1,
        1,
    ),
    "samples 3-D": (_simple(data=np.zeros((6, 4, 3), "f4")), 0, 0),
    "time units a number": (_simple(attrs={"time_units": 5}), 1, 1),
    "times 2-D": (_simple(times=EPOCHS.reshape(6, 1)), 0, 0),
    "partly written": (_partly_written, 1, 1),
}


@pytest.fixture(scope="module")
def simple_files(tmp_path_factory):
    """The files of H5SIMPLE, and one stating too few dims, written once."""
    root = tmp_path_factory.mktemp("h5simple")
    builds = {k: v[0] for k, v in H5SIMPLE.items()}
    builds["dims short"] = _simple(attrs={"dims": "time"})
    return _made(root, builds)


class TestH5Simple:
    """H5Simple layouts an editor made read as dascore's."""

    @pytest.mark.parametrize("name", sorted(H5SIMPLE))
    def test_layout(self, simple_files, name):
        """Scans and first rows equal dascore's, decoded and filled as stated."""
        _, native, filled = H5SIMPLE[name]
        _check(simple_files[name], native, filled)

    def test_dims_short(self, simple_files):
        """Dims fewer than the samples' axes are dascore's to scan (its read
        then refuses them; dasrust's rows are read lazily, as logged).
        """
        path = simple_files["dims short"]
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert not decoded
