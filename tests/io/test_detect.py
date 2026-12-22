"""
Native detection answers as dascore's `get_format` does.

Every registry HDF5 file under several extensions, each reader's own
answer, near misses made from the small files' skeletons (one name gone,
version attrs of many types, two formats' markers in one file), detection
order (a reader ahead the engine does not judge, a class posing as a
built-in, the previous file's hint), and files the engine leaves to dascore.
"""

import importlib
import itertools
import os
import struct
import sys
from types import ModuleType

import dascore as dc
import h5py
import numpy as np
import pytest
from dascore.io.core import FiberIO
from dascore.utils.downloader import fetch, fetcher

import dasrust
from dasrust import _engine

SIGNATURE = b"\x89HDF\r\n\x1a\n"
EXTENSIONS = ("", ".h5", ".hdf5", ".nc", ".xyz")
# Skeletons are made of files at most this large.
SMALL = 4_000_000
# A dataset this small is copied with its values; larger ones by shape.
COPIED = 64
# The most near misses cut below a root member.
DEEPER = 24


def _registry_h5():
    out = []
    for name in sorted(fetcher.registry):
        with open(fetch(name), "rb") as f:
            if f.read(8) == SIGNATURE:
                out.append(name)
    return out


FILES = _registry_h5()
SMALL_FILES = [x for x in FILES if os.path.getsize(fetch(x)) <= SMALL]


def _readers():
    """Every reader of HDF5 files, as (format, version, FiberIO)."""
    FiberIO.manager.load_plugins()
    out = []
    for name, versions in sorted(FiberIO.manager._format_version.items()):
        for version, io in sorted(versions.items()):
            required = getattr(io.get_version, "_required_type", None)
            if getattr(required, "__name__", "") == "H5Reader":
                out.append((name, version, io))
    return out


READERS = _readers()


def _dascore_format(path, **kwargs):
    """The answer dascore gives, or the class of what it raised."""
    try:
        return tuple(dc.get_format(path, **kwargs))
    except Exception as exc:
        return type(exc).__name__


def _same_as_dascore(path, **kwargs):
    """
    DASRust's get_format equals dascore's; returns whether the engine
    answered without asking dascore.
    """
    expected = _dascore_format(path, **kwargs)
    try:
        got = tuple(dasrust.get_format(path, **kwargs))
    except Exception as exc:
        got = type(exc).__name__
    # a version may be an array dascore hands back as stored
    assert repr(got) == repr(expected), path
    native = _engine.native_format(path, **kwargs)
    if native is None:
        return False
    if native == "unknown":
        assert expected == "UnknownFiberFormatError", path
    else:
        assert tuple(native) == expected, path
    return True


def _link(tmp_path, name, ext):
    """The registry file under another name."""
    target = tmp_path / f"{os.path.splitext(name)[0]}{ext}"
    if not target.exists():
        target.symlink_to(fetch(name))
    return target


def _copy_attrs(src, dst):
    for key in src.attrs:
        try:
            value = src.attrs[key]
        except Exception:
            continue
        dtype = getattr(value, "dtype", None)
        if dtype is not None and dtype.hasobject and dtype.names is not None:
            continue
        try:
            dst.attrs[key] = value
        except Exception:
            continue


def skeleton(src_path, dst_path):
    """A file with the source's groups, attrs, and datasets by shape."""
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        _copy_attrs(src, dst)

        def visit(name, obj):
            if isinstance(obj, h5py.Group):
                group = dst.require_group(name)
                _copy_attrs(obj, group)
            elif isinstance(obj, h5py.Dataset):
                if obj.size <= COPIED:
                    out = dst.create_dataset(name, data=obj[()], dtype=obj.dtype)
                else:
                    out = dst.create_dataset(name, shape=obj.shape, dtype=obj.dtype)
                _copy_attrs(obj, out)

        src.visititems(visit)
    return dst_path


class TestRegistry:
    """The registry files, as they are."""

    @pytest.mark.parametrize("name", FILES)
    def test_formats(self, name, tmp_path):
        """Under each extension dasrust answers as dascore does, natively for
        every file but those netCDF wrote.
        """
        natives = [_same_as_dascore(_link(tmp_path, name, ext)) for ext in EXTENSIONS]
        with h5py.File(fetch(name), "r") as h5:
            netcdf = "_NCProperties" in h5.attrs
        assert any(natives) or netcdf, name

    @pytest.mark.parametrize("name", FILES)
    def test_answers(self, name):
        """Each HDF5 reader's own answer is its get_version's."""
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


def _variants(path, tmp_path):
    """Copies of a skeleton, each missing one root attr, root member, attr
    of a root member, or (a sample of) attr of a member's member.
    """
    base = skeleton(path, tmp_path / "base.h5")
    deeper = []
    with h5py.File(base, "r") as h5:
        cuts = [("attr", "/", k) for k in h5.attrs]
        for key in h5:
            cuts.append(("member", "/", key))
            cuts.extend(("attr", f"/{key}", k) for k in h5[key].attrs)
            if isinstance(h5[key], h5py.Group):
                for inner in h5[key]:
                    where = f"/{key}/{inner}"
                    deeper.extend(("attr", where, k) for k in h5[where].attrs)
    rng = np.random.default_rng(len(cuts))
    picked = rng.permutation(len(deeper))[:DEEPER]
    cuts.extend(deeper[i] for i in sorted(picked))
    for i, (kind, where, key) in enumerate(cuts):
        out = tmp_path / f"cut{i}.h5"
        out.write_bytes(base.read_bytes())
        with h5py.File(out, "a") as h5:
            if kind == "attr":
                del h5[where].attrs[key]
            else:
                del h5[where][key]
        yield out


# (file, object, attr) holding a stated version or format marker
MARKERS = (
    ("terra15_v5_test_file.hdf5", "/", "file_version"),
    ("prodml_2.0.h5", "/Acquisition", "schemaVersion"),
    ("ap_sensing_1.hdf5", "/", "FileVersion"),
    ("febus_2.h5", None, "Version"),
    ("febusg1_C2_2026-06-03T17.18.13+0200.bsl.h5", "/", "formatVersion"),
    ("h5_simple_1.h5", "/", "format"),
    ("gdr_1.h5", "/DasMetadata", "RawDataStandard"),
)
# What a marker or version is set to.
VALUES = (
    np.int64(2),
    np.float64(2.0),
    np.float32(2.1),
    "2",
    np.bytes_(b"2.1"),
    np.array([b"2.0"]),
    np.array(["2.0"], dtype=h5py.string_dtype()),
    np.bool_(True),
    np.int8(1),
    np.array([1, 2]),
    "",
    "h5simple",
    np.bytes_(b"\xff"),
    np.float64(1e20),
)


class TestNearMisses:
    """Skeletons one step from a format, and markers of several types."""

    @pytest.mark.parametrize("name", SMALL_FILES)
    def test_one_name_gone(self, name, tmp_path):
        """A skeleton missing any one name is detected as dascore detects it,
        most of them natively.
        """
        natives = [_same_as_dascore(p) for p in _variants(fetch(name), tmp_path)]
        with h5py.File(fetch(name), "r") as h5:
            netcdf = "_NCProperties" in h5.attrs
        assert netcdf or sum(natives) * 2 > len(natives), name

    @pytest.mark.parametrize(("name", "where", "attr"), MARKERS)
    def test_marker_types(self, name, where, attr, tmp_path):
        """A version or marker attr of each type answers as dascore's."""
        base = skeleton(fetch(name), tmp_path / "base.h5")
        for i, value in enumerate(VALUES):
            out = tmp_path / f"v{i}.h5"
            out.write_bytes(base.read_bytes())
            with h5py.File(out, "a") as h5:
                places = [where] if where else self._sources(h5)
                for place in places:
                    h5[place].attrs[attr] = value
            _same_as_dascore(out)

    @staticmethod
    def _sources(h5):
        return [f"{a}/{b}" for a in h5 for b in h5[a] if b.startswith("Source")]

    def test_dasdae_marker_types(self, tmp_path):
        """DASDAE's format marker and version of each type."""
        path = tmp_path / "dasdae.h5"
        dc.write(dc.get_example_patch(), path, "DASDAE")
        for i, value in enumerate(VALUES):
            for attr in ("__format__", "__DASDAE_version__"):
                out = tmp_path / f"d{i}{attr}.h5"
                out.write_bytes(path.read_bytes())
                with h5py.File(out, "a") as h5:
                    h5.attrs[attr] = value
                _same_as_dascore(out)

    def test_optodas_version_dataset(self, tmp_path):
        """OptoDAS's version dataset of each type and shape."""
        base = skeleton(fetch("opto_das_v7_1.hdf5"), tmp_path / "base.h5")
        values = [np.int64(8), b"9", "10", np.array([8]), np.float64(7.0)]
        for i, value in enumerate(values):
            out = tmp_path / f"o{i}.h5"
            out.write_bytes(base.read_bytes())
            with h5py.File(out, "a") as h5:
                del h5["fileVersion"]
                h5["fileVersion"] = value
            _same_as_dascore(out)

    @pytest.mark.parametrize(
        ("name", "member"),
        [
            ("ai4eps_1.h5", "data"),
            ("optasense_odh4_1.h5", "raw_data"),
            ("uptech_as1000_1.hdf5", "Acquisition/StrainRate"),
            ("silixa_h5_ingv_1.h5", "Fiber"),
            ("prodml_flat_1.h5", "DAS"),
        ],
    )
    def test_ranks(self, name, member, tmp_path):
        """A rank-checked dataset of other ranks, a scalar, or a group."""
        base = skeleton(fetch(name), tmp_path / "base.h5")
        with h5py.File(base, "r") as h5:
            attrs = {k: h5[member].attrs[k] for k in h5[member].attrs}
        for i, shape in enumerate([(), (3,), (2, 3, 4), "group"]):
            out = tmp_path / f"r{i}.h5"
            out.write_bytes(base.read_bytes())
            with h5py.File(out, "a") as h5:
                del h5[member]
                node = (
                    h5.create_group(member)
                    if shape == "group"
                    else h5.create_dataset(member, shape=shape, dtype="f4")
                )
                for key, value in attrs.items():
                    node.attrs[key] = value
            _same_as_dascore(out)


def _one_per_format():
    """A small file of each format dascore detects natively."""
    seen, out = set(), []
    for name in SMALL_FILES:
        found = _dascore_format(fetch(name))
        if isinstance(found, tuple) and found[0] not in seen:
            seen.add(found[0])
            out.append(name)
    return out


class TestMarkersTogether:
    """Two formats' markers in one file: the claim follows dascore's order."""

    @pytest.mark.parametrize(
        ("first", "second"), list(itertools.combinations(_one_per_format(), 2))
    )
    def test_merged(self, first, second, tmp_path):
        """A skeleton holding both files' root attrs and members."""
        out = skeleton(fetch(first), tmp_path / "merged.data")
        other = skeleton(fetch(second), tmp_path / "other.h5")
        with h5py.File(out, "a") as dst, h5py.File(other, "r") as src:
            for key in src.attrs:
                if key not in dst.attrs:
                    dst.attrs[key] = src.attrs[key]
            for key in src:
                if key not in dst:
                    src.copy(src[key], dst, key)
        for ext in ("", ".h5", ".hdf5"):
            path = tmp_path / f"both{ext}"
            path.symlink_to(out)
            _same_as_dascore(path)


@pytest.fixture
def dasdae_file(tmp_path):
    """A file dascore's DASDAE writer made."""
    path = tmp_path / "patch.h5"
    dc.write(dc.get_example_patch(), path, "DASDAE")
    return path


class TestOrder:
    """Detection's order decides; readers the engine does not judge are
    dascore's.
    """

    def test_reader_ahead(self, dasdae_file, monkeypatch):
        """A reader the engine does not judge, tried first, makes the call
        dascore's.
        """

        class Ahead:
            name, version, input_type, fallback = "AHEAD", "1", "file", False
            before, after = (), ()

            def get_format(self, resource, **kwargs):
                return False

        original = FiberIO.manager.yield_fiberio

        def order(*args, **kwargs):
            yield Ahead()
            yield from original(*args, **kwargs)

        monkeypatch.setattr(FiberIO.manager, "yield_fiberio", order)
        assert _engine.native_format(dasdae_file) is None
        assert _same_as_dascore(dasdae_file) is False

    def test_impostor_class(self, dasdae_file, monkeypatch):
        """A class named as a built-in but not the one dascore's module
        defines makes the call dascore's.
        """
        builtin = FiberIO.manager.get_fiberio(format="DASDAE", version="2")
        impostor = type(
            "DASDAEV2",
            (type(builtin),),
            {"__module__": type(builtin).__module__},
        )
        original = FiberIO.manager.yield_fiberio

        def order(*args, **kwargs):
            yield impostor()
            yield from original(*args, **kwargs)

        monkeypatch.setattr(FiberIO.manager, "yield_fiberio", order)
        assert _engine.native_format(dasdae_file) is None
        assert _same_as_dascore(dasdae_file) is False

    @pytest.mark.parametrize(
        "module", ["dascore.io.relocated", "reader_plugin", "dascore.io_plugin"]
    )
    def test_reader_namespace(self, dasdae_file, monkeypatch, module):
        """A moved built-in keeps its role; an external format override does not."""
        reader = type(
            "MovedReader",
            (),
            dict(
                __module__=module,
                name="DASDAE",
                version="2",
                input_type="file",
                fallback=False,
                before=(),
                after=(),
            ),
        )
        namespace = ModuleType(module)
        namespace.MovedReader = reader
        monkeypatch.setitem(sys.modules, module, namespace)
        monkeypatch.setattr(
            FiberIO.manager, "yield_fiberio", lambda *args, **kw: iter([reader()])
        )
        expected = ("DASDAE", "2") if module == "dascore.io.relocated" else None
        assert _engine.native_format(dasdae_file) == expected

    def test_hint_first(self, tmp_path):
        """The previous file's reader is tried first, as dascore tries it."""
        path = skeleton(fetch("prodml_2.0.h5"), tmp_path / "base.h5")
        with h5py.File(path, "a") as h5:
            h5.attrs["__format__"] = "DASDAE"
            h5.attrs["__DASDAE_version__"] = "2"
        for fmt, version in [("PRODML", "2.0"), ("DASDAE", "2"), ("TERRA15", "6")]:
            hint = {"file": FiberIO.manager.get_fiberio(format=fmt, version=version)}
            _same_as_dascore(path, fiber_io_hint=hint)

    @pytest.mark.parametrize(
        ("fmt", "version"), [("DASDAE", None), ("DASDAE", "1"), ("PRODML", "2.0")]
    )
    def test_format_given(self, dasdae_file, fmt, version):
        """A format, and a version, given narrow the readers tried."""
        _same_as_dascore(dasdae_file, file_format=fmt, file_version=version)

    def test_unknown_format_given(self, dasdae_file):
        """A format dascore does not know is dascore's to refuse."""
        _same_as_dascore(dasdae_file, file_format="NOPE")


class TestFiles:
    """Files the engine leaves to dascore, or answers as unknown."""

    def test_not_hdf5(self, tmp_path):
        """A file without the signature is dascore's."""
        path = tmp_path / "x.h5"
        path.write_bytes(b"not an hdf5 file at all")
        assert _engine.native_format(path) is None
        _same_as_dascore(path)

    def test_userblock(self, tmp_path):
        """A userblock moves the signature from offset 0."""
        path = tmp_path / "ub.h5"
        with h5py.File(path, "w", userblock_size=512) as h5:
            h5.attrs["__format__"] = "DASDAE"
        assert _engine.native_format(path) is None
        _same_as_dascore(path)

    def test_truncated(self, dasdae_file):
        """A file shorter than its superblock says is declined."""
        data = dasdae_file.read_bytes()
        dasdae_file.write_bytes(data[: len(data) // 2])
        assert _engine.native_format(dasdae_file) is None
        _same_as_dascore(dasdae_file)

    def test_no_reader(self, tmp_path):
        """An HDF5 file no reader claims is unknown, as dascore says."""
        path = tmp_path / "plain.h5"
        with h5py.File(path, "w") as h5:
            h5["x"] = np.arange(3)
        assert _engine.native_format(path) == "unknown"
        _same_as_dascore(path)

    def test_slash_in_a_name(self, tmp_path):
        """A damaged name its group lists and no path finds is dascore's."""
        path = tmp_path / "slash.h5"
        with h5py.File(path, "w") as h5:
            h5.create_group("Acquisition")
        path.write_bytes(path.read_bytes().replace(b"Acquisition", b"Acquis/tion"))
        assert _engine.native_format(path) is None
        _same_as_dascore(path)

    @pytest.mark.parametrize("version", [5, 6, 7])
    def test_sac_header(self, tmp_path, version):
        """An HDF5 file whose free bytes hold a SAC header of a version SAC
        reads is claimed as SAC, as dascore claims it; of another, unknown.
        """
        path = tmp_path / "sac.h5"
        with h5py.File(path, "w", libver="earliest") as h5:
            h5["x"] = np.arange(3)
        raw = bytearray(path.read_bytes())
        footer = 22 * 8 if version == 7 else 0
        raw += bytes(-(len(raw) - 632 - footer) % 4)
        npts = (len(raw) - 632 - footer) // 4
        assert not any(raw[280:440]), "the header's bytes are free"
        # version, sample count, file type and evenly sampled, little-endian
        for at, value in ((304, version), (316, npts), (340, 1), (420, 1)):
            raw[at : at + 4] = struct.pack("<i", value)
        path.write_bytes(bytes(raw))
        native = _engine.native_format(path)
        assert native == ("unknown" if version == 5 else ("SAC", str(version)))
        _same_as_dascore(path)

    def test_missing(self, tmp_path):
        """A path to nothing raises as dascore raises."""
        _same_as_dascore(tmp_path / "missing.h5")

    def test_native_off(self, dasdae_file):
        """With native readers off, detection is dascore's."""
        with dasrust.native_readers(False):
            assert tuple(dasrust.get_format(dasdae_file)) == ("DASDAE", "2")


# Each detector's constants, by the dascore module stating them.
MODULES = {
    "Ai4eps": "dascore.io.ai4eps.utils",
    "Dashdf5": "dascore.io.dashdf5.utils",
    "Dasvader": "dascore.io.dasvader.utils",
    "FebusBsl": "dascore.io.febus.g1utils",
    "FebusMtx": "dascore.io.febus.g1utils",
    "FebusT1": "dascore.io.febus.t1utils",
    "Gdr": "dascore.io.gdr.utils_das",
    "H5Simple": "dascore.io.h5simple.utils",
    "Odh4": "dascore.io.odh4.utils",
    "Prodml": "dascore.io.prodml.utils",
    "ProdmlFlat": "dascore.io.prodml.utils",
    "Puniu": "dascore.io.puniu.utils",
    "SilixaH5": "dascore.io.silixah5.utils",
    "SilixaCarina": "dascore.io.silixah5.utils",
    "SilixaIdas2": "dascore.io.silixah5.utils",
    "Uptech": "dascore.io.uptech.utils",
}


class TestConstants:
    """The engine's detectors check dascore's constants."""

    @pytest.mark.parametrize("detector", sorted(MODULES))
    def test_constants(self, detector):
        """The names a detector checks are its dascore reader's constants."""
        module = importlib.import_module(MODULES[detector])
        for constant, names in _engine.detector_names()[detector]:
            stated = getattr(module, constant)
            stated = [stated] if isinstance(stated, str) else stated
            assert sorted(stated) == sorted(names), (detector, constant)
