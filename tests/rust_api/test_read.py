"""
The Rust API's reads (`crates/dasrust`) equal dasrust's.

Through the test hooks in `_engine._rust_api`, which give the Rust API's
patches as plain Python: every registry file dasrust reads natively, the
MiniSEED, SAC and Arrow files `tests/io` writes, and copies of each under
other names, whose formats must be dascore's. Data compare bitwise in native byte
order, and coordinates by values, step and units. Attrs equal the validated
ones where the Rust API says they are complete (MiniSEED, SAC and other
formats of plain `PatchAttrs`); raw attrs equal them on every field the file
states but those stated below, which the format's attrs class converts.
"""

import importlib.util
import os
import struct
import subprocess
import sys
from pathlib import Path

import dascore as dc
import numpy as np
import pytest
from dascore.core.coords import get_coord
from dascore.exceptions import UnknownFiberFormatError
from dascore.io.core import FiberIO
from dascore.units import get_quantity, get_quantity_str
from dascore.utils.downloader import fetch, fetcher
from pint.errors import UndefinedUnitError
from pydantic import ValidationError

import dasrust
from dasrust import _engine
from dasrust._borrowed import _default_snap
from h5edits import edited, replace, set_attr
from parity import counted

API = _engine._rust_api


def _module(name):
    """A `tests/io` module, for the files it writes."""
    path = Path(__file__).parents[1] / "io" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rust_api_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MSEED = _module("test_mseed").WRITTEN
SAC_FILES = _module("test_sac")
SAC = SAC_FILES.WRITTEN
ARROW_FILES = _module("test_arrow")
ARROW = ARROW_FILES.WRITTEN
# Of those, the one with attrs that `PatchAttrs` converts.
RAW_ARROW = {"more_attrs"}
# Positions in int16 whose span int16 cannot hold.
AP_WRAP = _module("test_ap_sensing").EDITS["positions_wrap"][0]
# H5Simple files of edited attrs and arrays that dasrust reads natively,
# and those of them whose attrs are raw: units to parse, an array attr.
H5SIMPLE = {k: v for k, v in _module("test_h5simple").EDITS.items() if v[2]}
RAW_EDITS = {
    "array_attr",
    "data_units",
    "units_beside_data_units",
    "units_parse",
    "units_prose",
}

# Root attrs of an H5Simple file a read stamps its ids from: an origin id
# the file stores and a data id beside it, and the dims it was snapped on.
STAMPED = {
    "stored_ids": {"_stored_origin_id": "saved-origin", "data_id": "saved-data"},
    "stored_origin": {"_stored_origin_id": "saved-origin"},
    "stored_empty": {"_stored_origin_id": "", "data_id": "saved-data"},
    "stated_data_id": {"data_id": "saved-data"},
    "snapped": {"_snapped_dims": "time"},
    "snapped_two": {"_snapped_dims": "distance,time"},
    "snapped_none": {"_snapped_dims": ""},
    "stored_and_snapped": {
        "_stored_origin_id": "saved-origin",
        "_snapped_dims": "time",
    },
    "stored_beside_origin": {"_stored_origin_id": "saved-origin", "origin_id": "o"},
    "stored_beside_old_id": {"_stored_origin_id": "saved-origin", "processing_id": "p"},
}
# `PatchAttrs`' own fields stated as arrays of one element, which it
# validates as arrays, unpacking only other names': raw.
PACKED = {
    "tag": np.array([b"abc"]),
    "data_type": np.array([b"velocity"]),
    "data_category": np.array([b"DAS"]),
    "acquisition_key": np.array([b""]),
}

# Of those, the ones whose data id dascore mints at random: a stored origin
# id beside neither id, which the Rust API leaves out, its attrs raw.
MINTED = {"stored_origin", "stored_and_snapped"}

# The registry files dasrust reads natively, by whether the Rust API's attrs
# of them are complete.
NATIVE = {
    "PoroTomo_iDAS_1.h5": True,
    "ap_sensing_1.hdf5": False,
    "conoco_segy_1.sgy": True,
    "decimated_optodas.hdf5": False,
    "etna_9n_3chan_10s.mseed": True,
    "febus-g1-spectra_C2_2026-06-03T17.28.13+0200.mtx.h5": False,
    "febus_1.h5": False,
    "febus_dts.h5": False,
    "febus_dts_single_reading.h5": False,
    "febusg1_C2_2026-06-03T17.18.13+0200.bsl.h5": False,
    "gdr_1.h5": False,
    "h5_simple_1.h5": True,
    "h5_simple_2.h5": True,
    "iDAS005_hdf5_example.626.h5": False,
    "iDAS005_tdms_example.626.tdms": True,
    "neubrex_das_1.h5": False,
    "neubrex_dss_forge.h5": False,
    "neubrex_dts_forge.h5": False,
    "nokia_ofdr_downsampled_1.h5": False,
    "opta_sense_quantx_v2.h5": False,
    "optasense_odh4_1.h5": False,
    "opto_das_1.hdf5": False,
    "opto_das_v7_1.hdf5": False,
    "prodml_2.0.h5": False,
    "prodml_2.1.h5": False,
    "prodml_fbe_1.h5": False,
    "prodml_flat_1.h5": False,
    "sample_tdms_file_v4713.tdms": True,
    "silixa_h5_1.hdf5": False,
    "silixa_h5_idas2_1.h5": False,
    "silixa_h5_ingv_1.h5": False,
    "small_channel_patch.sgy": True,
    "terra15_das_1_trimmed.hdf5": False,
    "terra15_das_unfinished.hdf5": False,
    "terra15_v5_test_file.hdf5": False,
    "terra15_v6_test_file.hdf5": False,
    "valencia_febus_example.h5": False,
}

# Registry files detected natively that the Rust API does not read, with
# what it raises: DASDAE's decoder is not run yet, a format with no
# kernel, a file the kernel declines (as dasrust's does).
NOT_READ = {
    "UoU_lf_urban.hdf5": "Unsupported",
    "ai4eps_1.h5": "Unsupported",
    "deformation_rate_event_1.hdf5": "Unsupported",
    "dispersion_event.h5": "Unsupported",
    "dss_ug_mine_loose.h5": "Unsupported",
    "dss_ug_mine_tight.h5": "Unsupported",
    "example_dasdae_event_1.h5": "Unsupported",
    "febus_2.h5": "Declined",
    "uptech_as1000_1.hdf5": "Unsupported",
}

# The fields of raw attrs the format's attrs class converts: units parsed,
# values converted to the units the class states, text made numbers.
CONVERTED = {
    "PRODML": {"data_units", "pulse_width", "laser_wavelength"},
    "PRODML_FLAT": {"data_units"},
    "febus": {"data_units"},
    "febus_bsl_h5": {"data_units"},
    "TERRA15": {"data_units"},
    "OptoDAS": {"data_units"},
    "NeubrexDAS": {"data_units"},
    "NeubrexRFS": {"data_units"},
    "ODH4": {"data_units"},
    "GDR_DAS": {"gauge_length"},
    "H5Simple": {"data_units"},
    "Silixa_H5": {"gauge_length", "pulse_width"},
    "DASARROW": {"data_units", "speed", "unit"},
}

# And those it drops: units it converts into, an array attr, and those
# Silixa's class does not take.
DROPPED = {
    "DASARROW": {"finer"},
    "PRODML": {"pulse_width_units", "laser_wavelength_units"},
    "GDR_DAS": {"gauge_length_units"},
    "H5Simple": {"wiggles"},
    "Silixa_H5": {
        "cpu_timestamp",
        "fiber_length_multiplier",
        "fiber_length_per_metre",
        "gps_timestamp",
        "measured_length",
        "pulse_width_units",
        "sample_rate",
        "sampling_frequency",
        "spatial_resolution",
        "start_distance",
        "start_position",
        "start_time_us",
        "stop_distance",
    },
}

# Data units the Rust API keeps as their file spells them (until L4) that
# pint reads only spelled otherwise: an Energistics power.
SPELLED = {"rad2/Hz": "rad**2/Hz"}

# Names a renamed copy of a file takes: no extension, the name upper-cased,
# and an SDS archive's.
RENAMED = ("renamed", None, "XX.STA.00.HHZ.D.2020.001")
# Files a detector earlier in the order asks dascore about where their name
# does not put their own reader first: netCDF wrote this one, so the netCDF
# reader's detector cannot rule it out natively.
ASKED = {"silixa_h5_ingv_1.h5"}


def _equal(a, b) -> bool:
    """Values alike, NaN like NaN and a tuple like its items."""
    if isinstance(a, tuple) or isinstance(b, tuple):
        return isinstance(a, tuple) and isinstance(b, tuple) and a == b
    return bool(a == b) or (a != a and b != b)


def _same_values(a, b) -> bool:
    """Attrs alike, name by name."""
    return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)


def _same_attrs(rust, patch, form, complete):
    """Complete attrs are the validated ones, in order (TDMS's in any, as
    its reader keeps them in set order); raw ones agree on every field but
    those the class converts.
    """
    stated = patch.attrs.model_dump()
    assert rust["complete"] == complete
    if complete:
        assert _same_values(rust["attrs"], stated)
        if form != "TDMS":
            assert list(rust["attrs"]) == list(stated)
    for name, value in rust["attrs"].items():
        _same_attr(name, value, stated, None if complete else form)


def _same_data_units(value, stated):
    """Data units the quantity dascore parses, or prose it keeps elsewhere."""
    try:
        return get_quantity(value) == get_quantity(stated["data_units"])
    except UndefinedUnitError:
        return stated["data_units"] is None and value in stated.values()


def _same_attr(name, value, stated, form):
    """An attr as validated: of raw attrs of a form, dropped where its class
    drops it, and data units the same quantity where it parses them.
    """
    if name in DROPPED.get(form, ()):
        assert name not in stated, name
    elif name == "data_units" and name in CONVERTED.get(form, ()):
        assert _same_data_units(SPELLED.get(value, value), stated)
    elif name not in CONVERTED.get(form, ()):
        assert name in stated, name
        assert _equal(value, stated[name]), (name, value, stated[name])


def _same_units(rust, coord, complete):
    """The units stated, as dascore spells them."""
    assert rust == get_quantity_str(coord.units)


def _same_coords(rust, patch, complete):
    """Each coordinate's dims, values, step and units, in order."""
    coords = patch.coords
    assert list(rust["coords"]) == list(coords.coord_map)
    for name, coord in coords.coord_map.items():
        made = rust["coords"][name]
        values = np.asarray(coord.values)
        assert made["dims"] == coords.dim_map[name]
        assert made["values"].dtype == values.dtype
        nan = values.dtype.kind in "fmM"
        assert np.array_equal(made["values"], values, equal_nan=nan)
        assert _equal(made["step"], coord.step)
        _same_units(made["units"], coord, complete)


def _native(array):
    """An array in native byte order, C-ordered."""
    array = np.asarray(array)
    return np.ascontiguousarray(array.astype(array.dtype.newbyteorder("=")))


def _same_read(path, complete=True):
    """The Rust API's read of a file is dasrust's, which reads it natively."""
    found = []
    decoded, _ = counted(lambda: found.extend(dasrust.read(path)))
    assert decoded, "dasrust reads the file natively"
    made = API.read(path)
    form = dasrust.get_format(path)[0]
    assert len(made) == len(found)
    for rust, patch in zip(made, found, strict=True):
        assert rust["dims"] == patch.dims
        assert rust["shape"] == patch.shape
        stated = _native(patch.data)
        assert np.dtype(rust["dtype"]) == stated.dtype
        if rust["data"] is None:
            # text, flags and times, which the hooks do not return
            assert stated.dtype.kind in "SbmM"
        else:
            assert rust["data"].tobytes() == stated.tobytes()
        _same_coords(rust, patch, complete)
        _same_attrs(rust, patch, form, complete)


def _same_bytes(path, raw):
    """A file's bytes, with no file, give the patches a read of it gives, all
    but the ids made of its path and time, or are refused as it is; the kind
    of error, if any.
    """

    def found(read, *args):
        try:
            return read(*args)
        except ValueError as error:
            kind, message = error.args
            return kind, message.replace(str(path), path.name)

    stored, made = found(API.read, path), found(API.read_bytes, path.name, raw)
    if isinstance(stored, tuple) or isinstance(made, tuple):
        assert made == stored
        return stored[0]
    assert len(made) == len(stored)
    stated = lambda attrs: {k: v for k, v in attrs.items() if k[-3:] != "_id"}  # noqa: E731
    for a, b in zip(made, stored, strict=True):
        assert _same_values(stated(a["attrs"]), stated(b["attrs"]))
        for key in ("dims", "shape", "dtype", "complete"):
            assert a[key] == b[key]
        assert (a["data"] is None) == (b["data"] is None)
        assert a["data"] is None or a["data"].tobytes() == b["data"].tobytes()
        assert list(a["coords"]) == list(b["coords"])
        for name, coord in a["coords"].items():
            other = b["coords"][name]
            assert coord["values"].tobytes() == other["values"].tobytes()
            for key in ("dims", "units", "step"):
                assert _equal(coord[key], other[key])


# Every extension a reader prefers.
PREFERRED = sorted(
    {e for io in FiberIO.manager.yield_fiberio() for e in io.preferred_extensions}
)


# A script run in a process of its own, as it lowers the open-file limit
# to that many past the descriptors open: it finds and loads every file in
# a folder, opening as many more files as it may between, if asked to.
UNDER_LIMIT = """
import os, resource, sys
from pathlib import Path
from dasrust import _engine

folder, room, fill = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "fill"
top = max(int(fd) for fd in os.listdir("/proc/self/fd"))
_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (top + room, hard))
held = []


def between():
    while fill:
        try:
            held.append(open(os.devnull))
        except OSError:
            return


try:
    paths = sorted(Path(folder).iterdir())
    print(len(_engine._rust_api.load_all(paths, fill, between)))
except ValueError as error:
    print(error.args[0])
"""


def _under_limit(folder, room, fill):
    """What the script prints: the patches loaded, or the error's kind."""
    script = [sys.executable, "-c", UNDER_LIMIT, str(folder), str(room)]
    done = subprocess.run([*script, fill], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _write_mseed(path, case):
    path.write_bytes(MSEED[case]())
    return path


class TestTables:
    """The tables reads follow are dascore's at the pin."""

    def test_readers(self):
        """Every reader, in detection order, with its preferred extensions
        and default snap.
        """
        order = FiberIO.manager.yield_fiberio(input_type="file")
        stated = [
            (io.name, io.version, tuple(io.preferred_extensions), _default_snap(io))
            for io in map(type, order)
        ]
        assert API.readers() == stated

    @pytest.mark.parametrize("extension", [None, "xyz", "SAC", "H5", *PREFERRED])
    def test_order(self, extension):
        """The detection order of a file of each extension."""
        order = FiberIO.manager.yield_fiberio(extension=extension, input_type="file")
        assert API.order(extension) == [(io.name, io.version) for io in order]

    def test_base_attrs(self):
        """`PatchAttrs`' fields, in order, and their defaults."""
        fields = dc.PatchAttrs.model_fields.items()
        stated = {n: f.get_default(call_default_factory=True) for n, f in fields}
        assert list(API.base_attrs().items()) == list(stated.items())

    def test_defaults(self):
        """The config reads take is dascore's default."""
        config = dc.get_config()
        stated = (config.max_shift, str(config.max_shift), config.max_index_runs)
        assert API.defaults() == stated


class TestRegistry:
    """The registry files the Rust API reads, and those it does not."""

    @pytest.mark.parametrize("name", sorted(NATIVE))
    def test_read(self, name):
        """Read as dasrust reads it natively."""
        _same_read(fetch(name), NATIVE[name])

    @pytest.mark.parametrize("name", sorted(NOT_READ))
    def test_not_read(self, name):
        """Refused, as dasrust's kernels refuse it or have none for it."""
        with pytest.raises(ValueError) as raised:
            API.read(fetch(name))
        assert raised.value.args[0] == NOT_READ[name]

    def test_every_native_file_is_listed(self):
        """Every registry file detected natively, by the bindings and by the
        Rust API, is read or refused above.
        """
        detected = [n for n in fetcher.registry if _engine.native_format(fetch(n))]
        assert set(detected) == set(NATIVE) | set(NOT_READ)
        found = {n: _rust_format(fetch(n)) for n in fetcher.registry}
        assert {n for n, f in found.items() if isinstance(f, tuple)} == set(detected)

    @pytest.mark.parametrize("name", ["aragon_netcdf_1.h5", "xdas_netcdf.nc"])
    def test_only_dascore_tells(self, name):
        """A file a detector cannot judge without dascore is refused, with why."""
        with pytest.raises(ValueError, match="was not read: a netCDF file") as raised:
            API.get_format(fetch(name))
        assert raised.value.args[0] == "Unsupported"


class TestScan:
    """A scan gives a read's patches, reading no data."""

    @pytest.mark.parametrize("name", sorted(NATIVE))
    def test_scan(self, name):
        """Each patch's coordinates and attrs as a read gives them, its
        data never loaded; the attrs a dasrust scan summarizes.
        """
        path = fetch(name)
        found = []
        _, read = counted(lambda: found.extend(API.scan(path)))
        assert not read
        made = API.read(path)
        assert len(found) == len(made)
        summaries = dasrust.scan(path)
        for scanned, rust, summary in zip(found, made, summaries, strict=True):
            assert not scanned["loaded"]
            assert _same_values(scanned["attrs"], rust["attrs"])
            for coord_name, coord in scanned["coords"].items():
                stated = rust["coords"][coord_name]
                assert coord["dims"] == stated["dims"]
                assert coord["values"].tobytes() == stated["values"].tobytes()
            if rust["complete"]:
                assert _same_values(scanned["attrs"], summary.attrs.model_dump())

    @pytest.mark.parametrize("name", sorted(NATIVE))
    def test_scanned_loads(self, name):
        """A scanned patch loads the data a read gives, opening its file."""
        path = fetch(name)
        loaded = API.load_all([path], scanned=True)
        for scanned, rust in zip(loaded, API.read(path), strict=True):
            if rust["data"] is None:
                assert scanned["data"] is None
            else:
                assert scanned["data"].tobytes() == rust["data"].tobytes()


class TestBytes:
    """A file's bytes give what `read` gives of the file: `dasrust::read_bytes`."""

    @pytest.mark.parametrize("name", sorted(set(NATIVE) | set(NOT_READ)))
    def test_registry(self, name):
        """Each registry file, or why it is not read."""
        path = Path(fetch(name))
        _same_bytes(path, path.read_bytes())

    @pytest.mark.parametrize("name", ["aragon_netcdf_1.h5", "xdas_netcdf.nc"])
    def test_only_dascore_tells(self, name):
        """A format only dascore tells is refused, and the error says so."""
        path = Path(fetch(name))
        assert _same_bytes(path, path.read_bytes()) == "Unsupported"

    @pytest.mark.parametrize("case", sorted(MSEED))
    def test_mseed(self, tmp_path, case):
        """Each written MiniSEED file."""
        path = _write_mseed(tmp_path / f"{case}.mseed", case)
        _same_bytes(path, path.read_bytes())

    @pytest.mark.parametrize("case", sorted(SAC))
    def test_sac(self, tmp_path, case):
        """Each written SAC file."""
        path = SAC[case](tmp_path / f"{case}.sac")
        _same_bytes(path, path.read_bytes())

    @pytest.mark.parametrize("case", sorted(ARROW))
    def test_arrow(self, tmp_path, case):
        """Each Arrow patch dascore writes."""
        path = ARROW[case](tmp_path / "x.arrow")
        _same_bytes(path, path.read_bytes())

    @pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
    def test_arrow_of_other_sizes(self, tmp_path, compression):
        """A message of 200 samples is refused where its document states a
        terabyte of them, its batch too, or its batch fewer than there are.
        """
        blank = {"time": get_coord(shape=(40,)), "distance": get_coord(shape=(5,))}
        doc, values = ARROW_FILES.parts(ARROW_FILES.patch_of(**blank), tmp_path)

        def message(edits):
            path = tmp_path / "x.arrows"
            raw = ARROW_FILES.made(path, doc, values, compression=compression)
            raw = raw.read_bytes()
            for old, new in edits.items():
                assert struct.pack("<q", old) in raw
                raw = raw.replace(struct.pack("<q", old), struct.pack("<q", new))
            return raw

        assert API.read_bytes("x", message({}))[0]["shape"] == (40, 5)
        refused = [message({800: stated}) for stated in (0, 799, -2)]
        doc["shape"] = [2**20, 2**18]
        for name, n in zip(doc["dims"], doc["shape"], strict=True):
            coord = doc["coords"][name]
            coord["shape"] = coord["runs"][0]["shape"] = [n]
        refused += [message({}), message({200: 2**38, 800: 2**40})]
        why = "cut short|below zero|(values|bytes) where|Unable to allocate"
        for raw in refused:
            with pytest.raises(ValueError, match=why):
                API.read_bytes("x", raw)

    @pytest.mark.parametrize("name", sorted(NATIVE))
    def test_damaged(self, tmp_path, name):
        """Each registry file cut off, and with bytes changed, most of them
        in its first part, where a file states what it holds.
        """
        raw = Path(fetch(name)).read_bytes()
        rng = np.random.default_rng(len(raw))
        path = tmp_path / name
        for at in (len(raw) * rng.random(6) ** 3).astype(int):
            path.write_bytes(raw[:at])
            _same_bytes(path, raw[:at])
            changed = bytearray(raw)
            for near in np.minimum(at + rng.integers(0, 64, 4), len(raw) - 1):
                changed[near] ^= int(rng.integers(1, 256))
            path.write_bytes(changed)
            _same_bytes(path, bytes(changed))


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="lists open files")
class TestLoads:
    """Loads hold a bounded number of files open, and say why one failed."""

    def test_files_held_are_bounded(self, tmp_path):
        """Patches of many more files than may be open all read and load."""
        raw = MSEED[sorted(MSEED)[0]]()
        for i in range(400):
            (tmp_path / f"{i:03}.mseed").write_bytes(raw)
        each = len(API.scan(tmp_path / "000.mseed"))
        assert _under_limit(tmp_path, 200, "read") == str(400 * each)

    def test_a_file_not_opened_is_io(self, tmp_path):
        """A scanned patch whose file cannot be opened again: Io."""
        _write_mseed(tmp_path / "one.mseed", sorted(MSEED)[0])
        assert _under_limit(tmp_path, 50, "fill") == "Io"

    def test_a_path_not_utf8_is_unsupported(self, tmp_path):
        """Refused as it is read, rather than loaded from another name."""
        name = os.path.join(os.fsencode(tmp_path), b"\xff.mseed")
        try:
            _write_mseed(Path(os.fsdecode(name)), sorted(MSEED)[0])
        except OSError:
            pytest.skip("the file system takes no such name")
        for find in (API.read, API.scan):
            with pytest.raises(ValueError, match="not UTF-8") as error:
                find(os.fsdecode(name))
            assert error.value.args[0] == "Unsupported"

    def test_a_record_not_decoded_is_declined(self, tmp_path):
        """A file whose samples do not decode, found as it reads: Declined."""
        raw = bytearray(MSEED[sorted(MSEED)[0]]())
        raw[100:104] = b"\x7f\x00\x00\x01"
        path = tmp_path / "broken.mseed"
        path.write_bytes(bytes(raw))
        for load in (API.read, lambda p: API.load_all([p], scanned=True)):
            with pytest.raises(ValueError, match="only decoded") as error:
                load(path)
            assert error.value.args[0] == "Declined"


class TestWritten:
    """The MiniSEED, SAC and Arrow files `tests/io` writes, read as dasrust
    reads them, with complete attrs.
    """

    @pytest.mark.parametrize("case", sorted(MSEED))
    def test_mseed(self, tmp_path, case):
        """Each written MiniSEED file."""
        path = _write_mseed(tmp_path / f"{case}.mseed", case)
        _same_read(path)

    @pytest.mark.parametrize("case", sorted(SAC))
    def test_sac(self, tmp_path, case):
        """Each written SAC file."""
        path = SAC[case](tmp_path / f"{case}.sac")
        _same_read(path)

    @pytest.mark.parametrize("case", sorted(ARROW))
    def test_arrow(self, tmp_path, case):
        """Each Arrow patch dascore writes."""
        path = ARROW[case](tmp_path / "x.arrow")
        _same_read(path, case not in RAW_ARROW)


class TestEdited:
    """H5Simple files of edited attrs, complete where `PatchAttrs` holds
    each as stated.
    """

    @pytest.mark.parametrize("case", sorted(H5SIMPLE))
    def test_h5simple(self, tmp_path, case):
        """Each edit dasrust reads natively."""
        name, edits, _ = H5SIMPLE[case]
        path = edited(tmp_path, name, *edits)
        _same_read(path, case not in RAW_EDITS)

    @pytest.mark.parametrize("case", sorted(STAMPED))
    def test_stamped(self, tmp_path, case):
        """Ids stamped from what the file states, the names stamped from
        dropped, complete.
        """
        edits = [set_attr("/", n, v) for n, v in STAMPED[case].items()]
        path = edited(tmp_path, "h5_simple_2.h5", *edits)
        made = API.read(path)[0]
        assert not {"_stored_origin_id", "_snapped_dims"} & set(made["attrs"])
        if case not in MINTED:
            _same_read(path)
            return
        minted = [dasrust.read(path)[0].attrs.model_dump() for _ in range(2)]
        assert minted[0]["data_id"] != minted[1]["data_id"]
        assert (made["complete"], made["attrs"]["data_id"]) == (False, "")
        rest = lambda attrs: {k: v for k, v in attrs.items() if k != "data_id"}  # noqa: E731
        assert _same_values(rest(made["attrs"]), rest(minted[0]))

    @pytest.mark.parametrize("name", sorted(PACKED))
    def test_own_field_of_an_array(self, tmp_path, name):
        """Raw, where dasrust validates the array as it is, or refuses it."""
        path = edited(tmp_path, "h5_simple_2.h5", set_attr("/", name, PACKED[name]))
        made = API.read(path)[0]
        assert not made["complete"]
        try:
            stated = dasrust.read(path)[0].attrs
        except ValidationError:
            return
        assert stated.get(name) != made["attrs"].get(name)

    def test_coordinate_units_are_spelled_as_dascore_spells_them(self, tmp_path):
        """A coordinate's units in another spelling read as dascore's."""
        x = lambda h5: h5["x"].attrs.__setitem__("units", "meters")  # noqa: E731
        path = edited(tmp_path, "PoroTomo_iDAS_1.h5", x)
        assert API.read(path)[0]["coords"]["x"]["units"] == "m"
        _same_read(path)

    def test_swapped_numbers_load_native(self, tmp_path):
        """Numbers stored big-endian load in native order, where dascore
        keeps the file's (docs/deviations.md).
        """
        swapped = lambda h5: replace("data", h5["data"][()].astype(">f4"))(h5)  # noqa: E731
        path = edited(tmp_path, "h5_simple_2.h5", swapped)
        patch = dasrust.read(path)[0]
        made = API.read(path)[0]
        assert (patch.dtype, made["dtype"]) == (np.dtype(">f4"), "float32")
        assert made["data"].tobytes() == _native(patch.data).tobytes()


class TestDeclined:
    """A file its kernel declines says why, in a sentence."""

    def test_positions_whose_span_wraps(self, tmp_path):
        """AP Sensing positions in int16 whose span int16 cannot hold."""
        path = edited(tmp_path, "ap_sensing_1.hdf5", *AP_WRAP)
        with pytest.raises(ValueError) as error:
            API.read(path)
        why = "positions whose span wraps"
        assert error.value.args == ("Declined", f"{path} was not read: {why}.")


def _renamed(path, tmp_path, name):
    """A link to a file under another name, its own upper-cased for None, in
    a folder of its own, where a filesystem blind to case finds no file of
    that name already.
    """
    link = tmp_path / "renamed" / (name or path.name.upper())
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(path)
    return link


def _dascore_format(path):
    """The format dascore finds a file is in; None where no reader claims it."""
    try:
        return tuple(dc.get_format(path))
    except UnknownFiberFormatError:
        return None


def _rust_format(path):
    """The Rust API's format of a file, or the kind of error it raises."""
    try:
        return API.get_format(path)
    except ValueError as error:
        return error.args[0]


# The registry files of formats the Rust API does not read.
OTHERS = sorted(set(fetcher.registry) - set(NATIVE) - set(NOT_READ))


class TestDetection:
    """Files renamed as archives name them are found as dascore finds them,
    and no example file of a format with no detector here as another.
    """

    @pytest.mark.parametrize("name", RENAMED)
    @pytest.mark.parametrize("fixture", sorted(NATIVE))
    def test_registry(self, tmp_path, fixture, name):
        """Each registry file read natively; refused where a netCDF
        detector asks first.
        """
        path = _renamed(Path(fetch(fixture)), tmp_path, name)
        if fixture not in ASKED:
            assert API.get_format(path) == tuple(dc.get_format(path))
            return
        with pytest.raises(ValueError) as raised:
            API.get_format(path)
        assert raised.value.args[0] == "Unsupported"

    @pytest.mark.parametrize("name", RENAMED)
    @pytest.mark.parametrize("case", sorted(MSEED))
    def test_mseed(self, tmp_path, case, name):
        """Each written MiniSEED file."""
        path = _write_mseed(tmp_path / f"{case}.mseed", case)
        path = _renamed(path, tmp_path, name)
        assert API.get_format(path) == tuple(dc.get_format(path))

    @pytest.mark.parametrize("name", RENAMED)
    @pytest.mark.parametrize("case", sorted(SAC))
    def test_sac(self, tmp_path, case, name):
        """Each written SAC file."""
        path = _renamed(SAC[case](tmp_path / f"{case}.sac"), tmp_path, name)
        assert API.get_format(path) == tuple(dc.get_format(path))

    @pytest.mark.parametrize("name", RENAMED)
    @pytest.mark.parametrize("case", ["along_exact", "attrs"])
    def test_arrow(self, tmp_path, case, name):
        """An Arrow file and a stream."""
        path = _renamed(ARROW[case](tmp_path / f"{case}.arrow"), tmp_path, name)
        assert API.get_format(path) == tuple(dc.get_format(path))

    @pytest.mark.parametrize("name", ["", *RENAMED])
    @pytest.mark.parametrize("fixture", OTHERS)
    def test_others(self, tmp_path, fixture, name):
        """A registry file the Rust API does not read, as named and
        renamed: none, refused, or found as dascore finds it.
        """
        path = Path(fetch(fixture))
        path = _renamed(path, tmp_path, name) if name != "" else path
        found = _rust_format(path)
        refused = found in (None, "Unsupported")
        assert refused or found == _dascore_format(path)
