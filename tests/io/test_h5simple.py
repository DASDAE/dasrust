"""
The native H5Simple kernel reads as dascore's reader does.

Every H5Simple file of the test data, and layouts an editor made (root
attrs in the order the reader's set gives them, attrs `drop_unheld_attrs`
skips or holds, dims stated as text or names, more root arrays, some of
one length, units moved to the data units or kept, data units in prose,
times relative to an unstated origin or in CF units, integer or jittered
times, the format's own attrs, two data arrays, chunked data, a file cut
short), through `get_format`, `scan`, `scan_to_df`, `read` and spools,
against dascore; native where the kernel reads the file, dascore's
results where it declines.
"""

from pathlib import Path

import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch

import dasrust
from boundary import both
from h5edits import edited, rechunk, replace, set_attr, truncated
from parity import alike, counted, directory

ONE, TWO = "h5_simple_1.h5", "h5_simple_2.h5"
FUZZ = Path(__file__).parents[1] / "data" / "fuzz"
REGISTRY = [ONE, TWO]


def _root(name, value):
    return set_attr("/", name, value)


def _array(name, value):
    def edit(h5):
        h5.create_dataset(name, data=value)

    return edit


def _jittered(h5):
    values = h5["time"][()]
    values[len(values) // 2 :] += 0.004
    h5["time"][...] = values


def _many(h5):
    for name in ["zeta", "alpha", "mid", "beta", "gamma", "omega", "tag"]:
        h5.attrs[name] = name


# edit -> (file, edits, native)
EDITS = {
    "many_attrs": (TWO, [_many], True),
    "array_attr": (TWO, [_root("wiggles", np.array([1, 2, 3]))], True),
    "one_element_attr": (TWO, [_root("gain", np.array([5.0]))], True),
    "bytes_attr": (TWO, [_root("station", np.bytes_(b"UU1"))], True),
    "dims_text": (TWO, [_root("dims", "distance,time")], True),
    "dims_names": (TWO, [_root("dims", np.array([b"distance", b"time"]))], True),
    "dims_empty": (TWO, [_root("dims", "")], True),
    "dims_number": (TWO, [_root("dims", np.int64(2))], False),
    "same_length": (TWO, [_array("depth", np.arange(100.0))], True),
    "other_2d": (TWO, [_array("grid", np.ones((100, 2)))], False),
    "units_parse": (TWO, [_root("units", "m/s")], True),
    "units_prose": (TWO, [_root("units", "same as input")], True),
    "data_units": (TWO, [_root("data_units", "strain")], True),
    # units dascore never parses beside data units, which would warn
    "units_beside_data_units": (
        TWO,
        [_root("units", "m (1e-7)"), _root("data_units", "strain")],
        True,
    ),
    "data_units_prose": (TWO, [_root("data_units", "same as input DAS")], False),
    "cf_times": (TWO, [set_attr("time", "units", "seconds since 2020-01-01")], False),
    "seconds_times": (TWO, [set_attr("time", "units", "s")], True),
    "int_times": (
        TWO,
        [lambda h5: replace("time", (h5["time"][()] * 1).astype(np.int64))(h5)],
        False,
    ),
    "jittered": (TWO, [_jittered], True),
    "format_attrs": (TWO, [_root("format", "h5simple"), _root("path", "x")], True),
    "chunked": (ONE, [rechunk("raw", chunks=(50, 25), compression="gzip")], True),
}


def _cube(path, others):
    """A file of a (4, 5, 30) array, its times and the `others` arrays."""
    with h5py.File(path, "w") as h5:
        h5["data"] = np.arange(600, dtype=np.float32).reshape(4, 5, 30)
        h5["time"] = 1.7e9 + np.arange(30) / 50
        for name, values in others.items():
            h5[name] = values
    return path


class TestRegistry:
    """Every H5Simple file of the test data reads natively, as dascore's."""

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

    @pytest.mark.parametrize("edit", sorted(EDITS))
    def test_edited(self, tmp_path, edit):
        """Detection, scans, reads and rows equal dascore's."""
        name, edits, native = EDITS[edit]
        path = edited(tmp_path, name, *edits)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert bool(decoded) is native, edit
        alike(path, native=native)
        both(lambda dc: dc.read(path, snap=False))

    def test_arrays_by_length(self, tmp_path):
        """More root arrays name more dims, in the order the reader's set
        gives them.
        """
        others = {"a": np.arange(4), "b": np.arange(5.0) * 2}
        path = _cube(tmp_path / "cube.h5", others)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert decoded
        alike(path)

    @pytest.mark.parametrize(
        "edit",
        [
            _root("time_units", "seconds relative to catalog origin time"),
            _root("dims", "time,distance"),
        ],
        ids=["relative_times", "dims_swapped"],
    )
    def test_declined(self, tmp_path, edit):
        """Times relative to an unstated origin, and dims that do not shape
        the data, are dascore's to read.
        """
        path = edited(tmp_path, TWO, edit)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert not decoded
        for call in [lambda dc: dc.scan_to_df(path), lambda dc: dc.read(path)]:
            both(call)

    def test_two_data_arrays(self, tmp_path):
        """A file with both data arrays is dascore's to refuse."""
        path = edited(tmp_path, ONE, _array("data", np.ones((200, 100))))
        with pytest.warns(UserWarning, match="exactly one data node"):
            decoded, _ = counted(lambda: dasrust.scan(path))
        assert not decoded

    @pytest.mark.parametrize("name", REGISTRY)
    def test_truncated(self, tmp_path, name):
        """A file cut short is dascore's to read."""
        path = truncated(tmp_path, name)
        decoded, read = counted(lambda: both(lambda dc: dc.scan(path)))
        assert (decoded, read) == (0, 0)
        both(lambda dc: dc.read(path))


class TestStatedSizes:
    """Sizes a file states but does not hold are dascore's to read."""

    def test_a_dimension_past_its_maximum(self):
        """A dataspace whose dimension exceeds its stated maximum, which
        libhdf5 refuses to open (a fuzzer's file), so dascore's reader
        finds no data node.
        """
        path = FUZZ / "h5simple_channels.h5"
        with pytest.warns(UserWarning, match="exactly one data node"):
            decoded, _ = counted(lambda: dasrust.scan(path))
        assert not decoded

    def test_unwritten_channels_past_the_file(self, tmp_path):
        """2**16 channels, none of them written: 31 MB of data a 6 KB file
        could not hold, so no labels are made for them natively.
        """
        path = tmp_path / "unwritten.h5"
        with h5py.File(path, "w") as h5:
            shape, chunks = (4, 1 << 16, 30), (1, 1, 30)
            h5.create_dataset("data", shape, "f4", chunks=chunks, maxshape=(None,) * 3)
            h5["time"] = 1.7e9 + np.arange(30) / 50
            h5["distance"] = np.arange(4.0)
            h5.attrs["dims"] = "distance,channel,time"
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert not decoded

    def test_compressed_channels_within_the_file(self, tmp_path):
        """2**22 channels of zeros in one gzip chunk: a 16 KB file holding
        every sample, read natively.
        """
        path = tmp_path / "zeros.h5"
        with h5py.File(path, "w") as h5:
            zeros = np.zeros((1 << 22, 2), "u1")
            h5.create_dataset("data", data=zeros, compression="gzip")
            h5["time"] = 1.7e9 + np.arange(2) / 50
            h5.attrs["dims"] = "channel,time"
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert decoded


class TestFill:
    """Windows of the stored data read as dascore's, natively."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_windows(self, name):
        """At the edges, inside and empty."""
        path = fetch(name)
        cases = [
            {"time": (0, 5)},
            {"time": (10, 150), "distance": (3, 90)},
            {"time": (199, 200)},
            {"time": (7, 7)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (7, 7)}
