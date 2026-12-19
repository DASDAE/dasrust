"""
The native Silixa H5 kernels read as dascore's reader does.

Every Silixa H5 file of the test data (the Acoustic layout, its Carina
netCDF-shell variant and its iDAS v2 variant), and layouts an editor made
(no GPS time, a blank host name, units that do not convert, a channel map
with holes, an unusable rate, times spelled otherwise), through
`get_format`, `scan`, `scan_to_df`, `read` and spools, against dascore;
native where the kernel reads the file, dascore's results where it
declines.
"""

import shutil

import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from parity import alike, counted, directory

V1, CARINA, IDAS2 = "silixa_h5_1.hdf5", "silixa_h5_ingv_1.h5", "silixa_h5_idas2_1.h5"
REGISTRY = [V1, CARINA, IDAS2]


def _copy(tmp_path, name, edit):
    """A copy of a registry file with `edit(h5)` applied."""
    path = tmp_path / f"edited_{name}"
    shutil.copy(fetch(name), path)
    with h5py.File(path, "a") as h5:
        edit(h5)
    return path


def _set(where, name, value):
    def edit(h5):
        node = h5 if where == "/" else h5[where]
        node.attrs[name] = value

    return edit


def _holed_map(h5):
    node = h5["ChannelMap"]
    values = node[()]
    mapped = np.flatnonzero(values >= 0)
    # move the last mapped channel two places on, leaving a hole
    last = mapped[-1]
    values[last + 2], values[last] = values[last], -1
    node[...] = values


# (file, edit, native)
EDITS = {
    "no_gps": (V1, _set("Acoustic", "GPSTimeStamp", ""), True),
    "blank_host": (V1, _set("Acoustic", "SystemInfomation.OS.HostName", " "), True),
    "odd_pulse": (V1, _set("Acoustic", "PulseWidth[ns]", "not a number"), True),
    "iso_time": (V1, _set("Acoustic", "GPSTimeStamp", "2023-09-22T18:29:26"), False),
    "idas2_no_host": (IDAS2, _set("raw_das_data", "host_name", ""), True),
    "carina_holes": (CARINA, _holed_map, True),
    "carina_no_rate": (CARINA, _set("/", "Samplerate", np.array([0.0])), False),
}


class TestRegistry:
    """Every Silixa H5 file of the test data reads natively, as dascore's."""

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
        name, how, native = EDITS[edit]
        path = _copy(tmp_path, name, how)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert bool(decoded) is native, edit
        alike(path, native=native)
        both(lambda dc: dc.read(path, snap=True))


class TestFill:
    """Windows of the stored data read as dascore's, natively."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_windows(self, name):
        """At the edges, inside and empty."""
        path = fetch(name)
        cases = [
            {"time": (0, 5)},
            {"time": (10, 20), "distance": (3, 9)},
            {"distance": (0, 1)},
            {"time": (7, 7)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (7, 7)}
