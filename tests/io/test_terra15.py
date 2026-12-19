"""
The native Terra15 kernel reads as dascore's reader does.

Every Terra15 file of the test data (versions 4, 5 and 6, and an unfinished
one whose trailing rows were never written), and layouts an editor made (no
GPS times, an unfinished version 5 file, an unknown version, times off
their grid, a chunked version 4 layout), through `get_format`, `scan`,
`scan_to_df`, `read` and spools, against dascore; native where the kernel
reads the file, dascore's results where it declines.
"""

import shutil

import dascore as dc
import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from parity import alike, counted, directory

REGISTRY = [
    "terra15_das_1_trimmed.hdf5",
    "terra15_das_unfinished.hdf5",
    "terra15_v5_test_file.hdf5",
    "terra15_v6_test_file.hdf5",
]
V5 = "terra15_v5_test_file.hdf5"


def _copy(tmp_path, name, edit):
    """A copy of a registry file with `edit(h5)` applied."""
    path = tmp_path / f"edited_{name}"
    shutil.copy(fetch(name), path)
    with h5py.File(path, "a") as h5:
        edit(h5)
    return path


class TestRegistry:
    """Every Terra15 file of the test data reads natively, as dascore's."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_parity(self, name):
        """Detection, scans, reads and rows equal dascore's, natively."""
        alike(fetch(name))

    def test_directory(self, tmp_path):
        """A directory of them, indexed and read by each library."""
        decoded, read = directory(tmp_path, [fetch(x) for x in REGISTRY])
        assert decoded >= len(REGISTRY) and read


def _posix_only(h5):
    del h5["data_product/gps_time"]


def _unfinished(h5):
    for name in ("gps_time", "posix_time"):
        node = h5[f"data_product/{name}"]
        values = node[()]
        values[-700:] = 0
        node[...] = values


def _jittered(h5):
    node = h5["data_product/gps_time"]
    values = node[()]
    values[len(values) // 2 :] += 0.01
    node[...] = values


def _unknown_version(h5):
    h5.attrs["file_version"] = np.int64(7)


# Edits of the version 5 file: each reads as dascore's, native where the
# kernel reads it.
EDITS = {
    "posix_only": (_posix_only, True),
    "unfinished": (_unfinished, True),
    "jittered": (_jittered, True),
    "unknown_version": (_unknown_version, False),
}


class TestEdited:
    """Layouts an editor made read as dascore's."""

    @pytest.mark.parametrize("edit", sorted(EDITS))
    def test_edited(self, tmp_path, edit):
        """Detection, scans, reads and rows equal dascore's."""
        how, native = EDITS[edit]
        path = _copy(tmp_path, V5, how)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert bool(decoded) is native, edit
        if native:
            alike(path)

    def test_chunked_v4(self, tmp_path):
        """A version 4 layout of chunked data reads natively."""
        path = tmp_path / "chunked.hdf5"
        with h5py.File(fetch(REGISTRY[0])) as src, h5py.File(path, "w") as dst:
            for k, v in src.attrs.items():
                dst.attrs[k] = v
            for name in src:
                if name != "velocity":
                    src.copy(name, dst)
            group = dst.create_group("velocity")
            for k, v in src["velocity"].attrs.items():
                group.attrs[k] = v
            for name, node in src["velocity"].items():
                group.create_dataset(name, data=node[()], chunks=True)
        alike(path)


class TestFill:
    """Windows of the written rows read as dascore's, natively."""

    def test_windows(self):
        """Within, across chunks and at the written end."""
        path = fetch(V5)  # chunks of 515 rows
        cases = [
            {"time": (0, 5)},
            {"time": (500, 1600), "distance": (3, 9)},
            {"time": (2059, 2060)},
            {"distance": (42, 43)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read

    def test_unfinished_rows(self):
        """The unfinished file's written rows only, by every window."""
        path = fetch("terra15_das_unfinished.hdf5")
        rows = len(dc.read(path)[0].get_coord("time"))
        for select in [{"time": (rows - 3, rows)}, {"time": (0, rows)}]:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read
