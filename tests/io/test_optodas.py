"""
The native OptoDAS kernel reads as dascore's reader does.

Every OptoDAS file of the test data (versions 7 and 8), and layouts an
editor made (no storage scale, other data dtypes, a later version, the
version 7 experiment name, channels off their grid), through `get_format`,
`scan`, `scan_to_df`, `read` and spools, against dascore, natively; the
scaled data in numpy's arithmetic.
"""

import shutil

import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from parity import alike, counted, directory

REGISTRY = ["opto_das_1.hdf5", "decimated_optodas.hdf5", "opto_das_v7_1.hdf5"]


def _copy(tmp_path, name, edit):
    """A copy of a registry file with `edit(h5)` applied."""
    path = tmp_path / f"edited_{name}"
    shutil.copy(fetch(name), path)
    with h5py.File(path, "a") as h5:
        edit(h5)
    return path


def _retyped(dtype):
    def edit(h5):
        data = h5["data"][()]
        del h5["data"]
        h5.create_dataset("data", data=(data * 3).astype(dtype))

    return edit


def _no_scale(h5):
    del h5["header/dataScale"]


def _version(h5):
    del h5["fileVersion"]
    h5["fileVersion"] = np.int64(10)


def _jittered_channels(h5):
    node = h5["header/channels"]
    values = node[()]
    values[len(values) // 2 :] += 1
    node[...] = values


def _gapped_channels(h5):
    node = h5["header/channels"]
    values = node[()]
    values[len(values) // 2 :] += (values[1] - values[0]) * 3
    node[...] = values


def _float_scale(h5):
    del h5["header/dataScale"]
    h5["header/dataScale"] = np.float32(0.25)


EDITS = {
    "int32": ("opto_das_1.hdf5", _retyped("int32")),
    "float64": ("opto_das_1.hdf5", _retyped("float64")),
    "uint8": ("opto_das_1.hdf5", _retyped("uint8")),
    "no_scale": ("opto_das_1.hdf5", _no_scale),
    "version_10": ("opto_das_1.hdf5", _version),
    "jittered_channels": ("decimated_optodas.hdf5", _jittered_channels),
    "gapped_channels": ("decimated_optodas.hdf5", _gapped_channels),
    "float32_scale": ("decimated_optodas.hdf5", _float_scale),
}


class TestRegistry:
    """Every OptoDAS file of the test data reads natively, as dascore's."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_parity(self, name):
        """Detection, scans, reads and rows equal dascore's, natively."""
        alike(fetch(name))

    @pytest.mark.parametrize("name", REGISTRY)
    def test_snapped(self, name):
        """Channels put on a grid where `snap` names distance."""
        path = fetch(name)
        for snap in [True, "distance"]:
            decoded, _ = counted(lambda s=snap: both(lambda dc: dc.read(path, snap=s)))
            assert decoded

    def test_directory(self, tmp_path):
        """A directory of them, indexed and read by each library."""
        decoded, read = directory(tmp_path, [fetch(x) for x in REGISTRY])
        assert decoded >= len(REGISTRY) and read


class TestEdited:
    """Layouts an editor made read as dascore's, natively."""

    @pytest.mark.parametrize("edit", sorted(EDITS))
    def test_edited(self, tmp_path, edit):
        """Detection, scans, reads and rows equal dascore's."""
        name, how = EDITS[edit]
        path = _copy(tmp_path, name, how)
        alike(path)
        both(lambda dc: dc.read(path, snap=True))


class TestFill:
    """Windows of the scaled data read as dascore's, natively."""

    def test_windows(self):
        """At the edges, inside and empty."""
        path = fetch("opto_das_1.hdf5")
        cases = [
            {"time": (0, 5)},
            {"time": (1000, 1100), "distance": (3, 9)},
            {"time": (19_990, 20_000), "distance": (540, 550)},
            {"time": (100, 100)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (100, 100)}
