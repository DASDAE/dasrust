"""
The D4b counterpart review's findings, each read as dascore reads it.
"""

import os
import shutil
from pathlib import Path

import h5py
import numpy as np
from dascore.utils.downloader import fetch

import dasrust
from boundary import both


def _copy(tmp_path, name, edit):
    path = tmp_path / name
    shutil.copy(fetch(name), path)
    with h5py.File(path, "a") as h5:
        edit(h5)
    return path


class TestFebusOverlap:
    """A float32 overlap is worked in float32, as numpy works it."""

    def test_float32_overlap(self, tmp_path):
        """The kept rows of each block are dascore's."""

        def edit(h5):
            source = h5[next(iter(h5))]["Source1"]
            zone = source[next(n for n in source if n != "time")]
            zone.attrs["BlockOverlap"] = np.array([95.34884], dtype="float32")

        path = _copy(tmp_path, "febus_1.h5", edit)
        both(lambda dc: dc.read(path, time=(20, 24), distance=(100, 101), samples=True))


class TestRelativeRows:
    """A row named by a relative path reads its file wherever the process is."""

    def test_after_chdir(self, tmp_path, monkeypatch):
        """The row's data, read after a change of directory, are the file's."""
        path = Path(shutil.copy(fetch("opto_das_1.hdf5"), tmp_path / "x.hdf5"))
        monkeypatch.chdir(tmp_path)
        patch = dasrust.spool(path.name)[0]
        expected = dasrust.read(path)[0].data
        monkeypatch.chdir(os.path.dirname(os.getcwd()))
        assert np.array_equal(patch.data, expected)
        assert Path(patch._source.path).is_absolute()


class TestOptoDASChannels:
    """Channels times a float32 step keep numpy's float32."""

    def test_float32_step(self, tmp_path):
        """The distance labels are dascore's, dtype and all."""

        def edit(h5):
            channels = h5["header/channels"][()].astype("int16")
            del h5["header/channels"]
            h5["header/channels"] = channels
            key = "header/dimensionRanges/dimension1/unitScale"
            del h5[key]
            h5[key] = np.float32(0.1)

        path = _copy(tmp_path, "opto_das_1.hdf5", edit)
        both(lambda dc: dc.read(path, time=(0, 1), samples=True))


class TestOffsets:
    """A UTC offset pandas refuses is refused."""

    def test_out_of_range_offset(self, tmp_path):
        """The read raises dascore's error."""

        def edit(h5):
            h5["DAS"].attrs["PartStartTime"] = "2024-01-01T00:00:00+25:00"

        path = _copy(tmp_path, "prodml_flat_1.h5", edit)
        both(lambda dc: dc.read(path))
