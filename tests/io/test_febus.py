"""
The native Febus kernels read as dascore's readers do.

Every Febus file of the test data (A1 zones of both versions, the G1 BSL
and MTX files, the T1 DTS files), and layouts an editor made (two zones, no
block rate, no zone version, a flat zone, labels off their grid), through
`get_format`, `scan`, `scan_to_df`, `read` and spools, against dascore;
native where the kernel reads the file, dascore's results where it
declines, as it does any file holding a zone of power spectral density.
"""

import shutil

import dascore as dc
import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from parity import alike, counted, directory

A1 = ["febus_1.h5", "valencia_febus_example.h5"]
# An A1 file of power spectral density alone, which dascore refuses to read.
SPECTRA = "febus_2.h5"
G1 = [
    "febus-g1-spectra_C2_2026-06-03T17.28.13+0200.mtx.h5",
    "febusg1_C2_2026-06-03T17.18.13+0200.bsl.h5",
]
T1 = ["febus_dts.h5", "febus_dts_single_reading.h5"]
REGISTRY = A1 + G1 + T1 + [SPECTRA]


def _copy(tmp_path, name, edit):
    """A copy of a registry file with `edit(h5)` applied, its name kept."""
    path = tmp_path / name
    shutil.copy(fetch(name), path)
    with h5py.File(path, "a") as h5:
        edit(h5)
    return path


def _zone(h5):
    """The first zone of an A1 file."""
    group = h5[next(iter(h5))]
    source = group[next(iter(group))]
    return source[next(x for x in source if x != "time")]


class TestRegistry:
    """Every Febus file of the test data reads natively, as dascore's."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_parity(self, name):
        """Detection, scans, reads and rows equal dascore's, natively but
        for the file of spectra.
        """
        alike(fetch(name), native=name != SPECTRA)

    def test_directory(self, tmp_path):
        """A directory of them, indexed and read by each library."""
        decoded, read = directory(tmp_path, [fetch(x) for x in REGISTRY])
        assert decoded >= len(REGISTRY) - 1 and read


def _two_zones(h5):
    source = _zone(h5).parent
    h5.copy(_zone(h5), source, name="Zone2")


def _no_block_rate(h5):
    del _zone(h5).attrs["BlockRate"]


def _no_version(h5):
    del _zone(h5).attrs["Version"]


def _flat_zone(h5):
    zone = _zone(h5)
    name = next(iter(zone))
    data = zone[name][()]
    del zone[name]
    zone.create_dataset(name, data=data.reshape(-1, data.shape[-1]))


def _no_gauge(h5):
    del _zone(h5).attrs["GaugeLength"]


def _blank_host(h5):
    _zone(h5).parent.attrs["Hostname"] = np.bytes_(b"  ")


def _spectral_zone(h5):
    _two_zones(h5)
    _zone(h5).parent["Zone2"].attrs["DataDomain"] = np.array([4, 3, 13], np.int32)


def _spectral_name(h5):
    _two_zones(h5)
    zone = _zone(h5).parent["Zone2"]
    zone.move(next(iter(zone)), "PSD[dB]")


# Edits of febus_1, each read as dascore's; native where the kernel reads it.
A1_EDITS = {
    "two_zones": (_two_zones, True),
    "no_block_rate": (_no_block_rate, True),
    "no_version": (_no_version, True),
    "flat_zone": (_flat_zone, False),
    "no_gauge": (_no_gauge, False),
    "blank_host": (_blank_host, True),
    # dascore skips the spectral zone, warning of it, and reads the other
    "spectral_zone": (_spectral_zone, False),
    "spectral_name": (_spectral_name, False),
}


def _jittered(name):
    def edit(h5):
        node = h5[name]
        values = node[()]
        values[len(values) // 2 :] += (values[1] - values[0]) * 7.5
        node[...] = values

    return edit


def _mode(h5):
    h5.attrs["mode"] = np.int32(2)


def _no_kind(h5):
    if "febusDataKind" in h5.attrs:
        del h5.attrs["febusDataKind"]


# Edits of the G1 and T1 files: (file, edit, native).
OTHER_EDITS = {
    "bsl_jittered_times": (G1[1], _jittered("start_times"), True),
    "bsl_jittered_distances": (G1[1], _jittered("distances"), True),
    "bsl_other_mode": (G1[1], _mode, True),
    "mtx_no_kind": (G1[0], _no_kind, True),
    "t1_jittered_distances": (T1[0], _jittered("Data/Distance"), True),
}


class TestEdited:
    """Layouts an editor made read as dascore's."""

    @pytest.mark.parametrize("edit", sorted(A1_EDITS))
    def test_a1(self, tmp_path, edit):
        """Detection, scans, reads and rows equal dascore's."""
        how, native = A1_EDITS[edit]
        path = _copy(tmp_path, "febus_1.h5", how)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert bool(decoded) is native, edit
        alike(path, native=native)

    @pytest.mark.parametrize("edit", sorted(OTHER_EDITS))
    def test_other(self, tmp_path, edit):
        """Detection, scans, reads and rows equal dascore's."""
        name, how, native = OTHER_EDITS[edit]
        path = _copy(tmp_path, name, how)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert bool(decoded) is native, edit
        alike(path, native=native)

    @pytest.mark.parametrize("on_error", ["warn", "raise", "ignore"])
    def test_spectra_scanned(self, on_error):
        """A file of spectra alone scans as dascore's on_error says."""
        path = fetch(SPECTRA)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path, on_error=on_error)))
        assert not decoded

    def test_keyed(self, tmp_path):
        """Each of two zones reads by its key."""
        path = _copy(tmp_path, "febus_1.h5", _two_zones)
        keys = [x.source_patch_key for x in dc.scan(path)]
        assert len(keys) == 2
        for key in [*keys, keys, "no:such:zone"]:
            decoded, _ = counted(
                lambda k=key: both(lambda dc: dc.read(path, source_patch_key=k))
            )
            assert decoded


class TestFill:
    """Windows of the (block, row, distance) cube read as dascore's."""

    def test_windows(self):
        """Within, across and at the ends of blocks, 2-D and empty."""
        path = fetch("febus_1.h5")  # 60 blocks of 40 kept rows
        cases = [
            {"time": (0, 5)},
            {"time": (35, 45)},
            {"time": (39, 121), "distance": (100, 200)},
            {"time": (2390, 2400)},
            {"time": (40, 80), "distance": (3124, 3125)},
            {"time": (7, 7)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (7, 7)}

    def test_selected_rows(self):
        """A spool's selected rows of a contiguous file fill natively."""
        path = fetch("valencia_febus_example.h5")
        _, read = counted(
            lambda: both(
                lambda dc: dc.spool(path).select(time=(0.5, 2.5), relative=True)[0]
            )
        )
        assert read
