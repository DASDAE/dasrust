"""
The native Neubrex kernels read as dascore's readers do.

Every Neubrex file of the test data (a DAS file, and DSS and DTS files of
the RFS layout), and layouts an editor made (no GPS time, decimated files,
intervals and units spelled otherwise, gauge lengths in other units, data
units dascore refuses, depths jittered, of other units or none, a unit
label as bytes, a file cut short), through `get_format`, `scan`,
`scan_to_df`, `read` and spools, against dascore; native where the kernel
reads the file, dascore's results where it declines.
"""

import dascore
import numpy as np
import pytest
from dascore.units import _str_to_quant
from dascore.utils.downloader import fetch

import dasrust
from boundary import assert_same, both, run
from h5edits import edited, replace, set_attr, truncated
from parity import alike, counted, directory

DAS, DSS, DTS = "neubrex_das_1.h5", "neubrex_dss_forge.h5", "neubrex_dts_forge.h5"
REGISTRY = [DAS, DSS, DTS]


def _jittered(where):
    def edit(h5):
        values = h5[where][()]
        values[len(values) // 2 :] += values[1] - values[0]
        h5[where][...] = values

    return edit


# edit -> (file, edits, native)
EDITS = {
    "no_gps": (DAS, [set_attr("Acoustic", "GPSTimeStamp(UTC)", "")], True),
    "bytes_gps": (
        DAS,
        [set_attr("Acoustic", "GPSTimeStamp(UTC)", np.bytes_(b"2023-05-22 06:25:34"))],
        True,
    ),
    "offset_gps": (
        DAS,
        [set_attr("Acoustic", "GPSTimeStamp(UTC)", "2023-05-22T15:25:34.6+09:00")],
        True,
    ),
    "time_decimated": (
        DAS,
        [set_attr("Acoustic", "TimeDecimationFilter", np.uint8(2))],
        False,
    ),
    "distance_decimated": (
        DAS,
        [set_attr("Acoustic", "DistanceDecimationFilter", np.uint8(3))],
        False,
    ),
    "float64_interval": (
        DAS,
        [set_attr("Acoustic", "TimeSamplingInterval(seconds)", np.float64(0.0005))],
        True,
    ),
    "text_interval": (
        DAS,
        [set_attr("Acoustic", "TimeSamplingInterval(seconds)", "0.001")],
        False,
    ),
    "feet": (DAS, [set_attr("Acoustic", "StartStopPositionUnit", "ft")], True),
    "odd_positions": (
        DAS,
        [set_attr("Acoustic", "StartStopPositionUnit", "not a unit")],
        False,
    ),
    "odd_data_units": (
        DAS,
        [set_attr("Acoustic", "DataPhysicalUnit", "not-a-unit")],
        False,
    ),
    "gauge_cm": (DAS, [set_attr("Acoustic", "GaugeLengthUnit", "cm")], True),
    "gauge_seconds": (DAS, [set_attr("Acoustic", "GaugeLengthUnit", "s")], True),
    "wellbore": (DSS, [set_attr("data", "WellBoreID", "16B")], True),
    "depth_feet": (DSS, [set_attr("depth", "unit", "ft")], True),
    "depth_not_units": (DSS, [set_attr("depth", "unit", "not a unit")], True),
    "depth_bytes_unit": (DSS, [set_attr("depth", "unit", np.bytes_(b"m"))], False),
    "depth_jittered": (DSS, [_jittered("depth")], True),
    "stamps_jittered": (DTS, [_jittered("stamps_unix")], True),
    "bytes_label": (DSS, [set_attr("data", "DataUnitLabel", np.bytes_(b"F"))], False),
    "stamps_float32": (
        DSS,
        [lambda h5: replace("stamps_unix", h5["stamps_unix"][()].astype("f4"))(h5)],
        False,
    ),
}


class TestRegistry:
    """Every Neubrex file of the test data reads natively, as dascore's."""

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
        both(lambda dc: dc.read(path, snap=True))

    def test_unit_warning_when_declined(self, tmp_path):
        """Data units whose parse warns, in a file dascore then refuses: the
        warning is given once, as dascore's own read gives it, though the
        parse is cached for the read dascore makes of the declined file.
        """
        path = edited(
            tmp_path,
            DAS,
            set_attr("Acoustic", "DataPhysicalUnit", "m (3)"),
            set_attr("Acoustic", "PhaseToStrainConversion(MicroStrainPerRadian)", "x"),
        )

        def cold(dc):
            _str_to_quant.cache_clear()
            return dc.scan(path)

        actual = run(cold, dasrust)
        assert_same(run(cold, dascore), actual)

    @pytest.mark.parametrize("name", REGISTRY)
    def test_truncated(self, tmp_path, name):
        """A file cut short is dascore's to read."""
        path = truncated(tmp_path, name)
        decoded, read = counted(lambda: both(lambda dc: dc.scan(path)))
        assert (decoded, read) == (0, 0)
        both(lambda dc: dc.read(path))


class TestFill:
    """Windows of the stored data read as dascore's, natively."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_windows(self, name):
        """At the edges, across chunks, inside and empty."""
        path = fetch(name)
        cases = [
            {"time": (0, 2)},
            {"time": (1, 5), "distance": (300, 5000)},
            {"distance": (-1, None)},
            {"time": (3, 3)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (3, 3)}
