"""
The native GDR kernel reads as dascore's reader does.

The GDR file of the test data, and layouts an editor made (gauge lengths
filled or in other units, data units and serial numbers stated otherwise,
dimensions in the other order or not dascore's, times jittered or not
integers, spacing stated otherwise, a missing attr, a file cut short),
through `get_format`, `scan`, `scan_to_df`, `read` and spools, against
dascore; native where the kernel reads the file, dascore's results where
it declines.
"""

import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from h5edits import del_attr, edited, replace, set_attr, truncated
from parity import alike, counted, directory

NAME = "gdr_1.h5"
FIBER = "DasMetadata/Cable/Fiber"
ACQ = "DasMetadata/Interrogator/Acquisition"
DATA, TIMES = "DasRawData/RawData", "DasRawData/DasTimeArray"


def _strings(*values):
    return np.array(values, dtype=object)


def _transposed(h5):
    replace(DATA, h5[DATA][()].T)(h5)
    h5[DATA].attrs["DasDimensions"] = _strings("locus", "time step")


def _jittered(h5):
    values = h5[TIMES][()]
    values[len(values) // 2 :] += 300_000
    h5[TIMES][...] = values


# edit -> (edits, native)
EDITS = {
    "gauge_nan": ([set_attr(ACQ, "GaugeLength", "NaN")], True),
    "gauge_cm": ([set_attr(ACQ, "GaugeLengthUnit", "cm")], True),
    "gauge_number": ([set_attr(ACQ, "GaugeLength", np.float32(7.5))], True),
    "data_units": ([set_attr(ACQ, "UnitOfMeasure", "m/s")], True),
    "data_units_array": ([set_attr(ACQ, "UnitOfMeasure", np.array([b"NaN"]))], True),
    "serial": ([set_attr("DasMetadata/Interrogator", "SerialNumber", "S1")], True),
    "serial_pair": (
        [set_attr("DasMetadata/Interrogator", "SerialNumber", np.array([1, 2]))],
        False,
    ),
    "no_data_units": ([del_attr(ACQ, "UnitOfMeasure")], False),
    "transposed": ([_transposed], True),
    "other_dims": ([set_attr(DATA, "DasDimensions", _strings("time", "x"))], False),
    "dims_text": ([set_attr(DATA, "DasDimensions", "time,locus")], False),
    "jittered": ([_jittered], True),
    "short_times": (
        [lambda h5: replace(TIMES, h5[TIMES][()][:-1])(h5)],
        False,
    ),
    "float_times": (
        [lambda h5: replace(TIMES, h5[TIMES][()].astype(np.float64))(h5)],
        False,
    ),
    "spacing_number": ([set_attr(ACQ, "SpatialSamplingInterval", 2.5)], True),
    "spacing_feet": ([set_attr(ACQ, "SpatialSamplingIntervalUnit", "ft")], True),
    "start": ([set_attr(FIBER, "FiberStartLocation", "120.5")], True),
    "start_number": ([set_attr(FIBER, "FiberStartLocation", 12.5)], True),
    "start_no_unit": (
        [
            set_attr(FIBER, "FiberStartLocation", "7"),
            del_attr(FIBER, "FiberStartLocationUnit"),
        ],
        True,
    ),
    "start_infinite": ([set_attr(FIBER, "FiberStartLocation", "-inf")], True),
    "start_feet": (
        [
            set_attr(FIBER, "FiberStartLocationUnit", "ft"),
            set_attr(FIBER, "FiberStartLocation", "10"),
        ],
        False,
    ),
    "start_bad_unit": (
        [
            set_attr(FIBER, "FiberStartLocationUnit", "furlongz"),
            set_attr(FIBER, "FiberStartLocation", "10"),
        ],
        False,
    ),
}


class TestRegistry:
    """The GDR file of the test data reads natively, as dascore's."""

    def test_parity(self):
        """Detection, scans, reads and rows equal dascore's, natively."""
        alike(fetch(NAME))

    def test_directory(self, tmp_path):
        """A directory of it, indexed and read by each library."""
        decoded, read = directory(tmp_path, [fetch(NAME)])
        assert decoded and read


class TestEdited:
    """Layouts an editor made read as dascore's."""

    @pytest.mark.parametrize("edit", sorted(EDITS))
    def test_edited(self, tmp_path, edit):
        """Detection, scans, reads and rows equal dascore's."""
        edits, native = EDITS[edit]
        path = edited(tmp_path, NAME, *edits)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert bool(decoded) is native, edit
        alike(path, native=native)
        both(lambda dc: dc.read(path, snap=False))

    def test_truncated(self, tmp_path):
        """A file cut short is dascore's to read."""
        path = truncated(tmp_path, NAME)
        decoded, read = counted(lambda: both(lambda dc: dc.scan(path)))
        assert (decoded, read) == (0, 0)
        both(lambda dc: dc.read(path))


class TestFill:
    """Windows of the stored data read as dascore's, natively."""

    def test_windows(self):
        """At the edges, inside and empty."""
        path = fetch(NAME)
        cases = [
            {"time": (0, 5)},
            {"time": (100, 9000), "distance": (3, 9)},
            {"distance": (9, 10)},
            {"time": (7, 7)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (7, 7)}
