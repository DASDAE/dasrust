"""
The native AP Sensing kernel reads as dascore's reader does.

The AP Sensing file of the test data, and layouts an editor made (a local
time zone, a trace count off the rows, rates and start times spelled
otherwise, positions without units or of other units, float32 positions,
chunked data, a header field of two values, a file cut short), through
`get_format`, `scan`, `scan_to_df`, `read` and spools, against dascore;
native where the kernel reads the file, dascore's results where it
declines.
"""

import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from h5edits import del_attr, edited, rechunk, replace, set_attr, truncated
from parity import alike, counted, directory

NAME = "ap_sensing_1.hdf5"


def _strings(*values):
    return np.array(values, dtype=object)


# edit -> (edits, native)
EDITS = {
    "local_zone": ([replace("Metadata/Timezone", _strings(b"CET"))], False),
    "zone_utc0": ([replace("Metadata/Timezone", _strings(b"UTC+0"))], True),
    "trace_count": ([replace("Metadata/TraceCount", np.array([149], "i4"))], False),
    "float_rate": ([replace("ProcessingServer/DataRate", np.array([333.3]))], True),
    "scalar_rate": ([replace("ProcessingServer/DataRate", np.int32(250))], True),
    "two_rates": ([replace("ProcessingServer/DataRate", np.array([5, 5]))], False),
    "offset_start": (
        [replace("Metadata/Timestamp", _strings(b"2023-09-24T14:46:31.7+02:00"))],
        True,
    ),
    "odd_start": (
        [replace("Metadata/Timestamp", _strings(b"24/09/2023 12:46:31"))],
        False,
    ),
    "no_units": (
        [del_attr("DAQ/PositionStart", "Unit"), del_attr("DAQ/PositionEnd", "Unit")],
        True,
    ),
    "other_units": ([set_attr("DAQ/PositionEnd", "Unit", _strings("ft"))], False),
    "float32_positions": (
        [
            replace("DAQ/PositionStart", np.array([124.1], "f4")),
            replace("DAQ/PositionEnd", np.array([5129.3], "f4")),
        ],
        True,
    ),
    "int16_positions": (
        [
            replace("DAQ/PositionStart", np.array([100], "i2")),
            replace("DAQ/PositionEnd", np.array([5000], "i2")),
        ],
        True,
    ),
    # numpy's int16 subtraction wraps, with a RuntimeWarning
    "positions_wrap": (
        [
            replace("DAQ/PositionStart", np.array([-30000], "i2")),
            replace("DAQ/PositionEnd", np.array([30000], "i2")),
        ],
        False,
    ),
    "fixed_serial": (
        [replace("Interrogator/SerialNumber", np.array([b"DE5"], "S3"))],
        True,
    ),
    "chunked": ([rechunk("DAS", chunks=(16, 512), compression="gzip")], True),
}


class TestRegistry:
    """The AP Sensing file of the test data reads natively, as dascore's."""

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

    def test_wrapping_span_under_errstate(self, tmp_path):
        """Positions whose span wraps raise under numpy's errstate, as in
        dascore.
        """
        path = edited(tmp_path, NAME, *EDITS["positions_wrap"][0])
        with np.errstate(over="raise"):
            both(lambda dc: dc.read(path))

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
            {"time": (10, 20), "distance": (3, 900)},
            {"distance": (4081, 4082)},
            {"time": (7, 7)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (7, 7)}
