"""
The native ODH4 kernel reads as dascore's reader does.

The ODH4 file of the test data, and layouts an editor made (an inclusive
end time or channel range, attrs inconsistent with the data, rates whose
step the span does or does not agree with, rates and numbers spelled as
text, units dascore does or does not read, times as bytes or with an
offset, chunked data, a file cut short), through `get_format`, `scan`,
`scan_to_df`, `read` and spools, against dascore; native where the kernel
reads the file, dascore's results where it declines.
"""

import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from h5edits import edited, rechunk, set_attr, truncated
from parity import alike, counted, directory

NAME = "optasense_odh4_1.h5"


def _root(name, value):
    return set_attr("/", name, value)


# edit -> (edits, native)
EDITS = {
    "inclusive_end": ([_root("endtime", "2023-02-14T00:00:29.975000")], True),
    "inclusive_channels": ([_root("channel_end", np.int64(531))], True),
    "inconsistent_channels": ([_root("channel_end", np.int64(600))], False),
    "inconsistent_time": ([_root("endtime", "2023-02-14T00:01:00")], False),
    "fractional_rate": (
        [
            _root("sampling rate Hz", np.float64(1024.0)),
            _root("endtime", "2023-02-14T00:00:01.45984375"),
        ],
        True,
    ),
    "span_off_rate": ([_root("endtime", "2023-02-14T00:00:29.994999")], True),
    "rate_text": ([_root("sampling rate Hz", "50")], True),
    "rate_zero": ([_root("sampling rate Hz", np.int64(0))], False),
    "units_unknown": ([_root("raw_data_units", "counts per fortnight")], True),
    "units_text": ([_root("raw_data_units", "m/s")], True),
    "bytes_start": ([_root("starttime", np.bytes_(b"2023-02-13T23:59:59.995"))], True),
    "offset_times": (
        [
            _root("starttime", "2023-02-14T00:59:59.995+01:00"),
            _root("endtime", "2023-02-14T01:00:29.995+01:00"),
        ],
        True,
    ),
    "channel_text": ([_root("channel_start", "500")], True),
    # numpy's arange of channel numbers past int64 is not int64
    "channels_past_int64": (
        [
            _root("channel_start", np.int64(2**63 - 10)),
            _root("channel_end", np.uint64(2**63 + 22)),
        ],
        False,
    ),
    "gauge_text": ([_root("GL m", "16.5")], True),
    "chunked": ([rechunk("raw_data", chunks=(8, 256), compression="gzip")], True),
}


class TestRegistry:
    """The ODH4 file of the test data reads natively, as dascore's."""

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

    def test_truncated(self, tmp_path):
        """A file cut short is dascore's to read."""
        path = truncated(tmp_path, NAME)
        decoded, read = counted(lambda: both(lambda dc: dc.scan(path)))
        assert (decoded, read) == (0, 0)
        both(lambda dc: dc.read(path))


class TestStatedSizes:
    """Sizes a file states but does not hold are dascore's to read."""

    def test_unwritten_channels_past_the_file(self, tmp_path):
        """2**16 channels, none of them written: 786 MB of data a 392 KB
        file could not hold, so no labels are made for them natively.
        """

        def unwritten(h5):
            rows = h5["raw_data"].shape[1]
            del h5["raw_data"]
            chunked = {"chunks": (1, rows), "maxshape": (None, None)}
            h5.create_dataset("raw_data", (1 << 16, rows), "f8", **chunked)
            first = int(h5.attrs["channel_start"])
            h5.attrs["channel_end"] = np.int64(first + (1 << 16))

        path = edited(tmp_path, NAME, unwritten)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert not decoded


class TestFill:
    """Windows of the stored data read as dascore's, natively."""

    def test_windows(self):
        """At the edges, inside and empty."""
        path = fetch(NAME)
        cases = [
            {"time": (0, 5)},
            {"time": (100, 1400), "distance": (3, 9)},
            {"distance": (31, 32)},
            {"time": (7, 7)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (7, 7)}
