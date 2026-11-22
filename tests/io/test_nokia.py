"""
The native Nokia OFDR HDF5 kernel reads as dascore's reader does.

The downsampled Nokia file of the test data, and layouts an editor made (a
mask stating two spans, a mask the rows do not hold, masks dascore cannot
read, rates and gauges of other types, a start as text, chunked data, a
file cut short), through `get_format`, `scan`, `scan_to_df`, `read` and
spools, against dascore; native where the kernel reads the file,
dascore's results where it declines.
"""

import dascore as dc
import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from h5edits import edited, rechunk, set_attr, truncated
from parity import alike, counted, directory

NAME = "nokia_ofdr_downsampled_1.h5"


def _masked(*spans):
    """A mask of channel spans, each placed mid-channel so `int()` keeps it."""

    def edit(h5):
        dx = dc.scan(fetch(NAME))[0].coords["distance"].step
        mask = [[(a + 0.5) * dx, (b + 0.5) * dx] for a, b in spans]
        h5["data"].attrs["masked"] = np.array(mask)

    return edit


def _data(name, value):
    return set_attr("data", name, value)


# edit -> (edits, native)
EDITS = {
    "two_spans": ([_masked((0, 200), (1000, 1300))], True),
    "mask_unapplied": ([_masked((0, 200), (1000, 1100))], True),
    "mask_zero": ([_data("masked", np.int64(0))], True),
    "mask_flat": ([_data("masked", np.array([1.0, 2.0]))], False),
    "rate_int": ([_data("new_fs", np.int64(8))], True),
    "gauge_float": ([_data("gauge", np.float64(128.0))], True),
    "start_text": ([_data("stream.proc_start", "1763598751.27")], False),
    # dascore's spacing divides by it: ZeroDivisionError
    "gamma_zero": ([_data("gamma", np.float64(0.0))], False),
    "chunked": ([rechunk("data", chunks=(64, 64), compression="gzip")], True),
}


class TestRegistry:
    """The Nokia HDF5 file of the test data reads natively, as dascore's."""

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

    def test_spans_by_key(self, tmp_path):
        """Each span of a masked file read by its key, and windows of it."""
        path = edited(tmp_path, NAME, _masked((0, 200), (1000, 1300)))
        cases = [
            {"source_patch_key": "1"},
            {"source_patch_key": "0", "distance": (10, 20), "samples": True},
            {"source_patch_key": "1", "time": (5, 50), "samples": True},
            {"source_patch_key": "2"},
        ]
        for select in cases:
            both(lambda dc, s=select: dc.read(path, **s))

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
            {"time": (10, 200), "distance": (3, 90)},
            {"distance": (499, 500)},
            {"time": (7, 7)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (7, 7)}
