"""
The native DASHDF5 kernel reads as dascore's reader does.

The DASHDF5 file of the test data (its data stored time-major), and
layouts an editor made (the data channel-major or of neither shape, attrs
absent or as bytes, positions in units dascore refuses or none, times
jittered or as integers, chunked data, a file cut short), through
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

NAME = "PoroTomo_iDAS_1.h5"


def _transposed(h5):
    replace("das", h5["das"][()].T)(h5)


def _short(h5):
    replace("das", h5["das"][:-1])(h5)


def _jittered(h5):
    values = h5["t"][()]
    values[len(values) // 2 :] += 0.0005
    h5["t"][...] = values


def _drop(name):
    def edit(h5):
        del h5[name]

    return edit


# edit -> (edits, native)
EDITS = {
    "channel_major": ([_transposed], True),
    "no_project": ([del_attr("/", "project")], True),
    "bytes_project": ([set_attr("/", "project", np.bytes_(b"CoRDIAL"))], False),
    "number_project": ([set_attr("/", "project", np.int64(7))], True),
    "no_long_name": ([del_attr("das", "long_name")], True),
    "no_crs": ([_drop("crs")], True),
    "bytes_units": ([set_attr("x", "units", np.bytes_(b"m"))], False),
    "odd_units": ([set_attr("y", "units", "not a unit")], False),
    "no_units": ([del_attr("z", "units")], False),
    "jittered": ([_jittered], True),
    "int_times": (
        [lambda h5: replace("t", h5["t"][()].astype(np.int64))(h5)],
        False,
    ),
    "chunked": ([rechunk("das", chunks=(1000, 96), compression="gzip")], True),
}


class TestRegistry:
    """The DASHDF5 file of the test data reads natively, as dascore's."""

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
        both(lambda dc: dc.read(path, snap=True))

    def test_neither_shape(self, tmp_path):
        """Data of neither stored shape is dascore's to read."""
        path = edited(tmp_path, NAME, _short)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert not decoded
        for call in [lambda dc: dc.scan_to_df(path), lambda dc: dc.read(path)]:
            both(call)

    def test_truncated(self, tmp_path):
        """A file cut short is dascore's to read."""
        path = truncated(tmp_path, NAME)
        decoded, read = counted(lambda: both(lambda dc: dc.scan(path)))
        assert (decoded, read) == (0, 0)
        both(lambda dc: dc.read(path))


class TestFill:
    """Windows of the stored data read as dascore's, natively."""

    def test_windows(self):
        """Within and across chunks of 2000 rows, at the end and empty."""
        path = fetch(NAME)
        cases = [
            {"time": (0, 5)},
            {"time": (1990, 4010), "channel": (3, 90)},
            {"time": (29999, 30000)},
            {"time": (7, 7)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (7, 7)}
