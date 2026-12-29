"""
Boundary tests for MG1: explicit-window pieces, and plans over them, keep
the exact grid of their source's samples, compared with dascore at the pin.
"""

import shutil
from fractions import Fraction

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both

START = np.datetime64(0, "ns")
THIRD = np.timedelta64(333_333_333, "ns")


def _thirds(dc, where, root, count=1, dtype=float):
    """Patches of ten samples each, a third of a second apart, back to back."""
    time = dc.get_coord(start=START, step=Fraction(1, 3), shape=(10 * count,))
    data = np.arange(10 * count, dtype=dtype)
    patch = dc.Patch(data=data, coords={"time": time}, dims=("time",))
    patches = [
        patch.select(time=(10 * k, 10 * k + 10), samples=True) for k in range(count)
    ]
    if where == "memory":
        return dc.spool(patches)
    folder = root / f"thirds_{dc.__name__}"
    files = _thirds(dascore, "memory", root, count, dtype)
    shutil.rmtree(folder, ignore_errors=True)  # of an earlier run
    dascore.examples.spool_to_directory(files, folder)
    return dc.spool(folder).update(progress=None)


def _samples(spool):
    """The patches a sample selection keeps."""
    return list(spool.select(time=(2, 5), samples=True))


PIECES = {
    "whole": lambda s: s.select(time=[[None, None]]),
    "inside": lambda s: s.select(time=[[START + THIRD, START + 8 * THIRD]]),
    "two": lambda s: s.select(
        time=[[None, START + 9 * THIRD], [START + 2 * THIRD, None]]
    ),
    "chunked": lambda s: s.select(time=[[None, None]]).chunk(time=None),
    "concatenated": lambda s: s.select(time=[[None, None]]).concatenate(time=None),
    "filled": lambda s: s.select(time=[[None, None]]).fill_gaps(time=1),
    "plain_chunk": lambda s: s.chunk(time=None),
    "of_pieces": lambda s: s.select(time=[[None, None]]).select(
        time=[[START + THIRD, None]]
    ),
    "after_select": lambda s: s.select(time=(START + THIRD, None)).select(
        time=[[None, None]]
    ),
}


class TestPiecesGrid:
    """Pieces state their slice of their source's fractional grid."""

    @pytest.mark.parametrize("count", [1, 2])
    @pytest.mark.parametrize("name", sorted(PIECES))
    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_sample_selection(self, tmp_path, where, name, count):
        """A sample selection keeps the samples the grid places."""
        both(lambda dc: _samples(PIECES[name](_thirds(dc, where, tmp_path, count))))

    def test_whole_numbers_of_a_fill(self, tmp_path):
        """A fill of no gap keeps whole numbers, which dascore refuses."""

        def samples(dc):
            spool = _thirds(dc, "directory", tmp_path, 2, "i8")
            return [p.data.tolist() for p in _samples(PIECES["filled"](spool))]

        assert samples(dasrust) == [[2, 3, 4]]
        with pytest.raises(dascore.exceptions.ParameterError, match="with nan"):
            samples(dascore)

    @pytest.mark.parametrize("name", sorted(PIECES))
    def test_contents(self, tmp_path, name):
        """The contents state the same envelopes."""
        both(lambda dc: PIECES[name](_thirds(dc, "memory", tmp_path, 2)).get_contents())
