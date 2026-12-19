"""Coordinate behaviour the D1b review found differing from dascore."""

from fractions import Fraction

import dascore
import numpy as np
import pytest
from dascore.extensions import Grid

import dasrust
from boundary import both


def _grid(dc):
    return dc.core.get_coord(start=10, stop=30, step=1)


class TestOrder:
    """order reads relative values from the coordinate's ends."""

    def test_relative(self):
        """Relative positions select the labels that far from the start."""
        both(lambda dc: _grid(dc).order(np.array([11, 12]), relative=True))


class TestAlign:
    """Grids under a tick apart repeat labels, which align keeps."""

    def test_sub_tick_grids(self):
        """Half-tick int grids align through the general path."""

        def align(dc):
            one = dc.core.get_coord(runs=[Grid(0, 1, 2, 8)], dtype="int64")
            two = dc.core.get_coord(runs=[Grid(0, 1, 2, 8, phase=1)], dtype="int64")
            return one.align_to(two)

        both(align)


class TestLengths:
    """numpy integers are lengths, as Python ints are."""

    def test_data(self):
        """data=np.int64(3) is a blank of three samples."""
        both(lambda dc: dc.core.get_coord(data=np.int64(3)))

    def test_shape(self):
        """shape=np.int64(3) is the shape (3,)."""
        both(lambda dc: dc.core.get_coord(shape=np.int64(3)))


class TestDeferred:
    """An argument that cannot be converted fails only where it is read."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda dc: _grid(dc).update_limits(min="bad"),
            lambda dc: _grid(dc).new(start="bad"),
            lambda dc: dc.core.get_coord(segments=[_grid(dc)], start="bad"),
            lambda dc: dc.core.get_coord(start=0, stop=10, step=1, min="bad"),
            lambda dc: _grid(dc).new(data=[1, 4, 7], dtype="bad"),
            lambda dc: dc.core.get_coord(segments=[_grid(dc)], dtype="bad"),
            lambda dc: dc.core.get_coord(data=_grid(dc), step="bad"),
            lambda dc: dc.core.get_coord(shape=(3,), dtype="bad"),
        ],
    )
    def test_read_where_used(self, call):
        """Each library raises, or ignores the argument, alike."""
        both(call)


class TestSegments:
    """A stated step is checked against the segments in every form."""

    def test_fraction_contradicts(self):
        """A Fraction step unlike the segments' is refused."""
        both(lambda dc: dc.core.get_coord(segments=[_grid(dc)], step=Fraction(3, 2)))

    def test_fraction_agrees(self):
        """A Fraction step equal to the segments' is accepted."""
        both(lambda dc: dc.core.get_coord(segments=[_grid(dc)], step=Fraction(1)))


class TestBooleans:
    """Boolean labels are their truth values, whatever byte holds them."""

    def test_monotonic(self):
        """Two Trues stored as 2 and 3 are in neither order."""
        labels = np.array([2, 3], dtype="u1").view("?")
        both(lambda dc: dc.core.get_coord(data=labels.copy()))


class TestIdentity:
    """A coordinate given as data is returned itself."""

    def test_same_object(self):
        """get_coord(data=c) is c."""
        coord = _grid(dasrust)
        assert dasrust.core.get_coord(data=coord) is coord
        text = dasrust.core.get_coord(data=np.array(["a", "b"]))
        assert dasrust.core.get_coord(data=text) is text


class TestMemory:
    """Labels the system cannot hold raise MemoryError, as numpy does."""

    def test_huge_grid(self):
        """A grid of 10^12 samples refuses its labels in both libraries."""
        with pytest.raises(MemoryError):
            dascore.core.get_coord(start=0, stop=10**12, step=1).values
        both(lambda dc: dc.core.get_coord(start=0, stop=10**12, step=1).values)


class TestNextIndex:
    """A time asked of a coordinate of numbers is refused, as numpy refuses it."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda dc: dc.core.get_coord(start=0.0, stop=10.0, step=1.0),
            lambda dc: dc.core.get_coord(data=np.array([0.0, 1.5, 4.0])),
        ],
    )
    def test_time_on_numbers(self, make):
        """get_next_index(np.datetime64) on floats raises TypeError in both."""
        both(lambda dc: make(dc).get_next_index(np.datetime64("2020-01-01")))


class TestReviewD1c:
    """Coordinate behaviour the D1c review found differing from dascore."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda dc: dc.core.get_coord(data=[1, 2], units="not_a_unit"),
            lambda dc: _grid(dc).new(units="not_a_unit"),
            lambda dc: dc.core.get_coord(data=[1, 2], dtype="bad"),
            lambda dc: dc.core.get_coord(data=[1, 2], sources=5),
        ],
    )
    def test_unread_arguments(self, call):
        """A failed conversion raises its own class where read, or not at all."""
        both(call)

    def test_held_arrays_stay_read_only(self):
        """The arrays a coordinate shows cannot be made writable or moved."""
        coord = dasrust.core.NumericCoord.from_labels(np.array([3.0, 1.0, 2.0]))
        for array in (next(iter(coord.sources.values())), coord.values):
            with pytest.raises(ValueError):
                array.flags.writeable = True
            with pytest.raises(ValueError):
                array.resize((100,), refcheck=False)
