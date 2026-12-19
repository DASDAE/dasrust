"""
Corners of coordinates and coordinate managers: refusals, builds, shapes
and queries few calls reach, each compared with dascore at the pin.
"""

from fractions import Fraction

import numpy as np
import pytest

from boundary import both

T = np.arange(3)
SECOND = np.timedelta64(1, "s")


def _edged(dc, labels, start, stop):
    """A manager of one dimension `x` and its cell edges."""
    coords = {"x": labels, "x_start": ("x", start), "x_stop": ("x", stop)}
    return dc.get_coord_manager(coords, dims=("x",))


def _text_edged(dc):
    """Text labels with their text cell edges."""
    return _edged(dc, ["b", "e"], ["a", "d"], ["c", "f"])


def _int_edged(dc, labels=(1, 3)):
    """Integer labels a sample apart from their integer cell edges."""
    x = np.array(labels)
    return _edged(dc, x, x - 1, x + 1)


def _seconds(dc, values):
    """A coordinate of these labels in seconds."""
    return dc.get_coord(data=values, units="s")


MANAGER_REFUSALS = {
    "unpaired tuple": lambda dc: dc.get_coord_manager(
        {"time": T, "lat": ("time", T, 2)}, dims=("time",)
    ),
    "invalid dims": lambda dc: dc.get_coord_manager(
        {"time": T, "lat": ("bogus", T)}, dims=("time",)
    ),
    "own name twice": lambda dc: dc.get_coord_manager(
        {"time": T, "lat": (("lat", "lat"), np.zeros((3, 3)))}, dims=("time",)
    ),
    "renamed short": lambda dc: dc.get_coord_manager(
        dc.get_example_patch().coords, dims=("a",)
    ),
    "renamed long": lambda dc: dc.get_coord_manager(
        dc.get_example_patch().coords, dims=("a", "b", "c")
    ),
    "negative length": lambda dc: dc.get_coord_manager(
        {"time": T}, dims=("time", "distance"), shape=(3, -2)
    ),
    "short shape": lambda dc: dc.get_coord_manager(
        {"time": T}, dims=("time", "distance"), shape=(3,)
    ),
    "text start past label": lambda dc: _edged(dc, ["b", "e"], ["c", "d"], ["c", "f"]),
    "text stop at label": lambda dc: _edged(dc, ["b", "e"], ["a", "d"], ["b", "f"]),
    "duration labels, float edges": lambda dc: _edged(
        dc,
        _seconds(dc, np.array([1, 3]) * SECOND),
        _seconds(dc, np.array([0.0, 2.0])),
        _seconds(dc, np.array([2.0, 4.0])),
    ),
    "int labels, text edge": lambda dc: _edged(
        dc, np.array([1, 3]), ["a", "b"], np.array([2, 4])
    ),
    "squeeze a missing dim": lambda dc: dc.get_coord_manager(
        {"time": T}, dims=("time",)
    ).squeeze(("bogus",)),
    "sort two on one dim": lambda dc: dc.get_coord_manager(
        {"time": T[::-1], "lat": ("time", np.array([0, 2, 1]))}, dims=("time",)
    ).sort("time", "lat"),
    "a 2-D coord for a dim": lambda dc: dc.get_example_patch().coords.update(
        time=(("time", "distance"), np.zeros((5, 3)))
    ),
    "a limit of a coord given simply": lambda dc: dc.get_coord_manager(
        {"time": T}, dims=("time",)
    ).update(time=T, time_min=2),
}


class TestManagerRefusals:
    """Managers refused as dascore refuses them."""

    @pytest.mark.parametrize("case", MANAGER_REFUSALS)
    def test_refused(self, case):
        """The call fails with dascore's class and message."""
        assert both(MANAGER_REFUSALS[case]).error is not None


MANAGER_BUILDS = {
    "numbers against text": lambda dc: (
        dc.get_coord_manager({"x": np.arange(2)})
        == dc.get_coord_manager({"x": np.array(["a", "b"])})
    ),
    "text labels moved": lambda dc: _text_edged(dc).update(x=["c", "f"]),
    "int labels made times": lambda dc: _int_edged(dc).update(
        x=np.array([1, 3], dtype="datetime64[s]")
    ),
    "int grid moved half a sample": lambda dc: _int_edged(dc).update(
        x=np.array([1.5, 3.5])
    ),
    "int labels moved half a sample": lambda dc: _int_edged(dc, (1, 4)).update(
        x=np.array([1.5, 4.5])
    ),
    "int labels made bools": lambda dc: _int_edged(dc).update(
        x=np.array([False, True])
    ),
    "a big-endian text rider taken": lambda dc: dc.get_coord_manager(
        {"time": T, "name": ("time", np.array(["a", "bb", "c"], dtype=">U2"))},
        dims=("time",),
    ).isel(time=1),
}


class TestManagerBuilds:
    """Managers built, compared and updated as dascore's are."""

    @pytest.mark.parametrize("case", MANAGER_BUILDS)
    def test_built(self, case):
        """The call gives what dascore's gives."""
        assert both(MANAGER_BUILDS[case]).error is None


NAT = np.datetime64("NaT")
T0 = np.datetime64("2020-01-01")


def _time_grid(dc):
    """Ten seconds from T0."""
    return dc.get_coord(start=T0, stop=T0 + 10 * SECOND, step=SECOND)


def _float_grid(dc):
    """Tenths from zero to one."""
    return dc.get_coord(start=0.0, stop=1.0, step=0.1)


def _int_grid(dc):
    """Zero to ten by one."""
    return dc.get_coord(start=0, stop=10, step=1)


def _summary(dc, **update):
    """A three-halves step grid rebuilt from its summary, with fields changed."""
    coord = dc.get_coord(start=0, step=Fraction(3, 2), shape=(4,))
    return coord.to_summary().model_copy(update=update).to_coord()


def _segments(dc, step):
    """Two int segments of step one, joined with a step stated."""
    first = dc.get_coord(start=0, stop=3, step=1)
    second = dc.get_coord(start=10, stop=13, step=1)
    return dc.get_coord(segments=[first, second], step=step)


COORD_REFUSALS = {
    # grids past int64, and fraction steps whose nanoseconds pass an i128
    "2**64 samples": lambda dc: dc.get_coord(start=0, stop=2**64, step=1),
    "2**70 by three": lambda dc: dc.get_coord(start=0, stop=2**70, step=3),
    "a time step of 2**120/3 s": lambda dc: dc.get_coord(
        start=np.datetime64("2020-01-01"), step=Fraction(2**120, 3), shape=(3,)
    ),
    "a time step of -2**120/7 s": lambda dc: dc.get_coord(
        start=np.datetime64("2020-01-01"), step=Fraction(-(2**120), 7), shape=(2,)
    ),
    "a duration step of 2**121/5 s": lambda dc: dc.get_coord(
        start=np.timedelta64(0, "ns"), step=Fraction(2**121, 5), shape=(4,)
    ),
    "a huge step against its ends": lambda dc: dc.get_coord(
        start=np.datetime64("2020-01-01"),
        stop=np.datetime64("2019-12-31"),
        step=Fraction(2**120, 3),
    ),
    "one sample of a huge step past its arithmetic": lambda dc: dc.get_coord(
        start=np.datetime64("2020-01-01"),
        step=Fraction(2**120 + 1, 2**64 + 1),
        shape=(1,),
    ),
    "one sample of a time step past int64": lambda dc: dc.get_coord(
        start=np.datetime64("2020-01-01"), step=Fraction(2**97, 3), shape=(1,)
    ),
    "a summary of unreduced terms past int64": lambda dc: (
        dc.get_coord(start=0, step=Fraction(3, 2), shape=(4,))
        .to_summary()
        .model_copy(
            update=dict(
                len=2**63, step_numerator=6, step_denominator=4, origin_offset=0
            )
        )
        .to_coord()
    ),
    "NaT ends with a fraction step": lambda dc: dc.get_coord(
        start=NAT, stop=NAT, step=Fraction(1, 3)
    ),
    "a fraction step on floats": lambda dc: dc.get_coord(
        start=0.5, stop=2.0, step=Fraction(1, 2)
    ),
    "a pair step under a tick": lambda dc: dc.get_coord(start=0, stop=4, step=(1, 2)),
    "a coarse time range by a float step": lambda dc: dc.get_coord(
        start=T0, stop=T0 + np.timedelta64(4, "D"), step=0.5
    ),
    "data and values": lambda dc: dc.get_coord(data=T, values=T),
    "a range with no step": lambda dc: dc.get_coord(start=0, stop=10),
    "segments with a pair step": lambda dc: _segments(dc, (1, 2)),
    "segments with a contrary step": lambda dc: _segments(dc, 2),
    "segments holding a number": lambda dc: dc.get_coord(
        segments=[dc.get_coord(start=0, stop=3, step=1), 5]
    ),
    "a fractional step declared on labels": lambda dc: dc.get_coord(
        data=np.array([0, 1, 3]), step=Fraction(1, 2)
    ),
    "next index of NaN": lambda dc: _float_grid(dc).get_next_index(np.nan),
    "sample count of NaN": lambda dc: _float_grid(dc).get_sample_count(np.nan),
    "sample count of infinity": lambda dc: _float_grid(dc).get_sample_count(np.inf),
    "samples of a 2-D coord": lambda dc: dc.get_coord(
        data=np.arange(6).reshape(2, 3)
    ).select(np.array([0, 1]), samples=True),
    "a concat of other units": lambda dc: dc.core.coords.concat_coords(
        dc.get_coord(start=0, stop=3, step=1, units="m"),
        dc.get_coord(start=5, stop=8, step=1, units="s"),
    ),
    "a concat of both directions": lambda dc: dc.core.coords.concat_coords(
        dc.get_coord(data=np.array([0, 1, 3])), dc.get_coord(data=np.array([9, 7, 6]))
    ),
    "both limits of segments": lambda dc: _segments(dc, None).update_limits(
        min=1, max=5
    ),
    "both limits of labels": lambda dc: dc.get_coord(
        data=np.array([0, 1, 3])
    ).update_limits(min=1, max=5),
    "a longer stored coord": lambda dc: dc.get_coord(
        data=np.array([0, 1, 3])
    ).change_length(5),
    "a summary of a negative denominator": lambda dc: _summary(dc, step_denominator=-2),
    "a summary offset past its denominator": lambda dc: _summary(dc, origin_offset=5),
    "a summary of no length": lambda dc: _summary(dc, len=None),
}


class TestCoordRefusals:
    """Coordinates refused as dascore refuses them."""

    @pytest.mark.parametrize("case", COORD_REFUSALS)
    def test_refused(self, case):
        """The call fails with dascore's class and message."""
        assert both(COORD_REFUSALS[case]).error is not None


COORD_BUILDS = {
    "a summary of length zero": lambda dc: _summary(dc, len=0),
    "a second grid from its summary": lambda dc: (
        dc.get_coord(
            start=np.datetime64("2020-01-01T00:00:00", "s"), step=SECOND, shape=(10,)
        )
        .to_summary()
        .to_coord()
    ),
    "a NaN start filled from the stop": lambda dc: dc.get_coord(
        start=np.nan, stop=1.0, shape=(3,)
    ),
    "a NaN step filled whole": lambda dc: dc.get_coord(
        start=0, stop=10, step=np.nan, shape=(5,)
    ),
    "a stated range of a length, managed": lambda dc: dc.get_coord_manager(
        {"time": dc.get_coord(data=5, start=0.0, stop=1.0, step=0.25)}, dims=("time",)
    ),
    "a NaT start filled from the shape": lambda dc: dc.get_coord(
        start=NAT, step=SECOND, shape=(3,)
    ),
    "a pair step that is whole": lambda dc: dc.get_coord(start=0, stop=4, step=(4, 2)),
    "a pair step over a shape": lambda dc: dc.get_coord(
        start=0, step=(3, 2), shape=(4,)
    ),
    "a day range over a shape": lambda dc: dc.get_coord(
        start=T0, stop=T0 + np.timedelta64(4, "D"), shape=(3,)
    ),
    "a second range over a shape": lambda dc: dc.get_coord(
        start=np.datetime64("2020-01-01T00:00:00", "s"),
        stop=np.datetime64("2020-01-01T00:00:05", "s"),
        shape=(3,),
    ),
    "segments with their own step": lambda dc: _segments(dc, 1),
    "segments given to new": lambda dc: dc.get_coord(start=0, stop=3, step=1).new(
        segments=[
            dc.get_coord(start=0, stop=3, step=1),
            dc.get_coord(start=10, stop=13, step=1),
        ]
    ),
    "a whole pair step declared on labels": lambda dc: dc.get_coord(
        data=np.array([0, 2, 6]), step=(4, 2)
    ),
    "float32 labels snapped": lambda dc: dc.get_coord(
        data=np.array([0, 0.1, 0.2, 0.30001], dtype=np.float32), snap=True
    ),
    "labels ending in NaN snapped": lambda dc: dc.get_coord(
        data=np.array([0, 1.0, np.nan]), snap=True
    ),
    "bool labels snapped": lambda dc: dc.get_coord(
        data=np.array([False, True]), snap=True
    ),
    "uneven ints snapped": lambda dc: dc.get_coord(
        data=np.array([0, 1000, 2000, 3001, 4000]), snap=True
    ),
    "uneven times snapped": lambda dc: dc.get_coord(
        data=T0 + np.array([0, 1000, 2000, 3001, 4000]) * np.timedelta64(1, "ms"),
        snap=True,
    ),
}


class TestCoordBuild:
    """Coordinates built as dascore builds them."""

    @pytest.mark.parametrize("case", COORD_BUILDS)
    def test_built(self, case):
        """The coordinate is dascore's."""
        assert both(COORD_BUILDS[case]).error is None


COORD_QUERIES = {
    "next index in stored labels": lambda dc: dc.get_coord(
        data=np.array([0.0, 0.5, 2.0])
    ).get_next_index(0.7),
    "next index of infinity on an int grid": lambda dc: _int_grid(dc).get_next_index(
        np.inf, allow_out_of_bounds=True
    ),
    "next index of infinity on a float grid": lambda dc: _float_grid(dc).get_next_index(
        np.inf, allow_out_of_bounds=True
    ),
    "sample count on a float32 grid": lambda dc: dc.get_coord(
        start=np.float32(0), stop=np.float32(1), step=np.float32(0.1)
    ).get_sample_count(np.float32(0.3)),
    "select an infinity by array": lambda dc: _float_grid(dc).select(
        np.array([np.inf])
    ),
    "select NaN among values": lambda dc: _float_grid(dc).select(
        np.array([np.nan, 0.2])
    ),
    "select from infinity on an int grid": lambda dc: _int_grid(dc).select(
        (np.inf, None)
    ),
    "select to -infinity on an int grid": lambda dc: _int_grid(dc).select(
        (None, -np.inf)
    ),
    "select from infinity, descending": lambda dc: dc.get_coord(
        start=10, stop=0, step=-1
    ).select((np.inf, None)),
    "select on a zero-step int grid": lambda dc: dc.get_coord(
        start=0, step=0, shape=(3,)
    ).select((1, None)),
    "select on a zero-step float grid": lambda dc: dc.get_coord(
        start=0.0, step=0.0, shape=(3,)
    ).select((None, -1.0)),
    "select from infinity on a float grid": lambda dc: _float_grid(dc).select(
        (np.inf, None)
    ),
    "equal of other run counts": lambda dc: (
        dc.get_coord(data=np.array([0, 1, 2, 5, 6, 7])) == _int_grid(dc)
    ),
    "equal of other lengths": lambda dc: (
        dc.get_coord(data=np.array([0.0, 1.5]))
        == dc.get_coord(data=np.array([0.0, 1.5, 3.1]))
    ),
    "approx equal of float32 infinities": lambda dc: dc.get_coord(
        data=np.array([0, np.inf], dtype=np.float32)
    ).approx_equal(dc.get_coord(data=np.array([0, np.inf], dtype=np.float32))),
    "approx equal of an infinity": lambda dc: dc.get_coord(
        data=np.array([0, np.inf])
    ).approx_equal(dc.get_coord(data=np.array([0, 1.0]))),
    "equal of fraction-step blanks": lambda dc: (
        dc.get_coord(step=Fraction(1, 3), shape=(3,))
        == dc.get_coord(step=Fraction(1, 3), shape=(3,))
    ),
    "equal of pair-step blanks": lambda dc: (
        dc.get_coord(step=(1, 3), shape=(3,)) == dc.get_coord(step=(1, 3), shape=(3,))
    ),
}


COORD_SHAPES = {
    "float32 seams": lambda dc: dc.get_coord(
        data=np.array([0, 1, 2, 5, 6], dtype=np.float32)
    ).get_discontinuities(),
    "seams after labels": lambda dc: dc.get_coord(
        segments=[
            dc.get_coord(data=np.array([0, 1, 3])),
            dc.get_coord(start=10, stop=13, step=1),
        ]
    ).get_discontinuities(),
    "seams after one label": lambda dc: dc.get_coord(
        segments=[
            dc.get_coord(data=np.array([0])),
            dc.get_coord(start=10, stop=13, step=1),
        ]
    ).get_discontinuities(),
    "months snapped": lambda dc: dc.get_coord(
        data=np.array(["2020-01", "2020-03", "2020-04"], dtype="datetime64[M]"),
        snap=True,
    ),
    "a lower limit of segments": lambda dc: _segments(dc, None).update_limits(min=1),
    "a lower limit of float32 labels": lambda dc: dc.get_coord(
        data=np.array([0, 1, 3], dtype=np.float32)
    ).update_limits(min=1),
    "a lower limit of time labels": lambda dc: dc.get_coord(
        data=T0 + np.array([0, 1, 3]) * SECOND
    ).update_limits(min=T0),
    "empty text": lambda dc: dc.get_coord(data=np.array([], dtype="U3")),
    "big-endian text": lambda dc: (
        dc.get_coord(data=np.array(["ab", "c"], dtype=">U2")).values
    ),
    "a blank converted": lambda dc: dc.get_coord(shape=(3,), units="m").convert_units(
        "km"
    ),
    "a 0-d label converted": lambda dc: dc.get_coord(
        data=np.array(5.0), units="m"
    ).convert_units("km"),
    "2-D labels converted": lambda dc: dc.get_coord(
        data=np.arange(6.0).reshape(2, 3), units="m"
    ).convert_units("km"),
    "every other stored label": lambda dc: (
        dc.get_coord(data=np.array([0, 1, 3, 4, 7, 9]))[::2].values
    ),
    "every other row of 2-D labels": lambda dc: (
        dc.get_coord(data=np.arange(12).reshape(4, 3) * 1.5)[::2].values
    ),
    "middle rows of 2-D labels": lambda dc: (
        dc.get_coord(data=np.arange(12).reshape(4, 3) * 1.5)[1:3].values
    ),
}


class TestCoordShapes:
    """Seams, limits, conversions and slices as dascore's."""

    @pytest.mark.parametrize("case", COORD_SHAPES)
    def test_shaped(self, case):
        """The answer is dascore's."""
        assert both(COORD_SHAPES[case]).error is None


class TestCoordQueries:
    """Coordinates selected, counted and compared as dascore's are."""

    @pytest.mark.parametrize("case", COORD_QUERIES)
    def test_answered(self, case):
        """The answer is dascore's."""
        assert both(COORD_QUERIES[case]).error is None
