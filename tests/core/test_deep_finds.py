"""What the chains at their deep counts found dasrust doing apart from
dascore, each case against dascore.
"""

from fractions import Fraction

import numpy as np
import pytest
from dascore.units import get_quantity

from boundary import both


class TestBlankSteps:
    """A blank's exact step compares as the object it was given."""

    @pytest.mark.parametrize("shape", [(0,), (4,)])
    def test_a_tuple_step_equals_its_slice(self, shape):
        """A blank stepped by a tuple equals its own slice."""

        def compared(dc):
            coord = dc.get_coord(step=(1, 3), shape=shape)
            return coord == coord[0:3] if shape == (0,) else coord == coord[:]

        both(compared)

    def test_a_tuple_and_a_fraction(self):
        """A tuple step and the Fraction of its terms differ, as dascore's
        dataclasses compare them.
        """
        both(
            lambda dc: (
                dc.get_coord(step=(1, 3), shape=(0,))
                == dc.get_coord(step=Fraction(1, 3), shape=(0,))
            )
        )


class TestEmptyCuts:
    """A member cut to no samples is named as the window it is, so every
    empty cut of one member shares one id.
    """

    def test_under_a_sample_selection(self):
        """Windows a sample selection leaves empty share their data id."""

        def chunked(dc):
            time = np.array([0.0, 0.25, 0.45, 0.75])
            patch = dc.Patch(
                data=np.zeros((2, 4)),
                coords={"distance": [0.0, 1.0], "time": time},
                dims=("distance", "time"),
            )
            spool = dc.spool([patch]).select(time=(1, 2), samples=True)
            return list(spool.chunk(time=0.3, keep_partial=True))

        both(chunked)


class TestCoordinates:
    """Coordinate edge cases the coordinate and manager chains met."""

    def test_nat_spread_is_a_time_grid(self):
        """A NaT label spreads onto a time grid, which then lacks its ends."""

        def snapped(dc):
            empty = dc.get_coord(data=np.array([], dtype="timedelta64[s]"))
            return empty.reduce_coord("median").snap()

        both(snapped)

    def test_time_ticks_past_int64(self):
        """Durations multiplied past int64 raise numpy's OverflowError."""

        def snapped(dc):
            empty = dc.get_coord(data=np.array([], dtype="datetime64[ns]"))
            return empty.reduce_coord("min").snap(step=np.timedelta64(500, "ms"))

        both(snapped)

    def test_limits_of_an_empty_fractional_grid(self):
        """A span over no samples is Python's ZeroDivisionError."""

        def updated(dc):
            start = np.datetime64("1970-01-01T00:00:00.000")
            coord = dc.get_coord(start=start, step=Fraction(1, 1024), shape=(1,))
            return coord.change_length(0).update(min=0, max=0)

        both(updated)

    def test_samples_of_a_zero_step(self):
        """A zero step counts samples as Python's Fraction divides."""
        both(
            lambda dc: dc.get_coord(
                data=np.array([-2], dtype=np.int8), step=0
            ).get_sample_count(0.0)
        )

    def test_integer_start_and_duration_step(self):
        """An integer start with a duration step makes a nanosecond grid."""
        both(
            lambda dc: (
                dc.get_coord(start=0, step=np.timedelta64(-2, "s"), shape=(3,)).step
            )
        )

    def test_a_blank_snaps_to_itself(self):
        """Unknown labels snap to themselves, whatever the step."""
        both(
            lambda dc: dc.get_coord(step=Fraction(1, 1024), shape=(7,)).snap(
                step=Fraction(1, 512)
            )
        )

    def test_float_labels_of_an_integer_grid(self):
        """A grid of whole floats states its terms from its first label."""
        both(
            lambda dc: dc.get_coord(
                data=np.array([8, 9, 10], dtype=np.uint64), step=1
            ).new(shape=(2,))
        )

    def test_a_string_aggregate_keeps_its_dtype(self):
        """A one-sample string coordinate reduces as it updates."""

        def reduced(dc):
            coord = dc.get_coord(data=np.array(["a", "abc"], dtype=object))
            return coord.select(0, samples=True)[0].reduce_coord("last").dtype

        both(reduced)

    def test_a_blank_reads_both_bounds(self):
        """A relative percent bound is read before a blank refuses values."""

        def selected(dc):
            empty = dc.get_coord(data=np.array([], dtype="datetime64[s]"))
            return empty.new(start=0).select(
                (1, get_quantity("50 percent")), relative=True
            )

        both(selected)

    def test_labels_holding_nat_equal_themselves(self):
        """One stored run of labels equals itself, NaT and all."""
        labels = np.array([0, 2, "NaT", 6], dtype="timedelta64[us]")
        both(lambda dc: dc.get_coord(data=labels).align_to(dc.get_coord(data=labels)))

    def test_fractional_steps_of_several_runs(self):
        """A refused unit conversion names the step several runs lack."""

        def converted(dc):
            runs = [
                dc.get_coord(start=x, step=Fraction(5, 2), shape=(3,)) for x in (0, 20)
            ]
            return dc.core.concat_coords(*runs).set_units("ft").convert_units(None)

        both(converted)


class TestManagers:
    """Manager edge cases the manager chains met."""

    def test_empty_cell_edges_move_by_a_null(self):
        """Edges of an emptied dimension move by its null offset."""

        def updated(dc):
            d = np.array([0.0, 0.1], dtype="float32")
            coords = {
                "distance": d,
                "distance_start": ("distance", d),
                "distance_stop": ("distance", d + np.float32(1)),
            }
            cm = dc.get_coord_manager(coords, dims=("distance",))
            return cm.select(distance=(0.03, 0.04))[0].update(distance_min=0)

        both(updated)
