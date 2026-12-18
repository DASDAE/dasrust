"""
The coordinate, value and manager area reviews' findings
(`.scratch/review-astra-2/{coords,values-manager}.md`, R3b), each a case
that failed before its fix.
"""

import gc
import weakref
from fractions import Fraction

import numpy as np
import pytest

from boundary import both

OPAQUE = ["float16", "longdouble", "complex128", "object"]


class TestCoords:
    """coords.md."""

    def test_unsigned_labels_past_an_i64(self):
        """A bound keeps its unsigned value on an exact grid of uint64."""

        def found(dc):
            labels = np.array([2**63 + 2, 2**63 + 4, 2**63 + 6], dtype="uint64")
            coord = dc.get_coord(data=labels)
            value = np.uint64(2**63 + 4)
            # the values: dascore keeps such labels stored, dasrust on a grid
            return coord.select((value, value))[0].values, coord.get_next_index(value)

        both(found)

    @pytest.mark.parametrize("dtype", OPAQUE)
    def test_opaque_equality(self, dtype):
        """Coordinates holding values only still compare."""

        def equal(dc):
            make = lambda: dc.get_coord(data=np.array([3, 1, 2], dtype=dtype))  # noqa: E731
            return make() == make(), make() == dc.get_coord(data=np.array([3, 1, 4]))

        both(equal)

    def test_object_sort(self):
        """Object labels sort as numpy sorts them."""
        both(lambda dc: dc.get_coord(data=np.array([3, 1, 2], dtype=object)).sort())

    def test_ids_of_mixed_signed_steps(self):
        """A step's two integers are encoded in one dtype."""

        def ids(dc):
            a = dc.get_coord(shape=(3,), step=(-1, 2**63))
            b = dc.get_coord(shape=(3,), step=(2**64 - 1, 2**63))
            return a.data_id == b.data_id

        assert not both(ids).value

    def test_a_float_count_past_an_index(self):
        """A float range of more samples than an index holds is refused."""
        both(lambda dc: dc.get_coord(start=0.0, stop=1.0, step=2.0**-64))

    def test_a_private_attribute_cycle_is_collected(self):
        """A coordinate holding itself through a private attribute is freed."""

        def collected(dc):
            coord = dc.get_coord(start=0, stop=3, step=1)
            ref = weakref.ref(coord)
            coord._cycle = coord
            del coord
            gc.collect()
            return ref() is None

        assert both(collected).value

    @pytest.mark.parametrize(
        ("step", "requested"),
        [(0.1, Fraction(1, 10)), (5, Fraction(2**126 + 5, 2**126 + 1))],
        ids=["float", "wide"],
    )
    def test_a_contradicting_step(self, step, requested):
        """A step contradicting the segments' is refused, compared exactly."""

        def joined(dc):
            part = dc.get_coord(start=0, step=step, shape=(3,))
            return dc.get_coord(segments=[part], step=requested)

        both(joined)

    @pytest.mark.parametrize("step", [Fraction(2**121), Fraction(1, 2**121)])
    def test_ids_of_wide_fraction_steps(self, step):
        """A blank of a step whose fraction fits has an id."""
        both(lambda dc: dc.get_coord(shape=(3,), step=step).data_id)


class TestValuesAndManagers:
    """values-manager.md."""

    def test_instants_and_durations_are_not_close(self):
        """Ticks alike are no instant equal to a duration."""

        def close(dc):
            a = dc.get_coord(data=np.array([0, 1, 4], dtype="datetime64[ns]"))
            b = dc.get_coord(data=np.array([0, 1, 4], dtype="timedelta64[ns]"))
            return bool(a.approx_equal(b))

        assert not both(close).value

    def test_text_cell_edges(self):
        """Text labels' edges compare as text."""

        def manager(dc):
            coords = {
                "x": ["b", "e"],
                "x_start": ("x", ["a", "d"]),
                "x_stop": ("x", ["c", "f"]),
            }
            return dc.get_coord_manager(coords, dims=("x",))

        both(manager)

    @pytest.mark.parametrize(
        "step",
        [(Fraction(1, 2), Fraction(1, 4)), (2**128, 2**128)],
        ids=["fractions", "wide"],
    )
    def test_a_tuple_step_of_fractions_or_wide_ints(self, step):
        """A tuple step reads as the fraction it makes."""
        both(lambda dc: dc.get_coord(start=0, step=step, shape=(3,)))
