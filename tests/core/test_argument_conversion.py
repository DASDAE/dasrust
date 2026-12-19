"""Behaviour the D2c review found differing from dascore."""

import dascore
import numpy as np
import pytest

from boundary import both


def _text(dc):
    return dc.core.get_coord(data=np.array(["a", "b", "c"]))


def _ints(dc):
    return dc.core.get_coord(data=np.array([1, 2, 3]))


class TestReviewD2c:
    """Each finding, as the call that reached it."""

    @pytest.mark.parametrize("axes", [1, -1, 0, [0, 0]])
    def test_text_empty_axes(self, axes):
        """A string coordinate empties an axis as a list's index does."""
        both(lambda dc: _text(dc).empty(axes))

    def test_deferred_error_kept_through_conversion(self):
        """A failed conversion is raised as itself after another one converted."""
        times = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
        other = dascore.get_coord(data=[0.0, 1.0])

        def call(dc):
            coord = dc.core.get_coord(data=times)
            return coord.update_limits(step="bad", data=other)

        both(call)

    def test_sources_as_pairs(self):
        """Sources given as pairs are read as a dict of them."""
        stored = dascore.core.coords.NumericCoord.from_labels(np.array([1.0, 3.0]))
        pairs = list(stored.sources.items())
        both(lambda dc: dc.core.get_coord(runs=stored.runs, sources=pairs))

    @pytest.mark.parametrize(
        "call",
        [
            lambda c: c.reduce_coord(None),
            lambda c: c.get_discontinuities(None),
            lambda c: c.to_summary(None),
        ],
    )
    @pytest.mark.parametrize("make", [_ints, _text])
    def test_explicit_none(self, call, make):
        """None given for an argument is None, not the argument left out."""
        both(lambda dc: call(make(dc)))

    @pytest.mark.parametrize(
        "call",
        [
            lambda c: c.sort(reverse=1),
            lambda c: c.select(slice(0, 2), samples=1),
            lambda c: c.coord_range(extend=0),
        ],
    )
    @pytest.mark.parametrize("make", [_ints, _text])
    def test_flags_by_truth(self, call, make):
        """A flag is read by its truth, as Python reads it."""
        both(lambda dc: call(make(dc)))

    def test_flags_on_manager(self):
        """A manager's flags are read by their truth too."""
        both(lambda dc: dc.get_example_patch().coords.sort("time", reverse=1))

    def test_unknown_none_keyword(self):
        """An unknown keyword to a string coordinate's new is refused, None or not."""
        both(lambda dc: _text(dc).new(foo=None))
