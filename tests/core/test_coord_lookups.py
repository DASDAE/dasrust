"""
Coordinate lookups as dascore 1.0.0b1 makes them: float labels a grid was
built from found by `sel` (dascore#1818), snap refused on coordinates of
several axes, and patterns matched per label on string coordinates of any
shape (dascore#1803).
"""

import re

import numpy as np
import pytest

from boundary import both

# Float labels held as a grid, which gives 0.3 back as 0.30000000000000004.
GRID_LABELS = np.array([0.0, 0.1, 0.2, 0.3, 0.4])


class TestFloatGridLabels:
    """`sel` finds the float labels a grid was built from, as dascore's."""

    @pytest.mark.parametrize(
        "labels, value",
        [
            (GRID_LABELS, 0.3),
            (GRID_LABELS, [0.1, 0.3]),
            (GRID_LABELS, slice(0.1, 0.3)),
            (GRID_LABELS[::-1], slice(0.3, 0.1)),
            (GRID_LABELS, slice(0.15, 0.35)),
            (GRID_LABELS, 0.35),
            (GRID_LABELS, [0.1, 0.35]),
        ],
    )
    def test_sel(self, labels, value):
        """The samples selected, or the KeyError of a label between them."""

        def call(dc):
            patch = dc.Patch(data=labels, coords={"x": labels}, dims=("x",))
            return np.asarray(patch.sel(x=value).data)

        both(call)

    @pytest.mark.parametrize("form", ["value", "list", "slice", "select"])
    def test_coarse_float32_grid(self, form):
        """A float32 grid's label finds its own sample, not a neighbour."""

        def call(dc):
            start, step = np.float32(1e4), np.float32(1e-3)
            coord = dc.core.get_coord(start=start, step=step, shape=(37,))
            patch = dc.Patch(data=np.arange(37), coords={"x": coord}, dims=("x",))
            label = patch.get_array("x")[19]
            if form == "select":
                return patch.select(x=(label, label)).data
            value = {"value": label, "list": [label], "slice": slice(label, label)}
            return np.asarray(patch.sel(x=value[form]).data)

        both(call)

    def test_float32_grid_on_float64_coord(self):
        """A float64 coordinate on a float32 grid finds its own labels."""

        def call(dc):
            grid = dc.core.get_coord(
                start=np.float32(0), step=np.float32(0.1), shape=(5,)
            )
            coord = dc.core.get_coord(runs=grid.runs, dtype="float64")
            patch = dc.Patch(data=np.arange(5), coords={"x": coord}, dims=("x",))
            label = patch.get_array("x")[3]
            return [np.asarray(patch.sel(x=v).data) for v in (label, [label])]

        both(call)


class TestSeveralAxes:
    """Coordinates of several axes snap and match patterns as dascore's do."""

    def test_snap_refused(self):
        """Snapping labels of two axes raises CoordError."""
        both(lambda dc: dc.core.get_coord(data=np.arange(6).reshape(2, 3)).snap())

    @pytest.mark.parametrize("pattern", ["a*", "z*", re.compile("^a")])
    def test_patterns_per_label(self, pattern):
        """A glob or a regex matches each label of a two-axis coordinate."""

        def call(dc):
            coord = dc.core.get_coord(data=np.array([["ab", "b"], ["ac", "d"]]))
            out, mask = coord.select(pattern)
            return np.asarray(out.values), mask

        both(call)

    def test_pattern_of_no_labels(self):
        """A glob selects nothing of an empty string coordinate."""

        def call(dc):
            out, mask = dc.core.get_coord(data=np.array([], dtype="<U1")).select("*")
            return np.asarray(out.values), mask

        both(call)
