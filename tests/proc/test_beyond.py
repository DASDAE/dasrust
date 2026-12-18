"""Processing beyond the gate that reads coordinates' privates and ids."""

import numpy as np
import pytest

from boundary import both


@pytest.mark.parametrize(
    "call",
    [
        lambda p: p.sel(distance=10.4, method="nearest"),
        lambda p: p.line_mute(time=(0, 0.5), distance=(0, 100)),
        lambda p: p.slope_mute(slopes=(1000.0, 3000.0)),
    ],
)
def test_query_values(call):
    """Values given to sel and the mutes convert as dascore converts them."""
    both(lambda dc: call(dc.get_example_patch()))


def test_masked_select():
    """A boolean mask of a dimension selects alike."""
    both(lambda dc: dc.get_example_patch().select(distance=np.arange(300) % 2 == 0))


def _gapped(dc, second=(8.0, 10.0)):
    """A patch whose distance has a hole after five samples."""
    distance = dc.core.concat_coords(
        dc.core.get_coord(start=0.0, stop=5.0, step=1.0),
        dc.core.get_coord(start=second[0], stop=second[1], step=1.0),
    )
    coords = {"distance": distance, "time": dc.to_datetime64(np.arange(3))}
    data = np.arange(len(distance) * 3.0).reshape(len(distance), 3)
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


class TestRuns:
    """dascore's gap processing reads a dasrust coordinate's runs."""

    def test_fill_gaps(self):
        """The hole fills, on the grid before it."""
        both(lambda dc: _gapped(dc).fill_gaps())

    def test_fill_gaps_limit(self):
        """A hole past the limit stays."""
        both(lambda dc: _gapped(dc, (20.0, 22.0)).fill_gaps(distance=3.0))

    def test_split_gaps(self):
        """The patch splits at the hole."""
        both(lambda dc: list(_gapped(dc).split_gaps()))


class TestIndex:
    """dascore's searches read a coordinate's `_get_index`."""

    def test_correlate(self):
        """Correlating with one channel."""
        both(lambda dc: dc.get_example_patch().correlate(distance=10, samples=True))

    def test_sel_by_labels(self):
        """Selecting with an array of labels."""
        both(lambda dc: dc.get_example_patch().sel(distance=np.array([10.0, 20.0])))

    @pytest.mark.parametrize("forward", [True, False])
    def test_get_index(self, forward):
        """Scalar and array values on grids, labels and outside the range."""

        def index(dc):
            grid = dc.core.get_coord(start=0.0, stop=10.0, step=0.5)
            labels = dc.core.get_coord(data=np.array([1.0, 2.0, 4.0, 7.0]))
            values = (3.2, np.array([0.0, 3.3, 20.0]), -5.0, 25.0)
            return [
                c._get_index(v, forward=forward) for c in (grid, labels) for v in values
            ]

        both(index)


def test_pin_id():
    """A pinned id is dascore's, the manager encoded as dascore's own."""
    both(lambda dc: dc.get_example_patch().pin_id().attrs.data_id)
