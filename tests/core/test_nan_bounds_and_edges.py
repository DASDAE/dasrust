"""Behaviour the D2a review found differing from dascore."""

import numpy as np
import pytest

from boundary import both
from core.patch_cases import patch_chain, run_patch_chain

NAN_RANGES = [
    {"start": np.nan, "stop": np.nan, "step": 1},
    {"start": 0.0, "stop": np.nan, "step": 1.0},
    {"start": 0.0, "stop": 3.0, "step": np.nan},
    {"start": np.nan, "step": 1.0, "shape": (3,)},
    {"start": 0.0, "stop": 3.0, "step": np.nan, "shape": (3,)},
]


class TestReviewD2a:
    """Each finding, and the patch-chain seed that reached it."""

    @pytest.mark.parametrize("kwargs", NAN_RANGES)
    def test_nan_range_bounds(self, kwargs):
        """A NaN bound stays unless a shape fills it, and fails as a length."""
        both(lambda dc: dc.core.get_coord(**kwargs))

    def test_snap_one_nan_label(self):
        """Snapping a coordinate of one NaN label fails as dascore's does."""
        data, labels = np.zeros(1), {"x": np.array([np.nan])}
        both(lambda dc: dc.Patch(data, coords=labels, dims=("x",)).snap_coords())

    @pytest.mark.parametrize("rider", [np.array([41]), np.array([41.5])])
    def test_cell_edges_of_another_kind(self, rider):
        """Datetime edges against numeric labels are refused as numpy refuses."""

        def renamed(dc):
            t = np.array(["1970-01-01T00:00:13"], dtype="datetime64[s]")
            one = np.timedelta64(1, "s")
            seconds = lambda values: dc.get_coord(data=values, units="s")  # noqa: E731
            coords = {
                "time": seconds(t),
                "time_start": ("time", seconds(t - one)),
                "time_stop": ("time", seconds(t + one)),
                "quality": ("time", seconds(rider)),
            }
            patch = dc.Patch(np.zeros(1), dims=("time",), coords=coords)
            return patch.rename_coords(quality="time")

        both(renamed)

    @pytest.mark.parametrize("case", [12128, 13358])
    def test_chain(self, case):
        """The patch-chain seeds that reached them."""
        spec, steps = patch_chain(case)
        both(run_patch_chain, spec, steps)
