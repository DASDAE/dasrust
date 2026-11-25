"""
Boundary tests for the bugs dascore's own suite found with daso3 in its
place (H1b): each compares daso3 with dascore at the pin.
"""

import pickle

import numpy as np
import pytest
from dascore.core.coords import Blank, Grid, Labels

from boundary import both


class TestOneElementArrays:
    """A one-element array given for a start, stop or step is its one value."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"shape": 601, "start": np.array([0]), "step": 1},
            {"start": np.array([0.0]), "stop": 10.0, "step": 2.0},
            {"start": 0.0, "stop": np.array([[10.0]]), "step": 2.0},
            {"start": 0.0, "stop": 10.0, "step": np.array([2.0])},
            {"start": np.array([np.float32(0)]), "stop": 10.0, "step": 2.0},
            {"start": np.array([0.0], dtype=object), "stop": 10.0, "step": 2.0},
        ],
    )
    def test_unboxed(self, kwargs):
        """Each builds what its value builds, without crashing."""
        both(lambda dc: dc.get_coord(**kwargs))


class TestZarrAppend:
    """dascore's zarr writer extends a stored patch with a daso3 patch."""

    def test_extended_along_time(self, tmp_path):
        """The two halves read back as the one patch, from either library."""

        def extend(dc):
            patch = dc.get_example_patch()
            path = tmp_path / f"{dc.__name__}.zarr"
            dc.write(patch.select(time=(None, 1000), samples=True), path, "zarr")
            dc.write(
                patch.select(time=(1000, None), samples=True),
                path,
                "zarr",
                append="time",
            )
            return dc.read(path)

        assert len(both(extend).value) == 1


class TestPickles:
    """A pickle gives back what was pickled."""

    def test_scalar_patch(self):
        """A patch indexed to a scalar keeps its 0-d coordinates."""

        def round_trip(dc):
            data = np.arange(6.0).reshape(2, 3)
            coords = {"distance": [0, 1], "time": [0.0, 1.0, 2.0]}
            patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
            out = patch.isel(distance=1, time=2)
            return pickle.loads(pickle.dumps(out)).coords

        both(round_trip)


class TestNumericCoordBuilt:
    """`NumericCoord(runs=...)` builds as dascore's model does."""

    LABELS = np.array([1.0, 2.0, 4.5])

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"runs": (LABELS,), "units": "m"},
            {"runs": (LABELS, np.array([7.0, 8.0])), "shape": (9,), "extra": 1},
            {
                "runs": [Grid(origin=0, step_num=1, step_den=1, count=3)],
                "dtype": "int64",
            },
            {
                "runs": (Labels(id="a", count=2, offset=1, stride=1),),
                "sources": {"a": LABELS},
            },
            {"runs": (Blank((2,)),), "step": 0.5},
            {"runs": (LABELS,), "step": 7.0, "dtype": ""},
            {"runs": ()},
            {"runs": ("not a run",), "dtype": np.float64},
            {"runs": (Grid(origin=0, step_num=1, step_den=1, count=3),)},
            {"runs": (Labels(id="a", count=2, offset=0, stride=1),)},
            {},
        ],
    )
    def test_built(self, kwargs):
        """Each builds, or is refused, as in dascore."""
        both(lambda dc: dc.core.NumericCoord(**kwargs))
