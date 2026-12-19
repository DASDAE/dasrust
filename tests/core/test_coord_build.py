"""Coordinates built through dascore and dasrust match at the boundary."""

import numpy as np
import pytest

from boundary import both
from core.coord_cases import build, construction


class TestConstruction:
    """Every seeded construction gives the same coordinate."""

    def test_seeded(self, seed):
        """One generated get_coord call, through both libraries."""
        spec = construction(seed)
        both(build, spec)


class TestKnownCases:
    """Constructions the generators might miss."""

    @pytest.mark.parametrize(
        "spec",
        [
            {"start": 0, "stop": 10, "step": 1},
            {"start": 0, "stop": 10, "shape": (3,)},
            {"start": 0.0, "stop": 1.0, "step": 0.0},
            {"start": np.float64(0), "stop": np.float64(1), "step": np.float64(0)},
            {"start": np.datetime64("2020-01-01"), "step": (1, 1024), "shape": (2048,)},
            {"data": np.array([0, 1, 2, 5, 6]), "step": 1},
            {"data": np.array(5.0)},
            {"data": np.array(5.0), "snap": False},
            {"data": [1.0, np.nan, 3.0]},
            {"data": np.array(["NaT", "NaT"], dtype="M8[ns]")},
            {"data": 5, "start": 1},
            {"shape": (3,), "start": 1, "dtype": "int32"},
            {"data": np.array([1.0, 2.0, 4.0], dtype=">f8")},
            {"from_labels": np.array([3, 1, 2], dtype="i2"), "units": "m"},
            {"data": np.array([b"ab", b"cd"], dtype="V2")},
            {"data": np.array([b"ab", b"cd"], dtype="V2"), "step": 1},
        ],
    )
    def test_case(self, spec):
        """A named construction, through both libraries."""
        both(build, spec)
