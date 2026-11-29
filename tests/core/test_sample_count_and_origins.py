"""The P counterpart review's accepted findings, each against dascore."""

import pickle

import numpy as np
import pytest

from boundary import both
from core.test_replan_after_selection import _shown


class TestTinySampleCount:
    """A span too small for an exact fraction counts one sample (1)."""

    @pytest.mark.parametrize("value", [-1e-21, 1e-40, -1e-300])
    def test_on_integers(self, value):
        """On an integer grid, either way."""
        coord = lambda dc: dc.get_coord(data=np.arange(10, dtype=np.int64))  # noqa: E731
        both(lambda dc: coord(dc).get_sample_count(value))


class TestPickledOrigins:
    """A pickled spool's selections still say which dimensions they trim (2)."""

    def test_rider_selection_then_chunk(self):
        """A selection of a rider trims time, after a round trip too."""

        def run(dc):
            patch = dc.Patch(
                data=np.arange(12.0),
                coords={"time": np.arange(12.0), "label": ("time", np.arange(12.0))},
                dims=("time",),
            )
            spool = dc.spool([patch]).select(label=(2.5, 10.5))
            spool = pickle.loads(pickle.dumps(spool))
            chunked = spool.chunk(time=2.5, keep_partial=True)
            return _shown(chunked), list(chunked.chunk(time=None))

        both(run)
