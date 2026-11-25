"""
Boundary tests for the last dascore-suite bugs with daso3 in dascore's place
(H1e): each compares daso3 with dascore at the pin.
"""

import dascore
import numpy as np
import pytest
from dascore.utils.time import to_timedelta64

from boundary import both

_T0 = np.datetime64("2024-01-02T00:00:00")


def _halves(dc, step, count, where, root):
    """One patch on an exact grid, cut in two, in memory or in files."""
    coord = dc.get_coord(start=_T0, step=step, shape=(count,))
    data = np.arange(2 * count).reshape(2, count)
    whole = dc.Patch(data=data, coords={"x": coord, "y": [0, 1]}, dims=("y", "x"))
    pieces = [(0, count // 2), (count // 2, None)]
    spool = dc.spool([whole.select(x=x, samples=True) for x in pieces])
    if where == "memory":
        return spool
    folder = root / f"halves_{dc.__name__}"
    dascore.examples.spool_to_directory(
        _halves(dascore, step, count, "memory", root), folder
    )
    return dc.spool(folder).update(progress=None)


class TestSampleSelectedViews:
    """A view selected by samples on a fractional grid chunks as its load does."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize(
        "step, count, samples, length",
        [
            ((1, 3000), 9000, (1000, None), 1.001),
            ((1, 3000), 9000, (1001, -7), 0.5003),
            ((1, 1024), 3000, (3, None), 0.0098),
            ((-1, 1024), 3000, (3, 2000), 0.0098),
            ((1, 3), 90, (1, None), 2.5),
            ((1, 7), 700, (5, None), 3.3),
        ],
    )
    def test_view_chunks_as_its_load(
        self, tmp_path, where, step, count, samples, length
    ):
        """Windows of the view hold the samples its loaded patches' windows do."""

        def chunk(dc):
            view = _halves(dc, step, count, where, tmp_path).select(
                x=samples, samples=True
            )
            loaded = dc.spool([patch.new() for patch in view])
            kwargs = dict(x=to_timedelta64(length), keep_partial=True)
            out = [
                [p.get_coord("x").values.tolist() for p in x.chunk(**kwargs)]
                for x in (view, loaded)
            ]
            assert out[0] == out[1], "the view and its load differ"
            return out[0]

        both(chunk)
