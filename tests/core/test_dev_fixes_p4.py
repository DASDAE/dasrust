"""
Boundary tests for dascore dev's changes in the P4 pin move: float grids the
index records (#1742) place selections and chunk members on the labels their
files hold, float32 ones too.
"""

import tempfile
from pathlib import Path

import dascore
import numpy as np
import pytest

from boundary import both


def _cut(dc, dtype, start, step):
    """A patch whose distance grid is cut from one three times as long."""
    kind = np.dtype(dtype).type
    grid = dc.get_coord(start=kind(start), step=kind(step), shape=(300,))
    patch = dc.get_example_patch().update_coords(distance=grid)
    return patch.select(distance=(100, 200), samples=True)


def _spool(dc, patch, where, tmp_path):
    """The patch in a memory spool, or in a directory of its own file."""
    if where == "memory":
        return dc.spool([patch])
    folder = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))
    dascore.write(dascore.Patch(patch), folder / "cut.h5", "DASDAE")
    return dc.spool(folder).update()


GRIDS = [("float32", 0.3, 0.1), ("float32", -1000.3, 0.1), ("float64", -1000.3, 0.1)]


class TestRecordedFloatGrids:
    """Selections and chunks on a float grid cut from a longer one."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize(("dtype", "start", "step"), GRIDS)
    def test_selection_between_samples(self, tmp_path, where, dtype, start, step):
        """A selection between samples states the labels that load."""

        def run_it(dc):
            patch = _cut(dc, dtype, start, step)
            labels = patch.get_array("distance").astype(np.float64)
            bounds = (labels[3] + step / 3, labels[90] + step / 3)
            spool = _spool(dc, patch, where, tmp_path).select(distance=bounds)
            return spool.get_contents()[["distance_min", "distance_max"]], spool[0]

        assert both(run_it).error is None

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize(("dtype", "start", "step"), GRIDS)
    def test_chunk_after_selection(self, tmp_path, where, dtype, start, step):
        """A chunk of a selection neither drops nor repeats a sample."""

        def run_it(dc):
            patch = _cut(dc, dtype, start, step)
            labels = patch.get_array("distance").astype(np.float64)
            bounds = (labels[2] - step / 4, labels[95] + step / 4)
            spool = _spool(dc, patch, where, tmp_path).select(distance=bounds)
            chunked = spool.chunk(distance=10 * step)
            frame = chunked.get_contents()[["distance_min", "distance_max"]]
            return frame, list(chunked)

        assert both(run_it).error is None

    @pytest.mark.parametrize(("dtype", "start", "step"), GRIDS)
    def test_files_cut_from_one_grid_merge(self, tmp_path, dtype, start, step):
        """Files cut from one float grid merge from their rows on its labels."""

        def run_it(dc):
            kind = np.dtype(dtype).type
            grid = dc.get_coord(start=kind(start), step=kind(step), shape=(300,))
            patch = dc.get_example_patch().update_coords(distance=grid)
            folder = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))
            for k in range(3):
                part = patch.select(distance=(100 * k, 100 * (k + 1)), samples=True)
                dascore.write(dascore.Patch(part), folder / f"{k}.h5", "DASDAE")
            out = dc.spool(folder).update().chunk(distance=None)[0]
            # its coordinates' order differs (STATUS-p3.md, P4), not their labels
            return out.get_coord("distance"), out.attrs, np.asarray(out.data)

        assert both(run_it).error is None
