"""Foreign lazy fills retain the grid settled from their file rows."""

import dascore
import numpy as np
import pytest
from dascore.config import config_context
from dascore.extensions import LazyArray

import dasrust
from boundary import both


@pytest.fixture
def float_files(tmp_path, request):
    """Two adjacent files, optionally shifted within the fill's tolerance."""
    dtype, drift = request.param
    scalar = np.dtype(dtype).type
    directories = {dc.__name__: tmp_path / dc.__name__ for dc in (dascore, dasrust)}
    for directory in directories.values():
        directory.mkdir()
    for index, start in enumerate((0.3, 0.9 + drift)):
        coord = dascore.get_coord(start=scalar(start), step=scalar(0.1), shape=(6,))
        data = np.arange(6, dtype="float32" if index == 0 else "float64") - 3
        patch = dascore.Patch(data=data, coords={"distance": coord}, dims=("distance",))
        for directory in directories.values():
            dascore.write(patch, directory / f"part_{index}.h5", "DASDAE")
    return directories


class TestFloatFillGrid:
    """Float grids and selections preserve the reference fill's values and ids."""

    @pytest.mark.parametrize(
        "float_files",
        [(dtype, drift) for dtype in ("float32", "float64") for drift in (0, 0.005)],
        indirect=True,
    )
    @pytest.mark.parametrize("route", ["fill", "select", "select_drop", "chunk"])
    def test_file_grid(self, float_files, route):
        """Rows settle the grid before the lazy fill judges whether to read."""

        def loaded(dc):
            spool = (
                dc.spool(float_files[dc.__name__])
                .update(progress=None)
                .set_backend("lazy")
            )
            conflict = "drop" if route == "select_drop" else "raise"
            filled = spool.fill_gaps("distance", conflict=conflict)
            if route in ("select", "select_drop"):
                filled = filled.select(distance=(0.52, 1.22))
            elif route == "chunk":
                filled = filled.chunk(distance=0.4, keep_partial=True)
            with config_context(numpy_fallback="ignore"):
                patches = list(filled)
                if route == "fill":
                    assert len(patches) == 1 and patches[0].shape == (12,)
                    assert isinstance(patches[0].data, LazyArray)
                return [patch.load() for patch in patches]

        assert both(loaded).error is None
