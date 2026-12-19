"""Coordinates with no step state which way they run, and chunk by it."""

import pickle
import shutil

import dascore
import numpy as np
import pytest

from boundary import both


def _labels(values, dtype):
    return np.asarray(values, dtype=dtype)


class TestDirectionSummary:
    """Only a nontrivial numeric coordinate without a grid needs direction."""

    @pytest.mark.parametrize("dtype", ["int64", "float64", "datetime64[ns]"])
    @pytest.mark.parametrize(
        "values",
        [[0, 2, 5], [5, 2, 0], [0, 5, 2], [4], [0, 2, 4], []],
    )
    def test_summary(self, values, dtype):
        """Summary fields distinguish ascending, descending and unordered labels."""
        outcome = both(
            lambda dc: (
                dc.get_coord(data=_labels(values, dtype)).to_summary().model_dump()
            )
        )
        assert outcome.error is None

    @pytest.mark.parametrize("kwargs", [{"shape": (3,)}, {"data": [[0, 2], [5, 9]]}])
    def test_partial_and_multidimensional(self, kwargs):
        """A blank or multidimensional coordinate has no ordering direction."""
        outcome = both(lambda dc: dc.get_coord(**kwargs).to_summary().direction)
        assert outcome.error is None
        assert outcome.value is None


# Times with no step, in seconds: two patches running opposite ways over one
# span; lone samples beside one direction, and one equally far from both;
# a lone sample after the patch reaching furthest.
CASES = {
    "overlapping": ([9, 7, 4], [5, 8, 10]),
    "lone_each_side": ([0, 1, 3], [4], [12, 9, 8], [7], [20]),
    "lone_tied": ([3, 1, 0], [5], [7, 8, 10]),
    "furthest_reach": ([1, 2, 40], [10, 9, 5], [41]),
}


def _patches(dc, values):
    return [
        dc.Patch(
            data=np.asarray(times, dtype=float),
            coords={"time": np.asarray(times, dtype=float)},
            dims=("time",),
        ).set_units(time="s")
        for times in values
    ]


def _spool(dc, values, storage, root):
    if storage == "directory":
        # dascore writes the files once, so both libraries read the same ids
        files = root / "files"
        if not files.exists():
            files.mkdir()
            for number, patch in enumerate(_patches(dascore, values)):
                patch.io.write(files / f"{number}.h5", "DASDAE")
        copy = root / dc.__name__
        if not copy.exists():
            shutil.copytree(files, copy)
        return dc.spool(copy).update(progress=None)
    spool = dc.spool(_patches(dc, values))
    return pickle.loads(pickle.dumps(spool)) if storage == "pickle" else spool


class TestDirectionChunks:
    """Chunks and reports keep directions apart, from memory, pickles and indexes."""

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("storage", ["memory", "pickle", "directory"])
    def test_chunk(self, case, reverse, storage, tmp_path):
        """The plan, its patches and the coverage are dascore's."""
        values = CASES[case][::-1] if reverse else CASES[case]

        def run(dc):
            spool = _spool(dc, values, storage, tmp_path)
            tolerance = 2 * dc.get_quantity("s")
            members = spool.chunk_plan(time=None, tolerance=tolerance).members
            return (
                members[["output_id", "_patch_row"]],
                list(spool.chunk(time=None, tolerance=tolerance)),
                spool.get_coverage("time", tolerance=tolerance),
            )

        assert both(run).error is None
