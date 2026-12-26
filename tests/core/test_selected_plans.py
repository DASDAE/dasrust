"""
Plans and reports over what a selection left of a coordinate the index
tells only in part: its ends where it has no step, its runs up to a
number of them. The labels kept are then read from the patches. Each test
compares with dascore, the warning of the files read included.
"""

import pickle
import shutil

import dascore
import numpy as np
import pytest

from boundary import both
from core.rider_cases import materialize, plan_chain, run_plan_chain

T0 = np.datetime64("2024-01-01", "ns")
MS = np.timedelta64(1, "ms")
WHERES = ("memory", "directory", "union")


def _uneven(dc, k):
    """Labels of no step."""
    return T0 + (np.array([0, 1, 3, 4, 7, 8, 9, 13]) + 20 * k) * MS


def _runs(dc, k):
    """Three runs of a millisecond, holes between them."""
    starts = [T0 + (x + 40 * k) * MS for x in (0, 7, 20)]
    runs = [dc.get_coord(start=x, step=MS, shape=(4,)) for x in starts]
    return dc.core.concat_coords(*runs)


def _rounded(dc, k):
    """Two runs of a third of a millisecond, which no nanosecond states."""
    starts = [T0 + (x + 40 * k) * MS for x in (0, 11)]
    runs = [dc.get_coord(start=x, step=(1, 3000), shape=(12,)) for x in starts]
    return dc.core.concat_coords(*runs)


LABELS = {"uneven": _uneven, "runs": _runs, "rounded": _rounded}


def _patches(dc, labels):
    """Three patches along time, `depth` riding it unevenly in the second."""
    out = []
    for k in range(3):
        time = LABELS[labels](dc, k)
        n = len(time)
        coords = {"channel": np.arange(2), "time": time}
        if k == 1:
            coords["depth"] = ("time", np.cumsum(np.arange(n) % 3 + 1.0))
        data = np.arange(2.0 * n).reshape(2, n) + 100 * k
        out.append(dc.Patch(data=data, coords=coords, dims=("channel", "time")))
    return out


def _spool(dc, labels, where, root):
    """The patches in memory, in files, or the first in memory beside files."""
    if where == "memory":
        return dc.spool(_patches(dc, labels))
    pristine, folder = root / "pristine", root / "files"
    if not pristine.exists():
        pristine.mkdir()
        for k, patch in enumerate(_patches(dascore, labels)):
            patch.io.write(pristine / f"{k}.h5", "DASDAE")
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(pristine, folder)
    files = dc.spool(folder).update(progress=None)
    if where == "directory":
        return files
    return dc.spool(_patches(dc, labels)[:1]) + files[1:]


def _at(ms):
    return T0 + np.timedelta64(int(ms * 1_000_000), "ns")


SELECTIONS = {
    # inside the labels, at neither end of them
    "range": [{"time": (_at(2.5), _at(47.5))}],
    # between two labels of the first patch, which keeps none
    "emptied": [{"time": (_at(4.8), _at(6.2))}, {"time": (_at(5), None)}],
    "samples": [{"time": (2, -1), "samples": True}],
    "relative": [{"time": (2.5 * MS, None), "relative": True}],
    "rider": [{"depth": (3.0, 12.0)}],
}
PLANS = {
    "windows": lambda s: s.chunk(time=3 * MS, keep_partial=True),
    "merge": lambda s: s.chunk(time=None),
    "concatenate": lambda s: s.concatenate(time=None),
    "cut": lambda s: s.cut(time=np.array([[_at(2), _at(8.4)], [_at(41), _at(60)]])),
    "channels": lambda s: s.chunk(channel=1),
    "again": lambda s: s.chunk(time=30 * MS, keep_partial=True).chunk(time=4 * MS),
}
REPORTS = {
    "gaps": lambda s: s.get_gaps(),
    "coverage": lambda s: s.get_coverage(),
}


def _selected(dc, labels, where, root, selection):
    spool = _spool(dc, labels, where, root)
    for step in SELECTIONS[selection]:
        spool = spool.select(**step)
    return spool


class TestPlansOfWhatIsLeft:
    """Plans go by the labels a selection keeps, whatever the index tells."""

    @pytest.mark.parametrize("where", WHERES)
    @pytest.mark.parametrize("selection", SELECTIONS)
    @pytest.mark.parametrize("labels", LABELS)
    @pytest.mark.parametrize("plan", PLANS)
    def test_planned(self, tmp_path, plan, labels, selection, where):
        """The outputs, their contents, and what planning them read."""

        def run(dc):
            spool = _selected(dc, labels, where, tmp_path, selection)
            out = PLANS[plan](spool)
            return len(out), out.get_contents(), list(out)

        both(run)

    @pytest.mark.parametrize("where", WHERES)
    @pytest.mark.parametrize("selection", SELECTIONS)
    @pytest.mark.parametrize("labels", LABELS)
    @pytest.mark.parametrize("report", REPORTS)
    def test_reported(self, tmp_path, report, labels, selection, where):
        """The gaps and the cover of what is left."""
        both(
            lambda dc: REPORTS[report](
                _selected(dc, labels, where, tmp_path, selection)
            )
        )

    @pytest.mark.parametrize("case", range(150))
    def test_seeded(self, case):
        """One spool of riders and grids, up to two selections, and plans."""
        patches, steps, plans = plan_chain(case)
        both(run_plan_chain, patches, steps, plans)

    @pytest.mark.parametrize("case", range(150, 180))
    def test_seeded_directory(self, case, tmp_path):
        """The same of the patches' files."""
        patches, steps, plans = plan_chain(case)
        both(run_plan_chain, patches, steps, plans, materialize(patches, tmp_path))


class TestFloatLabels:
    """Float labels a tenth apart, of which no step says the last digits."""

    @staticmethod
    def _patch(dc, dtype, count):
        x = dc.get_coord(start=0.3, step=0.1, shape=(count,))
        if dtype == "float32":
            x = x.values.astype(dtype)
        coords = {"x": x, "channel": [0.0]}
        data = np.arange(float(count))[:, None]
        return dc.Patch(data, coords=coords, dims=("x", "channel"))

    @pytest.mark.parametrize(
        "selection",
        [
            {"x": (0.51, 0.59)},
            {"x": (0.5, 0.5)},
            {"x": (0.4, 0.7)},
            {"x": (1, 3), "samples": True},
            {"x": (0.1, 0.3), "relative": True},
        ],
        ids=["between labels", "one label", "range", "samples", "relative"],
    )
    @pytest.mark.parametrize("size", [0.5, None])
    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    def test_a_chunk_selected(self, dtype, size, selection):
        """Each output states the labels it keeps of its part of the grid."""

        def run(dc):
            chunks = dc.spool([self._patch(dc, dtype, 10)]).chunk(x=size)
            left = chunks.select(**selection)
            return len(left), left.get_contents(), list(left)

        both(run)

    @pytest.mark.parametrize("plan", [{"x": None}, {"x": 0.3}, {"channel": None}])
    def test_a_single_label_left(self, plan):
        """The last label of single precision, more than a double's
        rounding from where the step places it.
        """

        def run(dc):
            patch = self._patch(dc, "float32", 1002)
            last = float(patch.get_array("x")[-1])
            made = dc.spool([patch]).select(x=(last, None)).chunk(**plan)
            return len(made), made.get_contents(), list(made)

        both(run)


class TestPickledViews:
    """An unpickled view plans as the one it was pickled of."""

    @pytest.mark.parametrize("selection", SELECTIONS)
    @pytest.mark.parametrize("labels", LABELS)
    def test_planned(self, tmp_path, labels, selection):
        """Selected, sent through a pickle, then cut into windows."""

        def run(dc):
            spool = _selected(dc, labels, "directory", tmp_path, selection)
            out = PLANS["windows"](pickle.loads(pickle.dumps(spool)))
            return out.get_contents(), list(out)

        both(run)


class TestManyRuns:
    """A coordinate of more runs than the index lists is read where it is cut."""

    @pytest.mark.parametrize("selected", [False, True])
    @pytest.mark.parametrize("plan", [*PLANS, *REPORTS])
    def test_planned(self, tmp_path, plan, selected):
        """Whole, and after a range."""

        def run(dc):
            with dascore.config_context(max_index_runs=2):
                spool = _spool(dc, "runs", "directory", tmp_path)
                if selected:
                    spool = spool.select(time=(_at(2.5), _at(47.5)))
                out = {**PLANS, **REPORTS}[plan](spool)
                return out if plan in REPORTS else (out.get_contents(), list(out))

        both(run)


class TestGoneFiles:
    """A plan which must read a file that is gone says so."""

    @pytest.mark.parametrize("how", ["deleted", "replaced"])
    @pytest.mark.parametrize("selected", [False, True])
    @pytest.mark.parametrize("plan", ["windows", "merge", "concatenate"])
    def test_planned(self, tmp_path, plan, selected, how):
        """The file is deleted, or no patch is in it any more."""

        def run(dc):
            spool = _spool(dc, "uneven", "directory", tmp_path)
            if selected:
                spool = spool.select(time=(_at(2.5), _at(47.5)))
            len(spool)
            file = tmp_path / "files" / "0.h5"
            file.unlink()
            if how == "replaced":
                shutil.copy(__file__, file)
            return len(PLANS[plan](spool))

        both(run)
