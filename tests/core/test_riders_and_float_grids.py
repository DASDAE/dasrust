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
    def test_samples_beside_a_rider(self, tmp_path, dtype, start, step):
        """A sample selection a rider follows states the file's own labels,
        which the recorded grid rebuilds and a range from the row's ends
        does not.
        """

        def run_it(dc):
            patch = _cut(dc, dtype, start, step)
            depth = np.arange(len(patch.get_coord("distance"))) * 2.0
            patch = patch.update_coords(depth=("distance", depth))
            spool = _spool(dc, patch, "directory", tmp_path)
            out = [spool.select(distance=x, samples=True) for x in ((4, 10), (9, 15))]
            return [(x.get_contents(), x[0]) for x in out]

        both(run_it)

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
            return dc.spool(folder).update().chunk(distance=None)[0]

        assert both(run_it).error is None


def _lat(dc):
    """The example patch with a rider of no step, and one with a step."""
    patch = dc.get_example_patch()
    distance = patch.get_coord("distance").values
    lat = 40 + np.cumsum(np.random.default_rng(0).random(len(distance))) / 1000
    depth = 2.0 * distance
    return patch.update_coords(lat=("distance", lat), depth=("distance", depth)), lat


class TestUnknownRiders:
    """A cut rider with no step states an unknown range until its labels
    are read (#1744): `unresolved_coords`, `load_coords`, and the reads a
    bounding selection and `==` make.
    """

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_stated_then_read(self, tmp_path, where):
        """The view states lat unknown; reading it states it exactly, warning
        of the files read, and reading again reads nothing.
        """

        def run_it(dc):
            patch, _ = _lat(dc)
            view = _spool(dc, patch, where, tmp_path).select(distance=(10, 20))
            known = view.load_coords()
            again = known.load_coords()
            return (
                view.unresolved_coords,
                view.get_contents(),
                known.unresolved_coords,
                known.get_contents(),
                again is known,
                view.load_coords("depth") is view,
                list(known),
            )

        both(run_it)

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_patches_found_empty(self, tmp_path, where):
        """A patch whose uneven labels a range falls between is one of the
        spool's until its labels are read, and gone from it then.
        """

        def run_it(dc):
            views = []
            for last in (9, 7):
                x = np.array([0, 1, 3, 4, last, 10])
                coords = {"x": x, "lat": ("x", np.cumsum(x) / 7)}
                patch = dc.Patch(data=np.zeros(6), coords=coords, dims=("x",))
                views.append(_spool(dc, patch, where, tmp_path))
            view = (views[0] + views[1]).select(x=(5, 8))
            known = view.load_coords()
            return len(view), len(known), known.get_contents(), list(known)

        out = both(run_it)
        assert out.value[:2] == (2, 1)

    def test_names_not_in_the_spool(self):
        """Names the spool holds no coordinate of are refused."""

        def run_it(dc):
            patch, _ = _lat(dc)
            return dc.spool([patch]).select(distance=(10, 20)).load_coords("b", "a")

        assert both(run_it).error is not None

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_selection_bounding_an_unknown_rider(self, tmp_path, where):
        """A selection on lat reads its labels first, so the view states
        the samples it keeps; one on depth reads nothing.
        """

        def run_it(dc):
            patch, lat = _lat(dc)
            view = _spool(dc, patch, where, tmp_path).select(distance=(10, 20))
            on_lat = view.select(lat=(lat[12], lat[15]))
            on_depth = view.select(depth=(24, 30))
            return on_lat.get_contents(), list(on_lat), on_depth.get_contents()

        both(run_it)

    def test_equality_compares_as_loaded(self):
        """A view equals the spool of the patches it loads."""

        def run_it(dc):
            patch, _ = _lat(dc)
            view = dc.spool([patch]).select(distance=(10, 20))
            return view == dc.spool(list(view)), view == dc.spool([patch])

        both(run_it)

    def test_union_keeps_it_unknown(self):
        """A union of the view states lat unknown and depth with its step."""

        def run_it(dc):
            patch, _ = _lat(dc)
            view = dc.spool([patch]).select(distance=(10, 20))
            union = view + dc.spool([patch.update_attrs(tag="other")])
            return union.unresolved_coords, union.get_contents(), list(union)

        both(run_it)

    def test_merge_beside_a_stated_rider(self):
        """A merge along distance of a member a selection left stating lat
        unknown beside one stating it holds lat in both.
        """

        def run_it(dc):
            patch, _ = _lat(dc)
            cuts = ((0, 150), (150, None))
            parts = [patch.select(distance=x, samples=True) for x in cuts]
            view = dc.spool(parts).select(distance=(10, None))
            merged = view.chunk(distance=None)
            return view.unresolved_coords, merged.get_contents(), list(merged)

        both(run_it)

    @pytest.mark.parametrize("how", ["union", "chunk"])
    def test_read_in_another_kind(self, how):
        """A time rider with no step, stated unknown through a union or a
        plan, reads back as times.
        """

        def run_it(dc):
            clock = np.datetime64("2024-01-01", "ns") + np.cumsum([0, 1, 3, 4, 9, 10])
            coords = {"x": np.arange(6), "clock": ("x", clock)}
            patch = dc.Patch(data=np.zeros(6), coords=coords, dims=("x",))
            view = dc.spool([patch]).select(x=(1, 4))
            if how == "union":
                view = view + dc.spool([patch.update_attrs(tag="other")])
            else:
                view = view.chunk(x=None)
            known = view.load_coords("clock")
            return view.unresolved_coords, known.unresolved_coords, known.get_contents()

        both(run_it)


class TestDimsByOutput:
    """A plan states a rider on its own members' dims (`_dims_by_output`)."""

    def test_scalar_beside_a_rider(self):
        """A label riding x in one patch is a scalar in another, apart."""

        def run_it(dc):
            x = np.arange(6)
            one = dc.Patch(
                data=np.zeros(6),
                coords={"x": x, "label": ("x", np.cumsum(x) * 1.0)},
                dims=("x",),
                attrs={"station": "a"},
            )
            two = dc.Patch(
                data=np.zeros(6),
                coords={"x": x, "label": ((), np.array(77.0))},
                dims=("x",),
                attrs={"station": "b"},
            )
            spool = dc.spool([one, two]).chunk(x=3).select(x=(1, 4))
            return spool.unresolved_coords, spool.get_contents()

        both(run_it)


class TestRechunkAfterRiderSelection:
    """A re-chunk after a selection on a coordinate riding the plan's
    dimension in any member plans over the outputs (#1746).
    """

    def test_riding_two_ways(self):
        """A label rides distance in one patch and time in the other."""

        def make(dc, start, rides):
            time, distance = np.arange(8) + start, np.arange(3.0)
            label = 2.0 * (distance if rides == "distance" else time - start)
            coords = {"distance": distance, "time": time, "label": (rides, label)}
            dims = ("distance", "time")
            return dc.Patch(data=np.zeros((3, 8)), coords=coords, dims=dims)

        def run_it(dc):
            patches = [make(dc, 0, "distance"), make(dc, 100, "time")]
            spool = dc.spool(patches).chunk(time=3, keep_partial=True)
            out = spool.select(label=(2.0, 12.0)).chunk(time=5, keep_partial=True)
            return out.get_contents(), list(out)

        both(run_it)
