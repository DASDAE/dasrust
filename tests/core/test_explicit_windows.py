"""
Boundary tests for the MVP slice's last verb (MV3): `select` with explicit
windows, each compared with dascore at the pin.
"""

import pickle
import shutil
from collections import UserDict

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both
from core.rider_cases import (
    _bounds,
    _pick,
    _values,
    build_patch,
    materialize,
    rider_case,
)

T0 = np.datetime64("2020-01-03T00:00:00")
SEC = np.timedelta64(1, "s")


def _seen(spool):
    """A spool's length, contents and patches, each read now."""
    return len(spool), spool.get_contents(), list(spool)


def _gappy(dc, where, root):
    """Four example patches a second apart, in memory or in a directory."""
    if where == "memory":
        return dc.get_example_spool("random_das", time_gap=1, length=4)
    pristine, work = root / "gappy", root / "gappy_work"
    if not pristine.exists():
        spool = dascore.get_example_spool("random_das", time_gap=1, length=4)
        dascore.examples.spool_to_directory(spool, pristine)
        (pristine / ".dascore_index.sqlite3").unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(pristine, work)
    return dc.spool(work).update(progress=None)


DISTANCES = np.array([[10, 20], [100, 150], [10, 20]])
TIMES = np.array([[T0, T0 + 2 * SEC], [T0 + 9 * SEC, T0 + 30 * SEC]])
OPEN = np.array([[None, None], [0, 30]], dtype=object)

WINDOWS = {
    "distance": lambda s: s.select(distance=DISTANCES),
    "time": lambda s: s.select(time=TIMES),
    "time_strings": lambda s: s.select(
        time=[["2020-01-03T00:00:01", "2020-01-03T00:00:12"]]
    ),
    "boxes": lambda s: s.select(time=TIMES, distance=OPEN),
    "boxes_distance_first": lambda s: s.select(distance=OPEN, time=TIMES),
    "open_end": lambda s: s.select(distance=[[None, 50]]),
    "infinity": lambda s: s.select(distance=[[np.inf, 250]]),
    "reversed": lambda s: s.select(distance=[[20, 10]]),
    "between_samples": lambda s: s.select(distance=[[10.2, 10.8]]),
    "outside": lambda s: s.select(distance=[[1000, 2000]]),
    "empty": lambda s: s.select(distance=np.empty((0, 2))),
    "quantity": lambda s: s.select(
        distance=np.array([[1, 2]]) * dascore.get_unit("dam")
    ),
    "attr_too": lambda s: s.select(distance=DISTANCES, tag="random"),
    "range_too": lambda s: s.select(distance=DISTANCES, time=(None, T0 + 10 * SEC)),
    "after_select": lambda s: s.select(time=(T0 + 5 * SEC, None)).select(
        distance=DISTANCES
    ),
    "coords_namespace": lambda s: s.select(_coords={"distance": DISTANCES}),
    "chunked": lambda s: s.select(distance=DISTANCES).chunk(time=3),
    "merged": lambda s: s.select(distance=DISTANCES).chunk(time=None),
    "chunk_distance": lambda s: s.select(distance=DISTANCES).chunk(distance=5),
    "selected": lambda s: s.select(distance=DISTANCES).select(
        time=(T0 + 3 * SEC, T0 + 12 * SEC)
    ),
    "selected_distance": lambda s: s.select(distance=DISTANCES).select(
        distance=(15, 120)
    ),
    "windows_twice": lambda s: s.select(distance=DISTANCES).select(time=TIMES[:1]),
    "of_a_chunk": lambda s: s.chunk(time=5).select(distance=DISTANCES[:2]),
    "of_a_merge": lambda s: s.chunk(time=None).select(time=TIMES),
    "indexed": lambda s: s.select(distance=DISTANCES)[4],
    "sliced": lambda s: s.select(distance=DISTANCES)[2:5],
    "sorted": lambda s: s.select(distance=DISTANCES).sort("time"),
    "samples": lambda s: s.select(distance=DISTANCES, samples=True),
    "relative": lambda s: s.select(distance=DISTANCES, relative=True),
    "row_counts": lambda s: s.select(distance=DISTANCES, time=TIMES),
    "duration_on_time": lambda s: s.select(time=[[SEC, 2 * SEC]]),
    "string_on_numbers": lambda s: s.select(distance=[["a", "b"]]),
    "one_dimensional": lambda s: s.select(distance=np.array([10, 20])),
    "two_infinities": lambda s: s.select(distance=[[np.inf, np.inf]]),
}


def window_case(seed: int):
    """A seeded rider spool's specs and explicit windows on it."""
    # the runs of windows' pieces are planned otherwise (a deviation)
    patches = [
        {**p, "x": ("float", p["x"][1])} if p["x"][0] == "runs" else p
        for p in rider_case(seed)
    ]
    values = _values(patches)
    rng = np.random.default_rng([seed, 9])
    names = _pick(rng, [["x"], ["time"], ["x", "time"], ["time", "x"], ["y"]])
    names = [x for x in names if x in values] or ["x"]
    rows = int(rng.integers(1, 4))
    windows = {}
    for name in names:
        pairs = [_bounds(rng, list(_pick(rng, values[name]))) for _ in range(rows)]
        windows[name] = np.array(pairs, dtype=object)
    then = _pick(rng, [None, "chunk", "select"])
    return patches, windows, then


def run_windows(dc, patches, windows, then, paths=None):
    """
    The windows' pieces of the seeded spool, or a chunk or select of them.
    Windows on the rider `y` leave out its units and step columns in
    dascore's contents, its envelope placed last (a deviation), so they
    are compared without them, the columns sorted, and not followed by
    another view.
    """
    if paths is None:
        spool = dc.spool([build_patch(dc, spec) for spec in patches])
    else:
        spool = dc.spool(paths[dc.__name__])
    pieces = spool.select(**windows)
    then = None if "y" in windows else then
    if then == "chunk":
        pieces = pieces.chunk(x=2, keep_partial=True)
    elif then == "select":
        pieces = pieces.select(x=(None, 3))
    count, contents, patches = _seen(pieces)
    if "y" in windows:
        contents = contents.drop(columns=["y_units", "y_step"], errors="ignore")
        contents = contents[sorted(contents.columns)]
    return count, contents, patches


class TestRiderWindows:
    """Seeded spools of riders and exact grids, windowed."""

    @pytest.mark.parametrize("case", range(40))
    def test_memory(self, case):
        """Patches in memory."""
        patches, windows, then = window_case(case)
        for after in {None, then}:
            both(run_windows, patches, windows, after)

    @pytest.mark.parametrize("case", range(40))
    def test_directory(self, case, tmp_path):
        """DASDAE files indexed by dascore."""
        patches, windows, then = window_case(case)
        paths = materialize(patches, tmp_path)
        for after in {None, then}:
            both(run_windows, patches, windows, after, paths)


class TestExplicitWindows:
    """Each window's piece of each patch, unjoined, as dascore plans them."""

    @pytest.mark.parametrize("name", sorted(WINDOWS))
    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_windows(self, tmp_path, where, name):
        """The pieces' length, contents and patches."""

        def run(dc):
            out = WINDOWS[name](_gappy(dc, where, tmp_path))
            return out if isinstance(out, dascore.Patch) else _seen(out)

        both(run)

    def test_outputs_read_no_file(self, tmp_path):
        """Windows of a chunk's outputs are cut to the samples the index tells."""

        def pieces(dc):
            chunked = _gappy(dc, "directory", tmp_path).chunk(time=5)
            assert len(chunked) == 4
            for path in (tmp_path / "gappy_work").glob("*.hdf5"):
                path.unlink()
            return chunked.select(time=TIMES).get_contents()

        assert len(both(pieces).value) == 4

    def test_riders(self):
        """A coordinate riding a cut dimension is cut with it."""

        def run(dc):
            patches = []
            for p in _gappy(dc, "memory", None):
                lat = np.arange(p.shape[0]) * 2.0
                patches.append(p.update_coords(lat=("distance", lat)))
            spool = dc.spool(patches)
            return (
                _seen(spool.select(distance=DISTANCES)),
                _seen(spool.select(time=TIMES, distance=np.array([[10, 20], [5, 9]]))),
            )

        both(run)

    def test_lacking_the_dimension(self):
        """A window open at both ends keeps a patch lacking its dimension."""

        def run(dc):
            spool = _gappy(dc, "memory", None)
            flat = spool[0].select(distance=0).squeeze("distance")
            mixed = dc.spool([spool[0], flat])
            spans = np.array([[None, None], [10, 20]], dtype=object)
            return _seen(mixed.select(distance=spans))

        both(run)

    def test_irregular(self):
        """A coordinate with no step is clipped to the labels it holds."""

        def run(dc):
            patch = dc.get_example_patch()
            labels = np.cumsum(np.linspace(1, 3, patch.shape[0]))
            patch = patch.update_coords(distance=labels)
            return _seen(dc.spool([patch]).select(distance=[[5, 40], [41.5, 41.9]]))

        both(run)

    def test_several_on_an_irregular_rider(self):
        """Each piece states the ends its own window leaves of the rider."""

        def run(dc):
            x = np.arange(12)
            coords = {"x": x, "lat": ("x", np.cumsum(1 + x % 3) * 1.0)}
            patch = dc.Patch(np.arange(12.0), coords=coords, dims=("x",))
            pieces = dc.spool([patch]).select(lat=[[3, 9], [10, 17], [0, 30]])
            ends = pieces.get_contents()[["lat_min", "lat_max", "x_min", "x_max"]]
            return ends, list(pieces)

        both(run)

    @pytest.mark.parametrize("windows", [OPEN[:1], [[4, 9]]], ids=["open", "closed"])
    def test_over_a_patch_left_empty(self, windows):
        """A range between two labels of the first patch, then windows."""

        def run(dc):
            patches = [
                dc.Patch(np.arange(4.0), coords={"x": x}, dims=("x",))
                for x in ([0.0, 1, 5, 9], [2.0, 3, 4, 7])
            ]
            return _seen(dc.spool(patches).select(x=(2, 4)).select(x=windows))

        both(run)

    @pytest.mark.parametrize("verb", ["select", "cut"])
    @pytest.mark.parametrize("start, step", [(0, 1), (T0, np.timedelta64(1, "ms"))])
    def test_long_record(self, start, step, verb):
        """Windows find their samples in a record of more labels than memory
        has room for.
        """
        count = 10**12
        windows = [[10, 20], [count // 2, count // 2 + 3], [count - 5, count + 5]]

        def run(dc):
            x = dc.get_coord(start=start, step=step, shape=(count,))
            data = np.broadcast_to(np.float32(0), (count,))
            spool = dc.spool([dc.Patch(data, coords={"x": x}, dims=("x",))])
            return _seen(getattr(spool, verb)(x=start + np.array(windows) * step))

        assert both(run).error is None

    def test_non_dimensional(self):
        """A coordinate off the dimensions windows alone."""

        def run(dc):
            patch = dc.get_example_patch()
            patch = patch.update_coords(lat=("distance", np.arange(patch.shape[0])))
            spool = dc.spool([patch])
            boxes = spool.select(lat=[[3, 5]], time=[[None, None]])
            return _seen(spool.select(lat=[[3, 5]])), _seen(boxes)

        both(run)

    def test_pickle(self, tmp_path):
        """Pieces, and a slice of them, pickle and load the same."""

        def pieces(dc):
            spool = _gappy(dc, "directory", tmp_path)
            return spool.select(time=TIMES, distance=OPEN)

        again = lambda x: pickle.loads(pickle.dumps(x))  # noqa
        both(lambda dc: _seen(again(pieces(dc))))
        both(lambda dc: _seen(again(pieces(dc)[1:])))
        both(lambda dc: _seen(again(pieces(dc)).chunk(time=1)))

    def test_class(self):
        """The refusal is gone: select is dasrust's own."""
        assert "select" in vars(dasrust.Spool)
        spool = dasrust.get_example_spool("random_das")
        assert len(spool.select(distance=DISTANCES)) == 9


class TestRiderReplan:
    """A re-plan of a plan's members states their riders by the samples kept."""

    def test_rechunk_of_a_selected_merge(self):
        """A merge selected to one sample and merged again (spool chain
        438): the rider is cut to that sample, not one past it.
        """

        def run(dc):
            ms = np.timedelta64(1, "ms")
            time = dc.get_coord(start=0 * ms, step=ms, shape=(4,))
            patch = dc.Patch(
                data=np.arange(4.0),
                coords={"time": time, "label": ("time", np.arange(4) * 2.0)},
                dims=("time",),
            )
            merged = dc.spool([patch]).select(time=(0 * ms, ms)).chunk(time=None)
            view = merged.select(time=(ms, ms))
            return _seen(view.chunk(time=None)), _seen(view.fill_gaps(time=0.002))

        both(run)


class TestReviewMv3:
    """The counterpart review's findings on explicit windows."""

    def test_open_window_keeps_nan_labels(self):
        """A piece whose window spans a dimension another piece cuts keeps
        all its samples there, NaN labels too.
        """

        def run(dc):
            patch = dc.Patch(
                data=np.arange(9).reshape(3, 3),
                coords={"x": np.arange(3), "y": np.array([0.0, np.nan, 2.0])},
                dims=("x", "y"),
            )
            spans = np.array([[None, None], [0, 0]], dtype=object)
            return _seen(dc.spool([patch]).select(x=[[0, 1], [0, 1]], y=spans))

        both(run)

    def test_margin_from_the_loaded_step(self):
        """Sample bounds take the step of the coordinate as it loads."""

        def run(dc):
            x = dc.get_coord(data=np.array([0.0, 1.0, 2.0, 4.0]), snap=False)
            patch = dc.Patch(data=np.arange(4.0), coords={"x": x}, dims=("x",))
            spool = dc.spool([patch]).select(x=(0.0, 2.0))
            return _seen(spool.select(x=[[1.0 + 5e-10, 2.0]]))

        both(run)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"_coords": "UserDict"},
            {"_attrs": {"tag": "random"}, "_coords": {"distance": DISTANCES}},
            {"_attrs": {"distance": 1}, "_coords": {"distance": DISTANCES}},
        ],
    )
    def test_namespaces(self, kwargs):
        """Windows in any mapping, beside attrs, conflicts refused."""
        if kwargs.get("_coords") == "UserDict":
            kwargs = {"_coords": UserDict({"distance": DISTANCES})}
        both(lambda dc: _seen(_gappy(dc, "memory", None).select(**kwargs)))

    @pytest.mark.parametrize("name", ["duration_on_time", "string_on_numbers"])
    def test_failure_kept_until_asked(self, name):
        """A planning failure raises when the pieces are first asked for."""

        def run(dc):
            pieces = WINDOWS[name](_gappy(dc, "memory", None))
            return len(pieces)

        both(lambda dc: WINDOWS[name](_gappy(dc, "memory", None)) is not None)
        both(run)


def test_windows_on_a_spool_a_range_left_empty():
    """A spool of no patches has no pieces."""

    def cut(dc):
        patch = dc.Patch(np.zeros(4), coords={"x": np.arange(4)}, dims=("x",))
        return len(dc.spool([patch]).select(x=(50, 60)).select(x=[[1, 3]]))

    assert both(cut).value == 0
