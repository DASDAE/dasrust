"""
Boundary tests for `Spool.chunk_plan` (CP1): the plan a chunk makes, its
outputs, members and parameters compared with dascore's at the pin, on the
inventory example's patch whole, split at an epoch, split between its two
zones, and as a directory of those pieces, and on spools whose members
start for each reason.
"""

import shutil

import dascore
import numpy as np
import pandas as pd
import pytest

import dasrust
from boundary import both

SEC = np.timedelta64(1, "s")
MS = np.timedelta64(1, "ms")
T0 = np.datetime64("2020-01-01T00:00:00", "ns")


def _pieces(dc, kind):
    """The inventory example's patch whole, split at an epoch or its zones."""
    patch = dc.examples.inventory_patch_pair()[0]
    time = patch.get_coord("time")
    if kind == "pair":
        return [patch]
    if kind == "epochs":
        middle = time.values[len(time) // 2]
        return [
            patch.select(time=(None, middle - time.step)),
            patch.select(time=(middle, None)),
        ]
    return [patch.select(distance=(None, 99)), patch.select(distance=(100, None))]


def _spool(dc, kind, root=None):
    """A spool of the pieces, in memory or (`root` given) a directory."""
    if root is None:
        return dc.spool(_pieces(dc, kind))
    folder = root / kind
    if not folder.exists():
        folder.mkdir(parents=True)
        for num, piece in enumerate(_pieces(dascore, kind)):
            piece.io.write(folder / f"{num}.h5", "DASDAE")
    copy = root / f"{kind}_{dc.__name__}"
    if not copy.exists():
        shutil.copytree(folder, copy)
    return dc.spool(copy).update(progress=None)


def _plan(plan):
    """
    What a plan states: its frames, dimension, value and parameters; of
    dascore's outputs, the public columns, and of its members those dasrust
    holds too (docs/deviations.md).
    """
    outputs = plan.outputs[[x for x in plan.outputs if not x.startswith("_")]]
    private = [f"_{plan.dim}_source_envelope", "_held"]
    members = plan.members.drop(columns=private, errors="ignore")
    return outputs, members, plan.dim, plan.value, plan.params


def _at(dc, steps, count=10):
    """A two-channel patch whose first time is `steps` milliseconds on."""
    start = T0 + np.timedelta64(round(steps * 1_000_000), "ns")
    time = dc.get_coord(start=start, step=MS, shape=(count,))
    data = np.arange(2 * count, dtype=np.float64).reshape(2, count)
    coords = {"distance": np.arange(2), "time": time}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


CALLS = {
    "merge": dict(time=None),
    "length": dict(time=2 * SEC),
    "overlap": dict(time=2 * SEC, overlap=SEC / 2, keep_partial=True),
    "seconds": dict(time=1.5),
    "tolerance": dict(time=None, tolerance=2),
    "max_shift": dict(time=None, max_shift=0.1),
    "distance": dict(distance=None, conflict="drop"),
    "distance_length": dict(distance=40, conflict="drop"),
    "size": dict(time=dascore.get_quantity("100 kB")),
    "keep_first": dict(time=None, conflict="keep_first"),
}

# The orders that a patch's labels may lie in.
ORDERS = {
    "ascending": lambda x: x,
    "descending": lambda x: x[::-1],
    "ascending but for a cut": lambda x: np.roll(x, 40),
    "ascending and repeated": lambda x: np.repeat(x, np.arange(len(x)) % 50 // 49 + 1),
}


class TestChunkPlan:
    """Plans of the example's pieces."""

    @pytest.mark.parametrize("name", sorted(CALLS))
    @pytest.mark.parametrize("kind", ["pair", "epochs", "zones"])
    def test_memory(self, kind, name):
        """Patches in memory."""
        both(lambda dc: _plan(_spool(dc, kind).chunk_plan(**CALLS[name])))

    @pytest.mark.parametrize("name", sorted(CALLS))
    @pytest.mark.parametrize("kind", ["epochs", "zones"])
    def test_directory(self, kind, name, tmp_path_factory):
        """DASDAE files indexed by each library."""
        root = tmp_path_factory.getbasetemp() / "chunk_plan_directory"
        both(lambda dc: _plan(_spool(dc, kind, root).chunk_plan(**CALLS[name])))

    @pytest.mark.parametrize("name", ["merge", "length", "overlap", "size"])
    def test_matches_chunk(self, name):
        """Each output spans what its patch loads, its members' samples."""
        spool = _spool(dasrust, "epochs")
        plan, chunked = spool.chunk_plan(**CALLS[name]), spool.chunk(**CALLS[name])
        assert len(plan.outputs) == len(chunked)
        members = plan.members.groupby("output_id")
        for (_, row), patch in zip(plan.outputs.iterrows(), chunked, strict=True):
            time = patch.get_coord("time")
            assert (row["time_min"], row["time_max"]) == (time.min(), time.max())
            held = members.get_group(row["output_id"])
            assert held["time_min"].min() == time.min()
            assert held["time_max"].max() == time.max()

    def test_reads_no_file(self, tmp_path_factory):
        """Planning a directory's chunk opens no file."""
        root = tmp_path_factory.getbasetemp() / "chunk_plan_unread"

        def run(dc):
            spool = _spool(dc, "epochs", root)
            files = sorted(spool.get_contents()["source_path"])
            folder = root / f"epochs_{dc.__name__}"
            for path in files:
                (folder / path).rename(folder / f"{path}.aside")
            try:
                return _plan(spool.chunk_plan(time=2 * SEC))
            finally:
                for path in files:
                    (folder / f"{path}.aside").rename(folder / path)

        both(run)


SEAMS = {
    # contiguous, a gap, and a seam only tolerance joins
    "reasons": ([0, 10, 30, 40.3], dict(time=None, tolerance=1.5)),
    "windows": ([0, 10, 30, 40.3], dict(time=5 * MS)),
    "drift": ([i * 10 + 0.15 * i for i in range(3)], dict(time=None)),
    "late": ([i * 10 + 0.05 * i for i in range(3)], dict(time=None)),
    "overlap": ([0, 9], dict(time=None)),
    "overlap_tolerance": ([0, 8.5], dict(time=None, tolerance=1.5)),
    "overlap_windows": ([0, 9, 15], dict(time=4 * MS, keep_partial=True)),
    "unsorted": ([20, 0, 10], dict(time=None)),
}


class TestRecords:
    """Members starting for each reason, moved by a fit or overlapped."""

    @pytest.mark.parametrize("name", sorted(SEAMS))
    def test_memory(self, name):
        """Patches in memory."""
        starts, kwargs = SEAMS[name]
        both(
            lambda dc: _plan(
                dc.spool([_at(dc, x) for x in starts]).chunk_plan(**kwargs)
            )
        )

    def test_descending(self):
        """A descending coordinate starts each member at its top."""

        def run(dc):
            patches = [_at(dc, x).flip("time") for x in (0, 10)]
            return _plan(dc.spool(patches).chunk_plan(time=None))

        both(run)

    def test_groups(self):
        """Groups of one kind plan as partitions, each with its size."""

        def run(dc):
            first = _at(dc, 0, 400)
            other = _at(dc, 0, 400).update_attrs(tag="other")
            size = dascore.get_quantity("1 kB")
            return _plan(dc.spool([first, other]).chunk_plan(time=size))

        both(run)

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(time=None),
            dict(time=None, conflict="drop"),
            dict(time=dascore.get_quantity("320 B"), conflict="drop"),
        ],
    )
    def test_kinds(self, kwargs):
        """
        Times as numbers and as instants plan apart and number on: the
        members' trims as each kind's values, the columns only a later kind
        carries after the id, sizes the first kind's.
        """

        def run(dc):
            # the numbers' kind drops a quality they differ in, which the
            # instants' carries; a size gives each kind its own length
            times = [np.arange(40.0), np.arange(40.0) + 40, np.arange(80) * MS + T0]
            patches = [
                dc.Patch(
                    data=np.ones((channels, len(x))),
                    coords={"distance": np.arange(channels), "time": x},
                    dims=("distance", "time"),
                ).update_attrs(quality=quality)
                for x, quality, channels in zip(
                    times, [1, 2, 3], [2, 2, 4], strict=True
                )
            ]
            return _plan(dc.spool(patches).chunk_plan(**kwargs))

        both(run)

    @pytest.mark.parametrize("dtype", ["float64", "int64"])
    def test_other_dimension(self, dtype):
        """Along a dimension but time, a missing time envelope stays a time."""

        def run(dc):
            patch = _at(dc, 0).rename_coords(time="x")
            x = np.arange(10, dtype=dtype)
            spool = dc.spool([patch.update_coords(x=x), patch.update_coords(x=x + 10)])
            return _plan(spool.chunk_plan(x=3))

        both(run)

    def test_labels(self):
        """A stretch with no grid keeps its labels."""

        def run(dc):
            coords = {"x": np.array([0.0, 0.5, 3.0])}
            patch = dc.Patch(data=np.ones(3), coords=coords, dims=("x",))
            return _plan(dc.spool([patch]).chunk_plan(x=None))

        both(run)

    @pytest.mark.parametrize("dtype", ["f4", "f8", "i8", "M8[ns]"])
    @pytest.mark.parametrize("order", ORDERS)
    def test_windows_of_labels(self, order, dtype):
        """Each window states the step its own labels show, in whatever
        order they lie: some are a step apart, and two patches hold some.
        """
        rng = np.random.default_rng(89)
        gaps = np.repeat(rng.integers(1, 4, 40), rng.integers(1, 12, 40))
        first, unit = (T0, MS) if dtype == "M8[ns]" else (0, 1)
        labels = (first + np.cumsum(gaps) * unit).astype(dtype)

        def run(dc):
            rows = [ORDERS[order](x) for x in (labels[:120], labels[110:])]
            patches = [
                dc.Patch(data=np.arange(len(x)), coords={"x": x}, dims=("x",))
                for x in rows
            ]
            plan = dc.spool(patches).chunk_plan(x=14 * unit, overlap=5 * unit)
            return plan.outputs[["x_min", "x_max", "x_step"]]

        steps = both(run).value["x_step"]
        assert 10 < steps.notna().sum() < len(steps)


class TestEdges:
    """Empty plans, plans over plans and fills, and refusals."""

    def test_empty(self):
        """A spool holding nothing plans nothing."""
        both(
            lambda dc: _plan(
                _spool(dc, "pair").select(time=(T0, T0)).chunk_plan(time=None)
            )
        )

    def test_chunk_of_chunk(self):
        """Re-chunking a chunk's dimension plans over its members."""
        both(
            lambda dc: _plan(
                _spool(dc, "epochs").chunk(time=2 * SEC).chunk_plan(time=SEC)
            )
        )

    @pytest.mark.parametrize("late", [13, 30])
    def test_fill(self, late):
        """A chunk of a fill plans the fill's sources, filling its gaps."""

        def run(dc):
            spool = dc.spool([_at(dc, 0), _at(dc, late)])
            return _plan(spool.fill_gaps(time=late * MS).chunk_plan(time=4 * MS))

        both(run)

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(time=[[0, 1]]),
            dict(time=1, on_incomplete="pad"),
            dict(time=1, fill_value=0),
            dict(time=None, max_shift=0.5),
            dict(time=None, keep_partial=True),
            dict(time=1, distance=1),
            dict(depth=None),
        ],
    )
    def test_refused(self, kwargs):
        """The plan refuses what chunk refuses."""
        both(lambda dc: _spool(dc, "pair").chunk_plan(**kwargs))

    @pytest.mark.parametrize("by", ["windows", "annotations"])
    def test_plan_of_a_cut(self, by):
        """A plan over a cut carries its stamps."""

        def run(dc):
            spool = _spool(dc, "epochs")
            start = spool[0].get_coord("time").min()
            ends = [[start + SEC, start + 3 * SEC], [start + 4 * SEC, start + 6 * SEC]]
            if by == "windows":
                cut = spool.cut(time=np.array(ends))
            else:
                frame = pd.DataFrame(ends, columns=["time_min", "time_max"])
                cut = spool.cut(dascore.AnnotationSet(frame, dims=("distance", "time")))
            return _plan(cut.chunk_plan(time=None, conflict="drop"))

        both(run)

    def test_public_columns(self):
        """The outputs hold dascore's public columns, none of its private."""
        plans = [_spool(dc, "epochs").chunk_plan(time=SEC) for dc in (dascore, dasrust)]
        theirs, ours = (list(x.outputs) for x in plans)
        assert [x for x in theirs if not x.startswith("_")] == ours
        assert {"_time_stretch", "_dtype"} <= set(theirs)
        theirs, ours = (set(x.members) for x in plans)
        assert theirs - ours == {"_held"} and ours <= theirs

    def test_snap_coords_warns(self):
        """snap_coords is ignored, with a warning."""
        both(
            lambda dc: _plan(
                _spool(dc, "epochs").chunk_plan(time=None, snap_coords=True)
            )
        )


class TestRefused:
    """Chunks refused in dascore's words."""

    def test_a_non_dimensional_coordinate(self):
        """A chunk along a coordinate no patch has as a dimension names it."""

        def chunked(dc):
            patch = dc.get_example_patch()
            lat = ("distance", np.linspace(10, 11, patch.shape[0]))
            return dc.spool([patch.update_coords(lat=lat)]).chunk(lat=1)

        assert both(chunked).error is not None

    def test_a_span_past_the_float(self):
        """A chunk over labels past a float64's span is too fine for them."""

        def chunked(dc):
            patch = dc.get_example_patch()
            spread = np.linspace(-1e308, 1e308, patch.shape[0])
            return dc.spool([patch.update_coords(distance=spread)]).chunk(distance=1.0)

        with pytest.raises(ValueError, match="Maximum allowed size exceeded"):
            chunked(dascore)
        with pytest.raises(dascore.exceptions.ParameterError, match="is finer than"):
            chunked(dasrust)
