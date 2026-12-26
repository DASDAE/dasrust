"""The fixes dascore dev took at 865d88cd that dasrust follows, each against
dascore: riders a window keeps whole, re-chunked riders
and labels beside runs, members with no step judged by their labels,
year and month durations against fixed units, and rows a drop leaves of
one kind. Then those the spool chains found after the move: re-plans
reading members' labels, identities only of values, coverage steps of
several kinds, and re-planned riders cut from their sources' range; and
the dascore bugs they met, fixed on the hooks branch.
"""

import dascore
import numpy as np
import pytest
from dascore.extensions import GapTolerance
from dascore.units import get_quantity

from boundary import both
from core.spool_cases import build_patch, spool_case


class TestPlans:
    """Plans dascore's dev now makes as dasrust made them."""

    def test_rider_of_a_replanned_dimension(self):
        """A rider of time, re-chunked along time after a concatenation,
        states the step its windows leave it (#1706, #1733).
        """

        def replanned(dc):
            concat = (
                dascore.core.coords.concat_coords if dc is dascore else dc.concat_coords
            )
            runs = [dc.get_coord(data=np.arange(4.0) + x) for x in (0, 10.5)]
            coords = {"time": concat(*runs), "label": ("time", np.arange(8.0) * 2)}
            patch = dc.Patch(data=np.arange(8.0), coords=coords, dims=("time",))
            chunked = dc.spool([patch]).concatenate(time=None)
            chunked = chunked.chunk(time=2, keep_partial=True)
            return chunked.get_contents(), list(chunked)

        both(replanned)

    def test_samples_of_labels_beside_runs(self):
        """A sample selection of a chunk's outputs, where time holds
        irregular labels beside a grid in runs (#1684), windows cut by the
        labels (#1688).
        """
        specs = spool_case(631)["patches"][:2]

        def selected(dc):
            spool = dc.spool([build_patch(dc, x) for x in specs])
            chunked = spool.chunk(time=get_quantity("2 ms"), keep_partial=True)
            out = chunked.select(time=(-2, None), samples=True)
            return out.get_contents(), list(out)

        both(selected)


def _stepless_durations(dc):
    """Durations no patch states a step of, selected along them."""
    times = [np.array([0, 1, 3, 4, 7]) * k for k in (1, 2)]
    patches = [
        dc.Patch(
            data=np.zeros((5, 2)),
            coords={"time": t * np.timedelta64(1, "s"), "distance": np.arange(2.0)},
            dims=("time", "distance"),
        )
        for t in times
    ]
    return dc.spool(patches).select(time=(np.timedelta64(0, "s"), None))


def _selected_text(dc):
    """A text coordinate selected and concatenated along."""
    patch = dc.Patch(
        data=np.arange(4.0), coords={"x": np.array(["a", "b", "c", "d"])}, dims=("x",)
    )
    return dc.spool([patch]).select(x=("b", "c")).concatenate(x=None)


class TestEmptiedByLabels:
    """A plan after a selection judges members with no step by their labels
    (#1688).
    """

    def test_stepless_durations(self):
        """No selected row states a step."""
        both(lambda dc: list(_stepless_durations(dc).chunk(distance=None)))

    def test_text_labels(self):
        """A selected coordinate holds text."""
        both(lambda dc: list(_selected_text(dc)))


class TestCalendarDurations:
    """Durations in years or months meet only each other (#1691)."""

    @pytest.mark.parametrize("unit", ["Y", "M"])
    def test_selected_by_fixed_durations(self, unit):
        """Selected by durations of a fixed unit, numpy's TypeError."""
        labels = np.arange(5).astype(f"m8[{unit}]")
        bound = np.timedelta64(400, "D").astype("m8[ns]")
        both(lambda dc: dc.get_coord(data=labels).select((bound, None)))


def _one_kind_left(dc):
    """Numbers along time, beside a patch holding time off its dimensions as
    an absolute time.
    """
    coords = {"distance": [0.0, 1.0], "time": np.arange(4.0)}
    timed = dc.Patch(data=np.zeros((2, 4)), coords=coords, dims=("distance", "time"))
    coords = {"distance": [5.0, 6.0], "time": ((), np.datetime64("2024-01-01"))}
    other = dc.Patch(data=np.zeros(2), coords=coords, dims=("distance",))
    return dc.spool([timed, other])


class TestOneKindLeft:
    """Rows a drop leaves of one kind plan and report as that kind (#1705)."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda s: list(s.chunk(time=None, on_missing_dim="drop")),
            lambda s: s.get_gaps("time", on_missing_dim="drop"),
            lambda s: s.get_coverage("time", on_missing_dim="drop"),
        ],
    )
    def test_chunk_and_reports(self, call):
        """The numbers left plan and report."""
        both(lambda dc: call(_one_kind_left(dc)))


class TestCounterpart:
    """Differences the P3 counterpart review found, each against dascore."""

    def test_float32_labels_in_feet(self):
        """Float32 labels with no step in feet, chunked in metres: chosen in
        their own units, so the conversion's rounding loses none.
        """

        def chunked(dc):
            patches = [
                dc.Patch(
                    data=np.zeros(5),
                    coords={"x": np.array(x, dtype=np.float32)},
                    dims=("x",),
                ).set_units(x=units)
                for x, units in (([0, 1, 3, 4, 7], "m"), ([30, 31, 33, 34, 37], "ft"))
            ]
            out = dc.spool(patches).chunk(x=2, keep_partial=True)
            return out.get_contents(), list(out)

        both(chunked)

    @pytest.mark.parametrize(
        ("labels", "bounds"),
        [
            (np.arange(5).astype("m8[M]"), (1, 3)),
            (np.arange("2000-02", "2000-07", dtype="M8[M]"), (1, 2)),
        ],
    )
    def test_calendar_relative_bounds(self, labels, bounds):
        """Relative bounds in months on labels in months (#1694)."""
        lo, hi = (np.timedelta64(x, "M") for x in bounds)
        both(lambda dc: dc.get_coord(data=labels).select((lo, hi), relative=True))

    @pytest.mark.parametrize("kind", ["datetime", "timedelta"])
    def test_infinite_number_on_times(self, kind):
        """An infinite number bounding a time selection is open (#1721)."""
        step = np.timedelta64(100, "ms")
        start = np.datetime64("1970-01-01") if kind == "datetime" else 0 * step
        time = start + np.arange(11) * step

        def selected(dc):
            patch = dc.Patch(data=np.zeros(11), coords={"time": time}, dims=("time",))
            out = dc.spool([patch]).select(time=(0.7, np.inf))
            return out.get_contents(), list(out), patch.select(time=(0.7, np.inf))

        both(selected)


def _stepless_files(dc, root, labels):
    """A directory of patches whose times state no step, indexed by dc; a
    fresh one each call.
    """
    path = root / f"{dc.__name__}{len(list(root.iterdir()))}"
    path.mkdir()
    start = np.datetime64("2024-01-02", "ns")
    for i, x in enumerate(labels):
        coords = {"time": start + np.asarray(x) * np.timedelta64(1, "ms")}
        coords["distance"] = np.arange(2.0)
        patch = dascore.Patch(
            data=np.zeros((len(x), 2)), coords=coords, dims=("time", "distance")
        )
        dascore.write(patch, path / f"p{i}.h5", "DASDAE")
    return dc.spool(path).update(progress=None)


class TestReplannedLabels:
    """A re-plan of a plan's own dimension reads the labels of members with
    no step through the outputs holding them (#1688).
    """

    def test_windows_holding_none_left_out(self):
        """In memory: the windows between labels are left out."""

        def planned(dc):
            x = np.array([0.0, 1.0, 7.0, 10.0])
            patch = dc.Patch(data=np.zeros(4), coords={"x": x}, dims=("x",))
            out = dc.spool([patch]).concatenate(x=None).chunk(x=2, keep_partial=True)
            return out.get_contents(), list(out)

        both(planned)

    def test_files_read_are_warned_of(self, tmp_path):
        """From files: the labels read, with the warning naming the files."""

        def planned(dc):
            spool = _stepless_files(dc, tmp_path, [[0, 1, 7, 10], [12, 13, 17]])
            out = spool.concatenate(time=None)
            out = out.chunk(time=np.timedelta64(2, "ms"), keep_partial=True)
            return out.get_contents(), list(out)

        both(planned)

    @pytest.mark.parametrize("first", ["windows", "concatenate"])
    def test_selected_outputs_are_warned_of(self, tmp_path, first):
        """Each selected coordinate of no step is read of every output, and the
        warning names them all with the files that hold them.
        """
        start, step = np.datetime64("2024-01-02", "ns"), np.timedelta64(1, "ms")
        for k in range(3):
            coords = {
                "distance": np.array([0.0, 1.0, 5.0]),
                "time": start + (4 * k + np.arange(4)) * step,
                "depth": ("distance", np.array([3.0, 4.0, 9.0])),
                "offset": ("time", np.array([0.0, 1.0, 1.5, 7.0]) + 10 * k),
            }
            data, dims = np.zeros((3, 4)), ("distance", "time")
            patch = dascore.Patch(data=data, coords=coords, dims=dims)
            patch.io.write(tmp_path / f"{k}.h5", "DASDAE")
        plans = {
            "windows": lambda spool: spool.chunk(time=6 * step),
            "concatenate": lambda spool: spool.concatenate(time=None),
        }

        def planned(dc):
            out = plans[first](dc.spool(tmp_path).update(progress=None))
            out = out.select(offset=(0.5, 11.2), depth=(3.5, 9.5))
            return len(out.get_coverage("time")), len(out.chunk(time=None))

        assert both(planned).warnings

    def test_member_a_selection_emptied(self, tmp_path):
        """A member a selection left between two labels is left out of a
        merge over the plan's members.
        """

        def planned(dc):
            spool = _stepless_files(dc, tmp_path, [[0, 1, 7, 10], [20, 21, 22, 23]])
            lo = np.datetime64("2024-01-02", "ns") + np.timedelta64(2, "ms")
            out = spool.chunk(time=None).select(time=(lo, lo + np.timedelta64(3, "ms")))
            out = out.chunk(time=None)
            return out.get_contents(), list(out)

        both(planned)


class TestReplannedLabelsOnce:
    """A collapse's member reads its labels from its own source, the one
    coordinate, in its own units.
    """

    def test_members_in_other_units(self):
        """Labels in centimetres beside metres, converted once."""

        def planned(dc):
            patches = [
                dc.Patch(
                    data=np.zeros(4),
                    coords={"distance": np.array(x)},
                    dims=("distance",),
                ).set_units(distance=u)
                for x, u in (([-5.0, -4, -2, -1], "m"), ([0.0, 100, 300, 400], "cm"))
            ]
            out = dc.spool(patches).concatenate(distance=None)
            out = out.chunk(distance=2, keep_partial=True)
            return out.get_contents(), list(out), len(out.select(distance=(1, 4)))

        both(planned)

    def test_riders_in_units_that_do_not_join(self):
        """A rider the output could not join is not read."""

        def planned(dc):
            patches = []
            for x, units in (([0.0, 1, 3, 4], "m"), ([5.0, 6, 8, 9], "s")):
                coords = {"x": np.array(x), "label": ("x", np.arange(4.0))}
                patch = dc.Patch(data=np.zeros(4), coords=coords, dims=("x",))
                patches.append(patch.set_units(label=units))
            out = dc.spool(patches).concatenate(x=None).chunk(x=2, keep_partial=True)
            return out.get_contents(), list(out)

        both(planned)


def _riding(dc, units=("m", "s"), histories=((), ())) -> list:
    """Patches with no step on x, overlapping, each with a rider in units;
    by default ones the other's do not convert to.
    """
    patches = []
    labels = ([0.0, 1, 3, 4], [4.0, 5, 7, 8])
    for x, u, history in zip(labels, units, histories, strict=True):
        coords = {"x": np.array(x), "label": ("x", np.arange(4.0))}
        patch = dc.Patch(data=np.zeros(4), coords=coords, dims=("x",))
        patches.append(patch.set_units(label=u).update_attrs(history=list(history)))
    return patches


class TestReplannedOutputsRecovered:
    """A re-chunk reads an output's coordinates from its members' alone,
    never assembling it: the plan's dimension alone where no selection names
    another coordinate, so riders its members cannot join raise only where
    the output loads.
    """

    STEPS = (
        lambda s: s.chunk(x=None).chunk(x=2, keep_partial=True),
        lambda s: s.chunk(x=None).select(x=(1.5, 6.5)).chunk(x=None),
        lambda s: s.concatenate(x=None).select(x=(1.5, 6.5)).chunk(x=None),
        lambda s: (
            s.chunk(x=None)
            .select(x=(0, 6), samples=True)
            .chunk(x=None)
            .chunk(x=2, keep_partial=True)
        ),
    )

    @pytest.mark.parametrize("steps", STEPS)
    def test_planned(self, steps):
        """Labels read for windows, and for members a selection may empty,
        of a chunk, a concatenation and a chunk of a chunk.
        """
        both(lambda dc: steps(dc.spool(_riding(dc))).get_contents())

    @pytest.mark.parametrize("steps", (lambda s: s.chunk(x=None), *STEPS))
    def test_loaded(self, steps):
        """Outputs load, or refuse to, as dascore's do."""
        both(lambda dc: list(steps(dc.spool(_riding(dc)))))

    def test_whole_without_warning(self):
        """Under a selection of a rider, an output's coordinates recovered
        whole, merged without the warnings its load gives.
        """

        def planned(dc):
            patches = _riding(dc, units=("m", "m"), histories=(["a"], ["b"]))
            spool = dc.spool(patches).chunk(x=None).select(label=(0, 2))
            return spool.chunk(x=2, keep_partial=True).get_contents()

        both(planned)


class TestRiderIdentity:
    """A coordinate's identity is a value identity or none (the frame's
    `_{name}_def_key`).
    """

    def test_merged_along_another_dimension(self):
        """A window's rider states no identity, so a merge along another
        dimension states no step for it.
        """

        def planned(dc):
            t = np.arange(7.0)
            coords = {"distance": np.arange(4.0), "time": t, "label": ("time", 2 * t)}
            data = np.zeros((4, 7))
            patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
            out = dc.spool([patch]).chunk(time=3).chunk(distance=None)
            return out.get_contents(), list(out)

        both(planned)


def _coverage_of(*kinds):
    """The time coverage of patches holding time of these kinds."""
    ms = np.timedelta64(1, "ms")
    labels = {
        "durations": np.array([0, 1, 3, 4]) * ms + np.timedelta64(1, "s"),
        "dates": np.datetime64("2024-01-02", "ns") + np.array([0, 1, 3, 4]) * ms,
        "numbers": np.array([0.1, 0.5, 1.5]),
        "number grid": np.arange(3) * 0.1,
        "date grid": np.datetime64("2024-01-02", "ns") + np.arange(4) * ms,
    }

    def coverage(dc):
        held = dict(labels)
        held["duration runs"] = _in_runs(
            dc, np.arange(4) * ms + held["durations"][0], 8 * ms
        )
        patches = [
            dc.Patch(
                data=np.zeros(len(held[k])),
                coords={"time": held[k]},
                dims=("time",),
                attrs={"tag": str(n)},
            )
            for n, k in enumerate(kinds)
        ]
        return dc.spool(patches).get_coverage("time")

    return coverage


class TestCoverageSteps:
    """Coverage of rows of several kinds states each missing step as its
    kind's array holds it.
    """

    @pytest.mark.parametrize(
        "kinds",
        [
            ("durations", "numbers"),
            ("durations", "number grid"),
            ("dates", "durations"),
            ("durations", "numbers", "number grid"),
            ("numbers", "number grid"),
            ("durations", "duration runs", "number grid", "date grid"),
        ],
    )
    def test_missing_steps(self, kinds):
        """Times with no step beside other kinds."""
        both(_coverage_of(*kinds))


def _ridden(dc, *starts):
    """Patches of 8 integer times, each with a coordinate riding time."""
    patches = []
    for start in starts:
        t = np.arange(8) + start
        coords = {"time": t, "label": ("time", t * 2.0)}
        patches.append(dc.Patch(data=np.zeros(8), coords=coords, dims=("time",)))
    return dc.spool(patches)


class TestReplannedRiders:
    """A re-plan cuts the riders of members an earlier plan cut from their
    sources, counting from the sources' range (#1733).
    """

    @pytest.mark.parametrize(("first", "second"), [(3, 5), (5, 3), (3, 3)])
    def test_rechunked(self, first, second):
        """Re-chunked along time, two patches."""

        def planned(dc):
            out = _ridden(dc, 0, 20).chunk(time=first, keep_partial=True)
            out = out.chunk(time=second, keep_partial=True)
            return out.get_contents(), list(out)

        both(planned)

    @pytest.mark.parametrize("count", [None, 2])
    def test_concatenated(self, count):
        """Chunked, then concatenated along time."""

        def planned(dc):
            out = _ridden(dc, 0, 8).chunk(time=3, keep_partial=True)
            out = out.concatenate(time=count)
            return out.get_contents(), list(out)

        both(planned)


def _in_runs(dc, values, hole):
    """Values as two runs, the second moved on by `hole`."""
    concat = dascore.core.coords.concat_coords if dc is dascore else dc.concat_coords
    half = len(values) // 2
    return concat(
        dc.get_coord(data=values[:half]), dc.get_coord(data=values[half:] + hole)
    )


class TestHookFixes:
    """The dascore bugs the chains met, fixed on the hooks branch, to go
    upstream.
    """

    @pytest.mark.parametrize("call", ["contents", "chunk", "get_coverage"])
    def test_value_range_beside_runs(self, call):
        """A value range on times in runs beside numbers (#1738)."""
        second = np.timedelta64(1, "s")
        times = np.datetime64("2024-01-02", "ns") + np.arange(6) * second

        def selected(dc):
            timed = dc.Patch(
                data=np.zeros(6),
                coords={"time": _in_runs(dc, times, 5 * second)},
                dims=("time",),
            )
            numbers = dc.Patch(
                data=np.zeros(6), coords={"time": np.arange(50.0, 56.0)}, dims=("time",)
            )
            out = dc.spool([timed, numbers]).select(time=(50, None))
            if call == "contents":
                return out.get_contents()
            return list(out.chunk(time=None)) if call == "chunk" else out.get_coverage()

        both(selected)

    def test_rechunks_beside_runs(self):
        """Re-chunks after a selection, another patch's distance in runs (#1739)."""

        def joined(dc):
            def patch(distance, time):
                coords = {"distance": distance, "time": time}
                data = np.arange(len(distance) * 3.0).reshape(-1, 3)
                return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

            runs = _in_runs(dc, np.arange(4.0) * 0.5, 1.0)
            spool = dc.spool(
                [
                    patch(np.arange(3.0), np.arange(3.0)),
                    patch(runs, np.arange(3.0) + 100),
                ]
            )
            spool = spool.chunk(distance=1.5, keep_partial=True).select(time=(None, 50))
            for length in (2.0, 1.0, None):
                spool = spool.chunk(distance=length, keep_partial=length is not None)
            return spool.get_contents(), list(spool)

        both(joined)

    @pytest.mark.parametrize("call", ["chunk", "get_gaps", "get_coverage"])
    def test_stepless_numbers_beside_runs(self, call):
        """Numbers with no step beside times in runs and on a grid (#1740)."""
        times = np.datetime64("2020-01-01", "ns") + np.arange(4) * np.timedelta64(
            1, "s"
        )

        def planned(dc):
            coords = [
                _in_runs(dc, times, np.timedelta64(5, "s")),
                times + np.timedelta64(60, "s"),
            ]
            coords.append(np.array([0.0, 1.0, 3.0, 4.5]))
            spool = dc.spool(
                [
                    dc.Patch(data=np.zeros(4), coords={"time": x}, dims=("time",))
                    for x in coords
                ]
            )
            return (
                list(spool.chunk(time=None))
                if call == "chunk"
                else getattr(spool, call)("time")
            )

        both(planned)

    @pytest.mark.parametrize("length", [5, None])
    def test_rechunk_after_rider_selection(self, length):
        """A re-chunk after a selection on a riding coordinate (#1741)."""

        def planned(dc):
            out = _ridden(dc, 0, 20).chunk(time=3, keep_partial=True)
            out = out.select(label=(2.0, 30.0))
            out = out.chunk(time=length, keep_partial=length is not None)
            return out.get_contents(), list(out)

        both(planned)

    def test_cells_in_order_beside_runs(self):
        """Patches cut into their runs keep their cells' places, the order
        of first appearance, in a report's group ids.
        """
        specs = spool_case(587)["patches"]
        tolerance = GapTolerance.samples(2)

        def gaps(dc):
            spool = dc.spool([build_patch(dc, x) for x in specs])
            spool = spool.select(time=(np.timedelta64(4, "ms"), None))
            return spool.get_gaps("time", tolerance=tolerance, group="tag")

        both(gaps)
