"""The fixes dascore dev took at 473df2f7 that dasrust follows, each against
dascore: coordinate edge cases and decimation factors, the spool verbs'
refusals, selection bounds stated on the samples kept, mixed kinds of
time planned and presented kind by kind, members a selection emptied
left out, re-chunks counting members from their restated origins and
segments, units columns of objects, equality by what spools load, and
chunk and merge ids by what was done.
"""

import itertools
from decimal import Decimal
from fractions import Fraction

import dascore
import numpy as np
import pytest

from boundary import both
from core.spool_cases import build_patch, spool_case

SECOND = np.timedelta64(1, "s")


def _along_time(dc, time, rows=1):
    """A patch of `rows` channels along these times."""
    data = np.zeros((rows, len(time))) if rows > 1 else np.zeros(len(time))
    dims = ("distance", "time") if rows > 1 else ("time",)
    coords = {"time": time} | ({"distance": np.arange(rows * 1.0)} if rows > 1 else {})
    return dc.Patch(data=data, coords=coords, dims=dims)


class TestCoordinates:
    """Blank ends, float discontinuities, empty axes, snaps and scalars."""

    def test_blank_slices_keep_their_ends(self):
        """A slice of unknown labels keeps the label of each end it keeps."""

        def sliced(dc):
            coord = dc.get_coord(shape=(5,), start=1.0, stop=9.0)
            items = [
                slice(1, None),
                slice(None, 1),
                slice(-1, None),
                slice(None, None, -1),
            ]
            return [(x.min(), x.max(), x.shape) for x in (coord[i] for i in items)]

        both(sliced)

    def test_blank_own_length(self):
        """A blank changed to its own length, or a one-sample blank reversed,
        is itself.
        """
        both(lambda dc: dc.get_coord(shape=(5,), start=1.0).change_length(5).shape)
        both(lambda dc: dc.get_coord(shape=(1,), start=1.0)[::-1].min())

    def test_float_spacings_within_rounding(self):
        """Float spacings off the median only by rounding are no seams."""
        both(
            lambda dc: dc.get_coord(
                data=np.cumsum(np.full(20, 0.1))
            ).get_discontinuities()
        )
        labels = np.array([0.0, 0.1, 0.2, 0.5, 0.6])
        both(lambda dc: dc.get_coord(data=labels).get_discontinuities())

    @pytest.mark.parametrize("axes", [1, -1, [-2], [0, 3]])
    def test_empty_axes(self, axes):
        """An axis the coordinate lacks is refused; a negative one counts back."""
        both(lambda dc: dc.get_coord(data=np.arange(4.0)).empty(axes=axes).shape)
        both(lambda dc: dc.get_coord(data=np.array(["a", "b"])).empty(axes=axes).shape)

    @pytest.mark.parametrize(
        "labels",
        [
            np.array([1.0, 1.0, 1.0]),
            np.datetime64("2020-01-01") + np.array([0, 0, 1, 1], dtype="m8[ns]"),
        ],
    )
    def test_snap_too_little_span(self, labels):
        """Labels spanning too little to spread their samples over are refused."""
        both(lambda dc: dc.get_coord(data=labels).snap())

    @pytest.mark.parametrize(
        "value", [((), 5.0), (None, 5.0), ((), "a"), ((), np.int64(5)), ("time", 5.0)]
    )
    def test_scalar_coordinates(self, value):
        """A non-integer scalar on no dimension is one label; on a dimension,
        or as a numpy integer naming a length of another shape, it is refused.
        """
        both(lambda dc: dc.get_example_patch().update_coords(x=value).coords.dim_map)


class TestDecimate:
    """A decimation factor must be a whole number."""

    @pytest.mark.parametrize(
        "factor", [2.5, "2.5", "3", Fraction(5, 2), Fraction(4, 2), Decimal("2"), 2.0]
    )
    def test_manager(self, factor):
        """The manager slices by the integer, refusing anything else."""
        both(lambda dc: dc.get_example_patch().coords.decimate(time=factor)[1])

    def test_patch(self):
        """The patch hands its factor on uncast."""
        both(lambda dc: dc.get_example_patch().decimate(time=2.5, filter_type=None))
        both(lambda dc: dc.get_example_patch().decimate(time=2.0, filter_type=None))


def _four(dc):
    """Four patches end to end along x."""
    patches = [
        dc.Patch(data=np.zeros(3), coords={"x": np.arange(3.0) + 3 * k}, dims=("x",))
        for k in range(4)
    ]
    return dc.spool(patches)


class TestVerbs:
    """Sort and split refusals, and names holding a range suffix."""

    def test_sort_refusal(self):
        """A name the spool lacks names what it holds."""
        both(lambda dc: _four(dc).sort("depth"))

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"size": 1, "count": 1}, {"size": 1.5}, {"count": np.inf}, {"size": 3.0}],
    )
    def test_split(self, kwargs):
        """Exactly one whole size or count."""
        both(
            lambda dc: [len(x) for x in itertools.islice(_four(dc).split(**kwargs), 3)]
        )

    def test_suffixed_names(self):
        """Coordinates named like a range's columns are dimensions."""

        def run(dc):
            coords = {"travel_step": np.arange(3.0), "lag_max": np.arange(4.0)}
            patch = dc.Patch(data=np.zeros((3, 4)), coords=coords, dims=tuple(coords))
            spool = dc.spool([patch])
            return spool.get_contents(), list(spool.chunk(lag_max=None))

        both(run)


class TestSelectionBounds:
    """A range selection states the samples each row keeps."""

    def test_bounds_between_samples(self):
        """Envelopes, and windows counted from them, sit on samples."""

        def run(dc):
            patch = dc.Patch(
                data=np.arange(24.0).reshape(2, 12),
                coords={"distance": np.arange(2.0), "time": np.arange(12.0)},
                dims=("distance", "time"),
            )
            selected = dc.spool([patch]).select(time=(2.5, 10.5))
            planned = selected.chunk(distance=None)
            out = [s.get_contents() for s in (selected, planned)]
            return out, [
                list(s.chunk(time=3, keep_partial=True)) for s in (selected, planned)
            ]

        both(run)

    def test_relative_bounds(self):
        """A relative window states its first and last samples."""

        def run(dc):
            patch = _along_time(dc, np.arange(5) * 2.0)
            selected = dc.spool([patch]).select(time=(1, 5), relative=True)
            return selected.get_contents(), list(selected.chunk(time=2))

        both(run)

    def test_integer_rider_beside_floats(self):
        """An integer rider's ends are its labels beside a float rider."""

        def ends(dc):
            riders = [np.arange(5) * 10, np.arange(5) * 0.25 + 1.0]
            coords = [{"x": np.arange(5), "y": ("x", y)} for y in riders]
            patches = [
                dc.Patch(data=np.zeros(5), coords=c, dims=("x",)) for c in coords
            ]
            return dc.spool(patches).select(x=(1, 2)).get_contents()

        both(ends)

    @pytest.mark.parametrize(
        "kwargs",
        [{"time": (1, None), "samples": True}, {"time": (1, None), "relative": True}],
    )
    def test_stepless_numbers_beside_durations(self, kwargs):
        """A stepless row keeps the null step it had before selecting."""

        def selected(dc):
            times = [np.arange(5) * SECOND, np.array([0.0, 1, 3, 4, 7])]
            spool = dc.spool([_along_time(dc, t) for t in times]).select(**kwargs)
            return spool.get_contents(), list(spool)

        both(selected)


def _mixed(dc, durations=False):
    """Two float-time patches a gap apart, beside absolute times or durations."""
    other = np.arange(5) * SECOND
    if not durations:
        other = np.datetime64("2024-01-01") + other
    floats = [_along_time(dc, np.arange(5.0) + start) for start in (0.0, 10.0)]
    return dc.spool([_along_time(dc, other), *floats])


class TestKinds:
    """Time held in several kinds plans and presents each kind on its own."""

    @pytest.mark.parametrize("durations", [False, True])
    def test_contents(self, durations):
        """Each row's envelope in its own kind."""
        both(lambda dc: _mixed(dc, durations).get_contents())

    @pytest.mark.parametrize("durations", [False, True])
    def test_chunk(self, durations):
        """Each kind's rows chunk as a spool of them alone would."""
        both(lambda dc: list(_mixed(dc, durations).chunk(time=None)))

    @pytest.mark.parametrize("durations", [False, True])
    def test_reports(self, durations):
        """Gaps and coverage of each kind, in order of the kinds' first rows."""
        both(
            lambda dc: (
                _mixed(dc, durations).get_gaps(),
                _mixed(dc, durations).get_coverage(),
            )
        )

    def test_concatenation_of_kinds_in_runs(self):
        """Absolute times beside durations, some in runs, concatenate apart."""
        specs = spool_case(442)["patches"]
        both(
            lambda dc: list(
                dc.spool([build_patch(dc, x) for x in specs]).concatenate(time=None)
            )
        )


def _two_channels(dc, step=2.0):
    """A patch of two channels along float time."""
    return dc.Patch(
        data=np.ones((2, 6)),
        coords={"distance": [0.0, 1.0], "time": np.arange(6) * step},
        dims=("distance", "time"),
    )


class TestEmptiedMembers:
    """A member a selection left without samples is left out of plans."""

    @pytest.mark.parametrize("verb", ["chunk", "concatenate"])
    def test_relative_selection_between_samples(self, verb):
        """A window between two samples plans to nothing."""

        def run(dc):
            spool = dc.spool([_two_channels(dc)]).select(time=(1, 1), relative=True)
            plan = (
                getattr(spool, verb)(time=None)
                if verb == "chunk"
                else spool.concatenate(rank=None)
            )
            return len(plan), list(plan)

        both(run)

    def test_value_selection_between_samples(self):
        """A value window between two samples of one member, beside another."""

        def run(dc):
            patches = [
                _two_channels(dc),
                _two_channels(dc).update_coords(time_min=20.0),
            ]
            return list(dc.spool(patches).select(time=(0.5, 1.5)).chunk(time=None))

        both(run)

    def test_members_cut_on_the_plan_dimension(self):
        """Under a sample selection a member is cut on the plan's dimension
        only, so channels the selection keeps stay.
        """

        def run(dc):
            spool = dc.spool([_two_channels(dc)]).select(time=(1, None), samples=True)
            return list(spool.chunk(distance=1))

        both(run)


def _metres_beside_feet(dc, runs=False):
    """Six channels in metres, then six a step on in feet, those in two
    runs a hole apart where `runs`.
    """
    coords = {"distance": np.arange(6.0), "time": np.arange(2.0)}
    metres = dc.Patch(
        data=np.arange(12.0).reshape(6, 2), coords=coords, dims=("distance", "time")
    )
    metres = metres.set_units(distance="m")
    later = metres.update_coords(distance_min=6.0)
    if runs:
        parts = [dc.get_coord(start=x, step=1.0, shape=(3,)) for x in (6.0, 10.3)]
        later = later.update_coords(distance=dc.core.concat_coords(*parts))
    return dc.spool([metres, later.convert_units(distance="ft")])


def _in_runs(dc):
    """One patch whose time holds two runs, the second half a step off."""
    runs = [dc.get_coord(start=x, step=1.0, shape=(6,)) for x in (0.0, 10.5)]
    coords = {"distance": [0.0], "time": dc.core.concat_coords(*runs)}
    return dc.spool(
        [dc.Patch(data=np.arange(12.0)[None], coords=coords, dims=("distance", "time"))]
    )


class TestRechunkOrigins:
    """A re-chunk counts a member's samples from its source's first label in
    the units the plan restated it in, or from its segment's first label.
    """

    @pytest.mark.parametrize("select", [{}, {"time": (1.0, 1.0)}])
    def test_metres_beside_feet(self, select):
        """A third chunk of metres beside feet keeps every sample."""

        def chunked(dc):
            spool = _metres_beside_feet(dc).select(**select)
            spool = spool.chunk(distance=3, keep_partial=True)
            return list(spool.chunk(distance=4, keep_partial=True).chunk(distance=None))

        both(chunked)

    def test_later_segment(self):
        """A third chunk keeps a later segment's labels and samples."""

        def chunked(dc):
            spool = _in_runs(dc).chunk(time=4, keep_partial=True)
            twice = spool.chunk(time=2.5, keep_partial=True)
            return [list(x) for x in (spool, twice, twice.chunk(time=None))]

        both(chunked)

    def test_later_segment_in_feet(self):
        """A segment restated in metres counts from its own first label."""

        def chunked(dc):
            spool = _metres_beside_feet(dc, runs=True).chunk(
                distance=3, keep_partial=True
            )
            return list(spool.chunk(distance=4, keep_partial=True).chunk(distance=None))

        both(chunked)


def _rounded_runs(dc):
    """Two channels along two runs of time a step of 2.5 ns rounds."""
    start = np.datetime64("2024-01-01", "ns")
    step = Fraction(1, 400_000_000)
    runs = [
        dc.get_coord(start=start + np.timedelta64(x, "ns"), step=step, shape=(8,))
        for x in (0, 40)
    ]
    coords = {"distance": [0.0, 1.0], "time": dc.core.concat_coords(*runs)}
    data = np.arange(32.0).reshape(2, 16)
    return dc.spool([dc.Patch(data=data, coords=coords, dims=("distance", "time"))])


class TestRechunkRoundedSegments:
    """A member cut from a segment whose step is rounded off its spacing
    counts its samples from nowhere, even where a selection on another
    dimension withholds every row's range.
    """

    def test_under_a_selection_on_distance(self):
        """A third chunk keeps every sample the selection keeps."""

        def chunked(dc):
            spool = _rounded_runs(dc).chunk(
                time=np.timedelta64(10, "ns"), keep_partial=True
            )
            spool = spool.select(distance=(1.0, 1.0))
            spool = spool.chunk(time=np.timedelta64(7, "ns"), keep_partial=True)
            return list(spool.chunk(time=None))

        both(chunked)


class TestUnitsColumns:
    """A units column holds objects, None where no unit is stated."""

    @pytest.mark.parametrize("count", [1, 3, 12])
    def test_by_selection_size(self, count):
        """Whatever share of the rows is selected."""

        def units(dc):
            patches = [
                dc.Patch(data=np.zeros(3), coords={"x": np.arange(3)}, dims=("x",))
                for _ in range(12)
            ]
            patches[-1] = patches[-1].set_units(x="m")
            return dc.spool(patches)[:count].get_contents()["x_units"]

        both(units)


def _station(dc, scale=1.0):
    """Two patches along float time, their data scaled."""
    patches = [
        dc.Patch(
            data=(np.arange(6.0) + 1) * scale,
            coords={"time": np.arange(6) * 0.1 + start},
            dims=("time",),
        )
        for start in (0.0, 1.0)
    ]
    return dc.spool(patches)


class TestEquality:
    """`==` compares what spools would load, reading no file."""

    @pytest.mark.parametrize(
        ("pair", "equal"),
        [
            (lambda dc: (_station(dc), _station(dc, 2.0)), False),
            (lambda dc: (_station(dc), _station(dc)), True),
            (
                lambda dc: (
                    _station(dc).select(time=(0.2, 1.3)),
                    _station(dc, 2.0).select(time=(0.2, 1.3)),
                ),
                False,
            ),
            (
                lambda dc: (
                    _station(dc).select(time=(0.2, 1.3)),
                    _station(dc).select(time=(0.2, 1.3)).chunk(time=None),
                ),
                True,
            ),
            (
                lambda dc: (
                    _station(dc).chunk(time=0.5),
                    _station(dc, 2.0).chunk(time=0.5),
                ),
                False,
            ),
        ],
    )
    def test_memory(self, pair, equal):
        """Patches in memory compare as patches."""
        assert both(lambda dc: pair(dc)[0] == pair(dc)[1]).value is equal

    def test_files(self, tmp_path):
        """Rows of files compare by their ids, a trimmed one by the window it
        keeps of its file.
        """

        def run(dc):
            root = tmp_path / dc.__name__
            root.mkdir()
            for k, patch in enumerate(_station(dc)):
                patch.io.write(root / f"p{k}.h5", "DASDAE")
            files = dc.spool(root).update()
            view = files.select(time=(0.2, 1.3))
            return [
                files == dc.spool(list(files)),
                view == dc.spool(list(view)),
                view == dc.spool([x * 2 for x in view]),
                view == view.chunk(time=None),
            ]

        both(run)


def _files(dc, root):
    """Three patches written with stated ids, the last a third of a step off
    the grid the first two share, each library's copy indexed.
    """
    folder = root / dc.__name__
    folder.mkdir(exist_ok=True)
    for k, start in enumerate((0.0, 0.6, 1.23)):
        coords = {"time": np.arange(6) * 0.1 + start}
        patch = dascore.Patch(
            data=np.arange(6.0) + 10 * k, coords=coords, dims=("time",)
        )
        patch = patch.update_attrs(data_id=f"{k + 1:032x}")
        dascore.write(patch, folder / f"p{k}.h5", "DASDAE")
    return dc.spool(folder).update(progress=None)


class TestOutputIds:
    """Chunk and merge outputs are named by what was done."""

    @pytest.mark.parametrize("max_shift", [None, 0.4])
    def test_plans_of_files_compare_by_them(self, tmp_path, max_shift):
        """A chunk or merge of files equals its loaded patches and differs
        from other data, by the id its rows say it loads with.
        """

        def run(dc):
            files = _files(dc, tmp_path)
            kwargs = {} if max_shift is None else {"max_shift": max_shift}
            out = []
            for plan in (
                files.chunk(time=None, **kwargs),
                files.chunk(time=0.25, **kwargs),
            ):
                out += [
                    plan == dc.spool(list(plan)),
                    plan == dc.spool([x * 2 for x in plan]),
                ]
            return out

        assert both(run).value == [True, False, True, False]

    @pytest.mark.parametrize("where", ["directory", "union"])
    @pytest.mark.parametrize(
        "plan",
        [
            lambda s: s.chunk(time=0.25),
            lambda s: s.chunk(time=None),
            lambda s: s.cut(time=np.array([[0.1, 0.5], [0.4, 1.0]])),
        ],
    )
    def test_views_of_a_plan_compare_by_its_outputs(self, tmp_path, plan, where):
        """A plan of files equals itself after a selection of all it holds, a
        snap that moves nothing and a union, but no part of itself.
        """

        def run(dc):
            files = _files(dc, tmp_path)
            if where == "union":
                files = files[:1] + files[1:]
            made = plan(files)
            return [
                made.select(time=(-1.0, 9.0)) == made,
                made.snap_coords("time") == made.snap_coords("time"),
                (made + made)[: len(made)] == made,
                made.select(time=(0.2, 0.9)) == made,
            ]

        both(run)

    def test_emptied_spools_of_text(self):
        """Two spools a selection between samples left empty are equal, where
        their patches held text too.
        """

        def run(dc):
            coords = {"x": np.arange(3.0), "code": ("x", ["a", "b", "c"])}
            spool = dc.spool(dc.Patch(data=np.zeros(3), coords=coords, dims=("x",)))
            return spool.select(x=(1.2, 1.8)) == spool.select(x=(1.2, 1.8))

        assert both(run).value is True

    @pytest.mark.parametrize(("max_shift", "merged"), [(None, 2), (0.4, 1)])
    def test_files(self, tmp_path, max_shift, merged):
        """A chunk's windows of files, a merge's layout of them and, where
        a member is shifted onto the merge's grid, the labels it moved.
        """

        def run(dc):
            files = _files(dc, tmp_path)
            kwargs = {} if max_shift is None else {"max_shift": max_shift}
            chunked = list(files.chunk(time=0.25, **kwargs))
            joined = list(files.chunk(time=None, **kwargs))
            assert len(joined) == merged
            return [p.attrs.data_id for p in [*chunked, *joined]]

        both(run)


def _timed_kinds(dc, units=("m", "m", "m")):
    """Patches along distance, timed in absolute times, numbers, then
    absolute times again, their distance in `units`.
    """
    second = np.timedelta64(1, "s")
    dates = np.datetime64("2024-01-01") + np.arange(5) * second
    times = [dates, np.arange(5.0), dates + 10 * second]
    patches = [
        dc.Patch(
            data=np.zeros((2, 5)),
            coords={"time": t, "distance": np.arange(2.0) + 2 * k},
            dims=("distance", "time"),
        ).set_units(distance=u)
        for k, (t, u) in enumerate(zip(times, units, strict=True))
    ]
    return dc.spool(patches)


class TestKindParts:
    """A plan or report along one dimension parts its rows by the kinds of
    every coordinate they hold in several, each part as a spool of it alone.
    """

    @pytest.mark.parametrize("length", [None, 2.0])
    def test_chunk_along_another_dimension(self, length):
        """Rows timed in absolute times beside numbers chunk along distance
        kind by kind.
        """

        def chunked(dc):
            spool = _timed_kinds(dc).chunk(distance=length)
            return spool.get_contents(), list(spool)

        both(chunked)

    def test_units_respelled_before_parting(self):
        """Metres and feet respell to one unit over every row before the
        rows part by the kind of their time.
        """

        def chunked(dc):
            spool = _timed_kinds(dc, ("m", "ft", "m")).chunk(distance=None)
            return spool.get_contents(), list(spool)

        both(chunked)

    @pytest.mark.parametrize("report", ["get_gaps", "get_coverage"])
    def test_reports_along_another_dimension(self, report):
        """Gaps and coverage along distance, kind by kind."""
        both(lambda dc: getattr(_timed_kinds(dc), report)("distance"))

    def test_concatenate_along_another_dimension(self):
        """A concatenation along distance over rows of two kinds of time."""
        both(lambda dc: list(_timed_kinds(dc).concatenate(distance=None)))
