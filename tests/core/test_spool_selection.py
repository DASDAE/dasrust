"""Selections replayed onto a spool's rows, against dascore."""

import datetime
import re

import numpy as np
import pandas as pd
import pytest
from dascore.exceptions import CoordError, InvalidSpoolQueryError, ParameterError
from dascore.units import get_quantity, get_unit

import dasrust
from boundary import both
from core.rider_cases import (
    materialize,
    range_chain,
    rider_chain,
    run_rider_chain,
    seen,
)

S = get_quantity("s")


def _spool(dc, coords, dims=("x",), **attrs):
    """A spool of one patch of zeros on these coordinates."""
    shape = tuple(len(coords[d]) for d in dims)
    patch = dc.Patch(data=np.zeros(shape), coords=coords, dims=dims)
    return dc.spool([patch.update_attrs(**attrs) if attrs else patch])


# What reads the rows of a spool that a selection was made of.
FOLLOWS = {
    "len": len,
    "contents": lambda s: s.get_contents(),
    "load_coords": lambda s: s.load_coords(),
    "a rider's range": lambda s: s.select(y=(0, 8)),
    "snap_coords": lambda s: s.snap_coords(),
    "chunk": lambda s: s.chunk(x=2),
    "cut": lambda s: s.cut(x=[[1, 2]]),
    "union": lambda s: s + s,
    "gaps": lambda s: s.get_gaps("x"),
}


class TestReview:
    """The selection findings the D3a review left open, each against dascore."""

    @pytest.mark.parametrize("bounds", [(4, 6), (1, 6), (2, 10)])
    def test_ranges_clip_at_runs(self, bounds):
        """A range ending in a hole between runs ends at the runs it reaches."""

        def run(dc):
            parts = [dc.get_coord(data=np.array(x)) for x in ([0, 1, 2], [10, 11, 12])]
            spool = _spool(dc, {"x": dc.core.concat_coords(*parts)})
            return seen(spool.select(x=bounds))

        both(run)

    def test_riders_take_the_samples_kept(self):
        """A coordinate riding a selected dimension ends on the samples kept."""
        coords = {"x": np.arange(5), "y": ("x", np.arange(5) * 10)}
        both(lambda dc: seen(_spool(dc, coords).select(x=(1, 2))))

    @pytest.mark.parametrize("bounds", [(10, 20), (1, 2), (None, -1)])
    def test_relative_after_a_selection(self, bounds):
        """A relative range counts from the ends an earlier selection left."""
        coords = {"x": np.arange(5)}
        both(
            lambda dc: seen(
                _spool(dc, coords).select(x=(1, 4)).select(x=bounds, relative=True)
            )
        )

    @pytest.mark.parametrize("units", ["m", "ft", None])
    @pytest.mark.parametrize("bounds", [(1, 2), (10, 20), (None, -1)])
    def test_relative_quantities(self, units, bounds):
        """Relative bounds of metres resolve in each row's own units."""
        m = get_quantity("m")
        quantities = tuple(None if b is None else b * m for b in bounds)

        def run(dc):
            spool = _spool(dc, {"x": np.arange(5.0)})
            if units:
                spool = dc.spool([p.set_units(x=units) for p in spool])
            return seen(spool.select(x=quantities, relative=True))

        both(run)

    def test_patterns_select_after_the_frame(self):
        """A pattern keeps its matches from a frame of every text candidate."""

        def run(dc):
            keep = _spool(dc, {"x": np.arange(3.0)}, tag="keep")
            drop = _spool(dc, {"y": np.arange(3.0)}, ("y",), tag="drop", gain=3.0)
            return seen(dc.spool([*keep, *drop]).select(tag=re.compile("keep")))

        both(run)


class TestRiders:
    """Seeded selections of coordinates sharing a dimension or on a grid."""

    @pytest.mark.parametrize("case", range(200))
    def test_seeded(self, case):
        """One spool of riders and grids, and up to three selections."""
        patches, steps = rider_chain(case)
        both(run_rider_chain, patches, steps)

    @pytest.mark.parametrize("case", range(20))
    def test_seeded_directory(self, case, tmp_path):
        """The same of the patches' files, read with their reader's hints."""
        patches, steps = rider_chain(case)
        both(run_rider_chain, patches, steps, materialize(patches, tmp_path))


class TestCounterpart:
    """Differences the D3a3 counterpart review found, each against dascore."""

    def test_float32_relative_bounds(self):
        """A float32 coordinate's relative window is resolved at float32."""
        m = get_quantity("m")

        def run(dc):
            x = np.arange(5, dtype=np.float32) * np.float32(0.1)
            spool = dc.spool([p.set_units(x="m") for p in _spool(dc, {"x": x})])
            return seen(spool.select(x=(-0.3 * m, 0.1 * m), relative=True))

        both(run)

    @pytest.mark.parametrize("first", [-1.9, 0.0])
    def test_float32_ends_without_a_step(self, first):
        """An end relative to labels without a step counts from the grid of
        the two ends, which single precision may place beside the upper one.
        """
        x = np.array([first, 1.1, 2.2, 3.0, 4.1, 5.2, 6.0, 7.1], np.float32)
        bounds = (np.float32(0), np.float32(-1.1))
        both(lambda dc: seen(_spool(dc, {"x": x}).select(x=bounds, relative=True)))

    def test_sample_counts_in_seconds(self):
        """A time envelope's samples are counted in seconds, as dascore counts."""
        start = np.datetime64("2024-01-01", "ns")
        time = start + np.arange(8) * np.timedelta64(100, "ms")
        both(
            lambda dc: seen(
                _spool(dc, {"time": time}, ("time",))
                .select(time=(None, start + np.timedelta64(350, "ms")))
                .select(time=(-1, None), samples=True)
                .select(time=(0, None), relative=True)
            )
        )

    def test_candidates_decide_shown_families(self):
        """A family the candidates' frame hides stays hidden after a pattern."""
        seconds = np.arange(5) * np.timedelta64(1, "s")
        times = np.datetime64("2024-01-01", "ns") + seconds

        def run(dc):
            drop = _spool(dc, {"time": times}, ("time",), tag="drop")
            keep = _spool(dc, {"time": np.arange(5.0)}, ("time",), tag="keep")
            spool = dc.spool([*drop, *keep]).select(tag=re.compile("keep"))
            return seen(spool.select(time=(10, None), relative=True))

        both(run)

    def test_positions_that_are_no_integers(self):
        """A sample range of a fraction is refused as a patch loads, not
        before, though the range after it counts from its samples.
        """

        def spool(dc):
            whole = _spool(dc, {"x": np.arange(5)})
            whole = whole.select(x=(0.5, 2), samples=True)
            return whole.select(x=(0, None), relative=True)

        assert both(lambda dc: len(spool(dc))).value == 1
        both(lambda dc: spool(dc).get_contents())
        assert "integers" in str(both(lambda dc: list(spool(dc))).error)

    @pytest.mark.parametrize("then", [None, (3, None), (0, 1)])
    def test_bools_are_positions(self, then):
        """False and True as the ends of a sample range are 0 and 1."""

        def run(dc):
            spool = _spool(dc, {"x": np.arange(6)})
            spool = spool.select(x=(False, True), samples=True)
            return seen(spool if then is None else spool.select(x=then))

        both(run)

    @pytest.mark.parametrize("use", FOLLOWS)
    def test_a_refusal_comes_first(self, use):
        """A range with its ends crossed is refused by whatever reads the
        rows next, though another selection came between.
        """

        def run(dc):
            coords = {"x": np.arange(6), "y": ("x", np.array([0, 2, 7, 5, 4, 9]))}
            refused = _spool(dc, coords).select(x=(4, 1))
            return FOLLOWS[use](refused.select(x=(1, 3)))

        assert isinstance(both(run).error, InvalidSpoolQueryError)

    @pytest.mark.parametrize(
        "ends",
        [
            ("2024-13-01", None),
            (None, "noon"),
            (np.datetime64("1970-01-01"), "2024-02-30"),
            ("3000-01-01", ...),
        ],
    )
    @pytest.mark.parametrize("name", ["time", "origin"])
    @pytest.mark.parametrize("kind", ["M8[ns]", "m8[ns]", "f8"])
    def test_text_that_tells_no_time(self, kind, name, ends):
        """Text that cannot be read as one is refused as a range of times, by
        the selection itself.
        """
        read = set()

        def run(dc):
            labels = {name: np.arange(6).astype(kind)}
            spool = _spool(dc, labels, dims=(name,)).select(**{name: ends})
            read.add(dc.__name__)
            return seen(spool)

        assert both(run).error is not None or (name, kind) == ("origin", "m8[ns]")
        assert len(read) in ((0, 2) if kind == "m8[ns]" else (0,))

    @pytest.mark.parametrize("name", ["time", "origin"])
    @pytest.mark.parametrize("other", [None, "m8[ns]", "f8"])
    @pytest.mark.parametrize(
        "ends",
        [("noon", None), ("2 s", None), ("noon", 2 * S), (2 * S, None), (2, 3 * S)],
    )
    def test_no_dates(self, name, other, ends):
        """Neither text that tells no date nor a span of seconds is one."""
        read = set()

        def run(dc):
            kinds = ["M8[ns]", other] if other else ["M8[ns]"]
            spools = [
                _spool(dc, {name: np.arange(4).astype(x)}, (name,)) for x in kinds
            ]
            spool = spools[0] + spools[1] if other else spools[0]
            spool = spool.select(**{name: ends})
            read.add(dc.__name__)
            return len(spool)

        both(run)
        assert len(read) != 1, "one library refuses where the other reads"

    @pytest.mark.parametrize("held", ["dates", "numbers", "both"])
    @pytest.mark.parametrize(
        "ends",
        [
            (np.timedelta64(2, "s"), None),
            (None, np.timedelta64(2, "D")),
            (np.timedelta64(1500, "ms"), np.timedelta64(2, "s")),
        ],
    )
    def test_a_span_without_relative(self, ends, held):
        """A forgotten `relative=True` is an error, not an empty spool, where
        the patches hold one kind.
        """

        def run(dc):
            days = np.datetime64("2024-01-01", "ns") + np.arange(4) * 86_400 * 10**9
            dates = _spool(dc, {"time": days}, ("time",))
            numbers = _spool(dc, {"time": np.arange(4.0)}, ("time",))
            spool = {"dates": dates, "numbers": numbers, "both": dates + numbers}[held]
            return len(spool.select(time=ends))

        out = both(run)
        if held == "both":
            assert out.error is None and out.value == 0
        else:
            assert isinstance(out.error, ParameterError)

    @pytest.mark.parametrize("ends", [(np.timedelta64(2, "s"), None), ("noon", None)])
    @pytest.mark.parametrize(
        "then",
        [
            lambda spool: spool.select(tag="dates"),
            lambda spool: spool.sort("tag").select(tag="numbers"),
            lambda spool: spool.select(time=("2200-01-01", None)),
            lambda spool: spool.unselect(tag="spans"),
            lambda spool: spool[0:0],
            lambda spool: spool.select(tag="spans"),
        ],
        ids=["select", "sort", "dates", "unselect", "position", "kept"],
    )
    def test_a_span_judged_by_the_chain(self, ends, then):
        """It fails where any later step leaves no patch, once that is read."""

        def run(dc):
            kinds = {"dates": "M8[s]", "numbers": "i8", "spans": "m8[s]", "text": "U2"}
            spool = dc.spool([])
            for name, kind in kinds.items():
                labels = {"time": np.arange(6).astype(kind)}
                spool = spool + _spool(dc, labels, ("time",), tag=name)
            return seen(then(spool.select(time=ends)))

        both(run)

    @pytest.mark.parametrize("dtype", ["i4", "i8", "u8"])
    @pytest.mark.parametrize("size", [-2, 2])
    @pytest.mark.parametrize("unit", ["ns", "s"])
    @pytest.mark.parametrize("side", [0, 1])
    def test_a_span_on_whole_numbers(self, side, unit, size, dtype):
        """An offset by a duration takes the numbers for its own unit."""
        ends = [None, None]
        ends[side] = np.timedelta64(size, unit)

        def run(dc):
            spool = _spool(dc, {"time": np.arange(6).astype(dtype)}, ("time",))
            return seen(spool.select(time=tuple(ends), relative=True))

        both(run)

    @pytest.mark.parametrize("size", [2, 10, -2])
    @pytest.mark.parametrize("unit", ["ps", "ns", "ms"])
    def test_a_span_on_dates(self, unit, size):
        """An offset on dates is of nanoseconds, whatever unit it came in."""
        start = np.timedelta64(size, "ms").astype(f"m8[{unit}]")

        def run(dc):
            time = np.datetime64("2024-01-01", "ns") + np.arange(8) * 1_000_000
            spool = _spool(dc, {"time": time}, ("time",))
            spool = spool.select(time=(start, None), relative=True)
            return seen(spool), seen(spool.chunk(time=0.002, keep_partial=True))

        both(run)

    @pytest.mark.parametrize("whole", ["patch", "spool"])
    @pytest.mark.parametrize("dtype", ["i4", "i8", "u8", "f8"])
    @pytest.mark.parametrize("ends", [(0, None), (None, 0), (0, 2)])
    def test_a_date_is_no_offset(self, ends, dtype, whole):
        """A date with `relative=True` on labels of numbers is an error."""
        ends = [None if x is None else np.datetime64(x, "s") for x in ends]

        def run(dc):
            spool = _spool(dc, {"x": np.arange(4).astype(dtype)})
            held = spool if whole == "spool" else spool[0]
            return seen(held.select(x=tuple(ends), relative=True))

        assert isinstance(both(run).error, TypeError)

    @pytest.mark.parametrize("chained", [False, True])
    @pytest.mark.parametrize("tag", ["dates", "numbers", "spans", "none"])
    @pytest.mark.parametrize(
        "ends, relative",
        [
            ((np.timedelta64(2, "s"), None), False),
            ((2 * S, None), False),
            (("noon", None), False),
            (("2 s", None), True),
            ((None, "-7 s"), True),
            ((pd.Timedelta("2s"), None), True),
        ],
    )
    def test_rows_left_out(self, tag, chained, ends, relative):
        """Patches that another term leaves out have no say in it."""

        def run(dc):
            kinds = {"dates": "M8[s]", "numbers": "i8", "spans": "m8[s]"}
            spool = dc.spool([])
            for name, kind in kinds.items():
                labels = {"time": np.arange(6).astype(kind)}
                spool = spool + _spool(dc, labels, ("time",), tag=name)
            if chained:
                spool = spool.select(tag=tag).select(time=ends, relative=relative)
            else:
                spool = spool.select(tag=tag, time=ends, relative=relative)
            return seen(spool)

        both(run)

    @pytest.mark.parametrize(
        "ends",
        [
            ("2 s", None),
            (None, "-1 s"),
            ("bob", None),
        ],
    )
    @pytest.mark.parametrize("kind", ["i8", "f8"])
    def test_an_offset_by_text_on_numbers(self, kind, ends):
        """The patch is counted, and refuses text as it loads."""

        def run(dc):
            spool = _spool(dc, {"x": np.arange(6).astype(kind)})
            spool = spool.select(x=ends, relative=True)
            with pytest.raises(TypeError):
                list(spool)
            return len(spool)

        assert both(run).value == 1

    @pytest.mark.parametrize(
        "ends", [(pd.Timedelta("2s"), None), (None, datetime.timedelta(seconds=-2))]
    )
    @pytest.mark.parametrize("kind", ["i8", "f8"])
    def test_an_offset_by_a_duration_on_numbers(self, kind, ends):
        """A duration is no offset along numbers, refused by the spool."""

        def run(dc):
            spool = _spool(dc, {"x": np.arange(6).astype(kind)})
            return spool.select(x=ends, relative=True)

        assert isinstance(both(run).error, ParameterError)

    @pytest.mark.parametrize("labels", [np.array([]), np.full(3, np.nan)])
    @pytest.mark.parametrize("start", ["noon", np.datetime64("3000-01-01"), 1.0])
    def test_no_labels(self, labels, start):
        """A patch without labels says so, whatever it is asked for."""

        def run(dc):
            data = np.zeros(len(labels))
            patch = dc.Patch(data=data, coords={"x": labels}, dims=("x",))
            return patch.select(x=(start, None))

        assert isinstance(both(run).error, CoordError)

    @pytest.mark.parametrize(
        "other", [np.array(["aa", "b"]), np.arange(2, dtype="m8[ns]")]
    )
    @pytest.mark.parametrize("name", ["time", "origin"])
    def test_text_beside_other_kinds(self, name, other):
        """Text that is no date may name what another patch holds."""

        def run(dc):
            dates = np.datetime64("2024-01-01", "ns") + np.arange(2)
            spools = [_spool(dc, {name: x}, dims=(name,)) for x in (dates, other)]
            return seen((spools[0] + spools[1]).select(**{name: ("aa", None)}))

        both(run)

    @pytest.mark.parametrize("start", ["1.5 s", "-1 seconds", "bob", "nat", "1 year"])
    @pytest.mark.parametrize("kind", ["M8[s]", "m8[s]", "f8"])
    def test_offsets_in_text(self, kind, start):
        """An offset written as text states the labels that it leaves."""

        def run(dc):
            spool = _spool(dc, {"time": np.arange(6).astype(kind)}, dims=("time",))
            return seen(spool.select(time=(start, None), relative=True))

        both(run)

    @pytest.mark.parametrize("then", [None, (0, 2)])
    def test_negative_percents_count_from_the_end(self, then):
        """A negative percent of a row's extent counts back from its end."""
        percent = get_quantity("percent")

        def run(dc):
            spool = _spool(dc, {"x": np.arange(5.0)})
            spool = spool.select(x=(-25 * percent, None), relative=True)
            return seen(spool if then is None else spool.select(x=then))

        both(run)


START = np.datetime64("2024-01-01", "ns")


def _at(seconds):
    """START plus a number of seconds, to the nanosecond."""
    return START + np.timedelta64(round(seconds * 1e9), "ns")


def _stations(dc, step=0.25):
    """Twelve patches of ten one-second samples: three stations of eight
    channels `step` apart along the fiber, four blocks of time, every other
    one tagged even.
    """
    patches = []
    for i in range(12):
        station, block = i % 3, i // 3
        patch = dc.Patch(
            data=np.zeros((8, 10)),
            coords={
                "distance": np.arange(8) * step + 2.0 * station,
                "time": START + (np.arange(10) + 10 * block) * np.timedelta64(1, "s"),
            },
            dims=("distance", "time"),
        )
        tag = "odd" if i % 2 else "even"
        patches.append(patch.update_attrs(station=f"S{station}", tag=tag))
    return dc.spool(patches)


def _narrowing(k):
    """Selection `k` of a chain: by time or distance in turn, each range
    inside the last, its bounds between samples.
    """
    if k % 2:
        return {"distance": (0.05 * k, 6.0 - 0.06 * k)}
    return {"time": (_at(0.45 * k), _at(40 - 0.55 * k))}


# Selections of every kind a chain may take, each keeping some rows.
KINDS = (
    lambda k: {"time": (_at(0.45 * k), _at(40 - 0.55 * k))},
    lambda k: {"distance": (0.05 * k, 6.0 - 0.06 * k)},
    lambda k: {"station": ("S0", "S1", "S2")[: 3 - (k > 20)]},
    lambda k: {"tag": "*e*"},
    lambda k: {"station": re.compile("S[0-2]")},
    lambda k: {"time": (_at(-100), _at(100))},
    lambda k: {"time": (_at(0.4 * k), None), "distance": (None, 6.0 - 0.05 * k)},
    lambda k: {"time": (None, ...)},
)


def _chain(dc, spool, steps, show=True):
    """Each step selected in turn: every step's length and contents where
    `show` (realizing each before the next), and what the last one shows.
    """
    out = []
    for step in steps:
        spool = spool.select(**step)
        if show:
            out.append((len(spool), spool.get_contents()))
    return out, seen(spool)


def _windowed(dc):
    """A spool that windows left no piece of, its rows read."""
    spool = _spool(dc, {"x": np.arange(6)}).select(x=[[90, 91], [95, 96]])
    assert len(spool) == 0
    return spool


# Spools that have no patches and can get none.
WITHOUT_PATCHES = {
    "made so": lambda dc: dc.spool([]),
    "chunked": lambda dc: dc.spool([]).chunk(time=1),
    "joined": lambda dc: dc.spool([]) + dc.spool([]),
    "windows": _windowed,
    "with an inventory": lambda dc: dc.spool([]).attach_inventory(
        dc.examples.inventory_patch_pair()[1]
    ),
}


@pytest.mark.parametrize("made", WITHOUT_PATCHES)
class TestNoPatches:
    """A spool that can have no patches knows no names, so it takes any."""

    @pytest.mark.parametrize("verb", ["select", "unselect"])
    @pytest.mark.parametrize(
        "query",
        [
            {"station": "a*"},
            {"time": ("2024-01-01", None), "station": ["a", "b"]},
            {"x": [[0, 1], [2, 3]]},
            {"_attrs": {"station": 1}},
            {"_attrs": "x", "x": 2},
            {"source_path": "a"},
        ],
    )
    def test_any_name(self, made, verb, query):
        """The spool given is empty, and takes a name again."""

        def run(dc):
            spool = getattr(WITHOUT_PATCHES[made](dc), verb)(**query)
            return len(spool), list(spool), len(spool.select(nope=1))

        # dascore's unselect asks the names the windows were taken of
        alone = made == "windows" and verb == "unselect"
        assert (run(dasrust) if alone else both(run).value)[0] == 0

    @pytest.mark.parametrize("flag", ["samples", "relative"])
    def test_offsets(self, made, flag):
        """Positions and offsets of any name too, but no explicit ranges."""

        def run(dc, ends):
            return len(WITHOUT_PATCHES[made](dc).select(x=ends, **{flag: True}))

        assert both(run, (0, 2)).value == 0
        assert isinstance(both(run, [[0, 1], [2, 3]]).error, ParameterError)

    @pytest.mark.parametrize("verb", ["select", "unselect"])
    @pytest.mark.parametrize(
        "query",
        [
            {"_attrs": {"x": 1}, "_coords": {"x": (0, 1)}},
            {"_attrs": {"x": 1}, "x": 2},
            {"_attrs": "x"},
            {"_coords": {"x": [[0, 1, 2]]}},
            {"_coords": {"x": [[0, 1], [2]]}},
        ],
    )
    def test_malformed(self, made, verb, query):
        """A name given twice or without a value is refused still, and so are
        windows of other than two ends.
        """

        def run(dc):
            return len(getattr(WITHOUT_PATCHES[made](dc), verb)(**query))

        if made == "windows" and verb == "unselect":
            with pytest.raises(InvalidSpoolQueryError):
                run(dasrust)
        else:
            assert both(run).error is not None


def test_unlike_numbers_of_windows():
    """Windows along two coordinates go in pairs, on an empty spool too."""
    query = {"x": [[0, 1]], "y": [[0, 1], [2, 3]]}
    out = both(lambda dc: len(dc.spool([]).select(_coords=query)))
    assert isinstance(out.error, ParameterError)


class TestKnownNames:
    """A folder may get patches, and a selection leaves the names known."""

    @pytest.mark.parametrize("verb", ["select", "unselect"])
    @pytest.mark.parametrize("made", ["folder", "index", "selected", "selected twice"])
    def test_unknown_name(self, made, verb, tmp_path):
        """A name that none states is refused, though no patch is left."""

        def run(dc):
            if made in ("folder", "index"):
                folder = tmp_path / dc.__name__
                folder.mkdir(exist_ok=True)
                spool = dc.spool(folder).update(progress=None)
                if made == "index":
                    spool = dc.spool(index=spool.indexer.index_path)
            else:
                spool = _spool(dc, {"x": np.arange(6)}, tag="a").select(tag="b")
                spool = spool if made == "selected" else spool.select(x=(1, 2))
            assert len(spool) == 0
            return len(getattr(spool, verb)(nope="a"))

        assert isinstance(both(run).error, InvalidSpoolQueryError)


class TestChained:
    """Chains of selections, each step's rows as dascore's at every depth."""

    def test_offsets_after_a_duration_on_a_number(self):
        """A relative duration on distance empties the patch, so a later
        relative selection finds no row.
        """

        def selected(dc):
            spool = dc.spool([dc.get_example_patch()])
            second = np.timedelta64(1, "s")
            spool = spool.select(distance=(second, None), relative=True)
            spool = spool.select(distance=(1, None), relative=True)
            return len(spool), [x.shape for x in spool]

        both(selected)

    DEPTHS = (1, 5, 10, 20, 40)

    @pytest.mark.parametrize("step", [0.25, 0.1])
    @pytest.mark.parametrize("show", [True, False])
    @pytest.mark.parametrize("depth", DEPTHS)
    def test_ranges(self, depth, show, step):
        """Ranges inside the last, on time and distance in turn; channels
        on an exact grid, and on one whose labels round.
        """
        steps = [_narrowing(k) for k in range(depth)]
        both(lambda dc: _chain(dc, _stations(dc, step), steps, show))

    @pytest.mark.parametrize("depth", DEPTHS)
    def test_every_kind(self, depth):
        """Ranges, attrs, globs, patterns, ranges wider than the last and
        open ones, in turn.
        """
        steps = [KINDS[k % len(KINDS)](k) for k in range(depth)]
        both(lambda dc: _chain(dc, _stations(dc), steps))

    @pytest.mark.parametrize("depth", DEPTHS)
    def test_from_times_alone(self, depth):
        """The memory spool of the benchmark: ranges keeping every row."""

        def run(dc):
            spool = _stations(dc)
            spool.get_contents()
            steps = [{"time": (START, _at(3600 - k))} for k in range(depth)]
            return _chain(dc, spool, steps, show=False)

        both(run)

    def test_branches(self):
        """Views of one parent, realized in turn, share nothing."""

        def run(dc):
            parent = _stations(dc).select(time=(_at(3.5), _at(31.2)))
            first = seen(parent)
            kids = [
                parent.select(time=(_at(12.5), _at(25.1))),
                parent.select(distance=(1.1, 4.9)),
                parent.select(station="S1"),
                parent.select(time=(_at(1), _at(9.5))),
            ]
            shown = [seen(kid) for kid in kids]
            again = [seen(kids[0].select(distance=(0.6, 2.2))), seen(kids[1])]
            return first, shown, again, seen(parent)

        both(run)

    @pytest.mark.parametrize("where", [0, 3])
    def test_ids(self, where):
        """A chain through the patches a position slice keeps."""

        def run(dc):
            spool, out = _stations(dc), []
            steps = [_narrowing(k) for k in range(6)]
            for step in steps[:where]:
                spool = spool.select(**step)
                out.append(spool.get_contents())
            spool = spool[1:8]
            spool.get_contents()
            return out, _chain(dc, spool, steps[where:])

        both(run)

    def test_sorted(self):
        """A chain over a spool sorted by an attr."""

        def run(dc):
            spool = _stations(dc).sort("station")
            spool.get_contents()
            return _chain(dc, spool, [_narrowing(k) for k in range(8)])

        both(run)

    def test_unselected(self):
        """A chain through the patches an unselect leaves."""

        def run(dc):
            spool = _stations(dc).select(time=(_at(2.5), _at(35.5)))
            spool.get_contents()
            spool = spool.unselect(tag="odd")
            spool.get_contents()
            return _chain(dc, spool, [_narrowing(k) for k in range(1, 6)])

        both(run)

    @pytest.mark.parametrize(
        "then",
        [
            {"time": [_at(0.5), _at(39.5)]},
            {"distance": (0.1 * get_unit("m"), 6.0 * get_unit("m"))},
            {"time": (1, -1), "samples": True},
            {"time": (9, None), "samples": True},
            {"time": (_at(0.5) - START, None), "relative": True},
        ],
    )
    def test_steps_replayed_whole(self, then):
        """A step the whole log replays, after ranges cutting rows already
        cut: a range given as a list or with units, which leaves no reader
        told of its coordinate, so an earlier cut of a cut row ends at its
        bound; a sample range, and one emptying the rows cut; a relative
        range. Then ranges of the other coordinate, which keep the rows
        emptied.
        """
        steps = [
            {"time": (_at(0.9), _at(38.9))},
            {"distance": (0.13, 5.9)},
            {"time": (_at(1.3), _at(38.6))},
            {"distance": (0.27, 5.8)},
        ]
        steps += [then] + [_narrowing(k) for k in (5, 7, 9)]
        both(lambda dc: _chain(dc, _stations(dc), steps))

    def test_rows_dropped_between(self):
        """Rows a range drops from among the candidates, holding no channel
        inside it, beside rows on other lattices: what is left snaps on its
        own lattice.
        """

        def run(dc):
            patches = []
            for station in range(4):
                shift = station % 2
                ns = np.arange(20) * 1_000_000_000 + 500_000_000 * shift
                patch = dc.Patch(
                    data=np.zeros((8, 20)),
                    coords={
                        "distance": np.arange(8) * 0.25 + 0.125 * shift,
                        "time": START + ns.astype("timedelta64[ns]"),
                    },
                    dims=("distance", "time"),
                )
                patches.append(patch.update_attrs(station=f"S{station}"))
            steps = [
                {"time": (_at(2.2), _at(17.8))},
                {"distance": (0.55, 0.7)},
                {"time": (_at(4.2), _at(15.8))},
                {"distance": (0.3, 1.2)},
                {"time": (_at(6.1), _at(13.2))},
            ]
            return _chain(dc, dc.spool(patches), steps)

        both(run)

    def test_float32_bounds(self):
        """A float32 grid's bounds snap within a margin its untrimmed
        envelope sets, not the one a selection left.
        """

        def run(dc):
            x = dc.get_coord(start=np.float32(0), step=np.float32(0.1), shape=(1001,))
            steps = [{"x": (0.0, 1.0)}, {"x": (0.20001, 0.8)}]
            return _chain(dc, _spool(dc, {"x": x}), steps)

        both(run)

    def test_emptied_then_relative(self):
        """A row a sample range empties stays empty through a relative range
        on another dimension.
        """

        def run(dc):
            coords = {"x": np.arange(5.0), "y": np.arange(5.0)}
            steps = [
                {"x": (99, None), "samples": True},
                {"y": (0, None), "relative": True},
            ]
            return _chain(dc, _spool(dc, coords, ("x", "y")), steps)

        both(run)

    def test_riders_beside_a_dropped_row(self):
        """A row a range drops beside one whose rider the next range trims."""

        def run(dc):
            sparse = np.array([0.0, 10.0, 20.0])
            dense = np.arange(21.0) + 0.5
            patches = [
                dc.Patch(
                    data=np.zeros(len(x)),
                    coords={"x": x, "y": ("x", y)},
                    dims=("x",),
                )
                for x, y in ((sparse, sparse), (dense, np.arange(21.0) * 10))
            ]
            steps = [{"x": (0.4, 3.6)}, {"x": (1.4, 2.6)}]
            return _chain(dc, dc.spool(patches), steps)

        both(run)

    @pytest.mark.parametrize("case", range(60))
    def test_riders(self, case):
        """Up to six ranges on spools of riders and grids, whose samples
        the replay follows from one selection to the next.
        """
        patches, steps = range_chain(case)
        both(run_rider_chain, patches, steps)

    def test_matches_of_one_kind(self):
        """A pattern leaving rows of one kind of a coordinate the
        candidates hold in two.
        """

        def run(dc):
            numbers = _spool(dc, {"x": np.arange(5.0) * 0.5}, tag="number")
            times = _spool(dc, {"x": START + np.arange(5) * 1_000_000}, tag="time")
            spool = dc.spool([*numbers, *times])
            out = [seen(spool.select(x=(0.3, 1.7)))]
            spool = spool.select(x=(0.3, 1.7))
            spool.get_contents()
            out.append(seen(spool.select(tag=re.compile("number"))))
            numbers = spool.select(tag=re.compile("number"))
            out.append(seen(numbers.select(x=(0.6, 1.4))))
            return out

        both(run)


class TestUnitAttrs:
    """A unit attr's selector reads as units: any spelling of the unit."""

    VALUES = (
        "strain",
        "ϵ",
        get_quantity("strain"),
        get_unit("strain"),
        "meter/second",
        get_quantity("m/s"),
        ["strain", "meter/second", "K"],
        "foo",
        "m*",
        "m*s",
    )

    @pytest.mark.parametrize("kind", ["memory", "directory"])
    def test_spellings(self, tmp_path, kind):
        """Each spelling selects and unselects as dascore's does."""

        def tags(dc):
            base = dc.get_example_patch()
            patches = [
                base.update_attrs(data_units="strain", tag="strain"),
                base.update_attrs(data_units="m/s", tag="velocity"),
                base.update_attrs(tag="unitless"),
            ]
            spool = dc.spool(patches)
            if kind == "directory":
                path = tmp_path / dc.__name__
                path.mkdir(exist_ok=True)
                for patch in patches:
                    patch.io.write(path / f"{patch.attrs.tag}.h5", "DASDAE")
                spool = dc.spool(path).update(progress=None)
            return [
                [
                    sorted(x.attrs.tag for x in how(data_units=value))
                    for how in (spool.select, spool.unselect)
                ]
                for value in self.VALUES
            ]

        found = both(tags).value
        assert found[0] == found[2] == [["strain"], ["unitless", "velocity"]]
