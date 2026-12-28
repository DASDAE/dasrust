"""
The Rust API's memory spool (`crates/dasrust`) against `dasrust.spool`,
which the boundary suite keeps equal to dascore's, through
`_engine._rust_api`: the relation a spool of patches reads, column by
column beside the bindings' own; and its selections, each member as the
patch tests compare one, or the refusal's class and message.

Each selector is one the Rust API states: text, a glob, labels, a value,
a range of numbers, times or durations, or samples; not a pattern, a
quantity, a text range or a relative one.
"""

import copy
import re
import types
import warnings
from fnmatch import fnmatchcase
from numbers import Real
from pathlib import Path

import numpy as np
import pytest
from dascore.utils.downloader import fetch

import dasrust
from boundary import Outcome, run
from core import rider_cases
from core.spool_cases import (
    build_patch,
    s_select_attr,
    s_select_distance,
    s_select_rider,
    s_select_samples,
    s_select_time,
    spool_case,
)
from core.test_spool_selection import KINDS, _at, _narrowing, _stations
from dasrust import _engine
from rust_api.test_patch import _assert_same as _assert_patch
from rust_api.test_patch import _assert_words

RUST = _engine._rust_api
START = np.datetime64("2024-01-02T00:00:00", "ns")
NSLC = ("source_id", "network", "station", "location", "component")
# `_stations` builds its spool with this, which keeps the patches
GATHER = types.SimpleNamespace(Patch=dasrust.Patch, spool=list)


def _case_patches(seed):
    """The patches of a seeded spool case, as dasrust builds them."""
    return [build_patch(dasrust, spec) for spec in spool_case(seed)["patches"]]


def _trace(rng, k):
    """A one-channel `(channel, time)` patch, its channel numbered, with
    codes as MiniSEED's along it and as attrs too.
    """
    codes = {
        "network": rng.choice(["IU", "UW", "XX"]),
        "station": f"S{int(rng.integers(0, 40)):03d}",
        "location": rng.choice(["", "00", "10"]),
        "component": rng.choice(["BHZ", "HHZ", "EHN"]),
    }
    net, sta, loc, cha = codes.values()
    source = f"FDSN:{net}_{sta}_{loc}_{cha[0]}_{cha[1]}_{cha[2]}"
    start = START + np.timedelta64(int(rng.integers(0, 600)), "s")
    coords = {
        "channel": np.arange(1),
        "time": dasrust.get_coord(
            start=start,
            step=np.timedelta64(10, "ms"),
            shape=(int(rng.integers(5, 50)),),
        ),
    }
    for name, label in zip(NSLC, [source, *codes.values()], strict=True):
        coords[name] = ("channel", np.array([label]))
    data = rng.random((1, coords["time"].shape[0])).astype(np.float32)
    attrs = {
        "station": codes["station"],
        "network": codes["network"],
        "tag": f"t{k % 3}",
    }
    return dasrust.Patch(
        data=data, coords=coords, dims=("channel", "time"), attrs=attrs
    )


def _traces(seed, count=12):
    """One-channel patches as a MiniSEED reader's, seeded."""
    rng = np.random.default_rng(seed)
    return [_trace(rng, k) for k in range(count)]


def _assorted():
    """Patches whose attrs hold every kind the index types, and values it
    holds none of.
    """
    base = dasrust.get_example_patch()
    return [
        base.update_attrs(
            gain=2.5, flag=True, count=3, shot=START, span=np.timedelta64(5, "s")
        ),
        base.update_attrs(
            gain=np.nan, flag=False, tag="", shot=np.datetime64("NaT", "ns")
        ),
        base.update_attrs(code="x", history=("a",), data_units="m/s"),
        base.update_attrs(code=7),
    ]


# files the Rust API reads, of several formats and patches a file
READ = (
    "mseed_small",
    "etna_9n_3chan_10s.mseed",
    "h5_simple_1.h5",
    "conoco_segy_1.sgy",
    "iDAS005_tdms_example.626.tdms",
)


def _read_path(name):
    """The path of a file READ names."""
    if name == "mseed_small":
        return str(Path(__file__).parents[1] / "data" / "mseed_small.mseed")
    return str(fetch(name))


class TestRelation:
    """The relation the Rust API builds equals the bindings' of the same patches."""

    def _assert_same(self, patches):
        python, rust = RUST.relation(patches)
        assert list(rust) == list(python)
        for name, column in python.items():
            assert rust[name] == column, name

    @pytest.mark.parametrize("case", range(60))
    def test_spool_cases(self, case):
        """The seeded cases' patches: times of every family, runs, riders."""
        self._assert_same(_case_patches(case))

    @pytest.mark.parametrize("case", range(5))
    def test_traces(self, case):
        """One-channel patches with text coordinates and code attrs."""
        self._assert_same(_traces(case))

    def test_attrs_of_every_kind(self):
        """Numbers, flags, times, durations, text; nulls, NaN, NaT and lists out."""
        self._assert_same(_assorted())

    def test_attrs_named_as_frame_columns(self):
        """An attr named as a coordinate's units or envelope column, which
        dascore's frame takes for the coordinate's, is left out of the rows
        a merge plans with, as the frame leaves it out; one named for no
        coordinate a patch holds stays.
        """
        coords = {"channel": np.arange(2), "time": np.arange(3.0)}
        attrs = {"channel_units": "m", "channel_step": 2, "gauge_min": 3}
        patches = [
            dasrust.Patch(
                data=np.zeros((2, 3)),
                coords=coords,
                dims=("channel", "time"),
                attrs={**attrs, "tag": tag, "channel_units": units},
            )
            for tag, units in [("a", "m"), ("b", "ft")]
        ]
        python, rust = RUST.relation(patches)
        assert rust == python
        names = {column.split()[1] for column in rust if column.startswith("attr ")}
        assert {"gauge_min", "tag"} <= names
        assert not names & {"channel_units", "channel_step"}

    @pytest.mark.parametrize("name", READ)
    def test_reads(self, name):
        """The patches each reads, the Rust API's beside dasrust's: each row
        names the patch the read found by its key, as the bindings' rows do;
        a miniSEED trace's is its own.
        """
        path = _read_path(name)
        python, rust = RUST.relation(list(dasrust.read(path)), path)
        assert list(rust) == list(python)
        for column, values in python.items():
            assert rust[column] == values, column
        if name.endswith("mseed"):
            assert all(key.startswith("v2:") for key in rust["source_patch_key"])


def _python(patches, steps, realize=False, members="iter"):
    """The spool dasrust makes of the patches, selected by each step in
    turn, each spool's members read where `realize`: its length and
    members, by position where `members` is "get", or its refusal.
    """

    def call():
        spool = dasrust.spool(patches)
        for queries, samples in steps:
            spool = spool.select(samples=samples, **queries)
            if realize:
                list(spool)
        length = len(spool)
        if members == "get":
            return length, [spool[i] for i in range(length)]
        return length, list(spool)

    return run(call)


def _of_none(patches, steps):
    """Whether the first step that dasrust refuses is of an empty spool."""
    made = [_python(patches, steps[:k]) for k in range(len(steps) + 1)]
    refused = next(k for k, spool in enumerate(made) if spool.error is not None)
    return refused > 0 and made[refused - 1].value[0] == 0


def _assert_spool(
    patches, *steps, message=True, realize=False, members="iter", path=None
):
    """The Rust spool's length and members equal dasrust's, member by member
    in order, or it refuses as dasrust does: the same class, and where
    `message`, the same message. The Rust spool reads `path` where given,
    whose patches dasrust's read gave as `patches`; its members are made by
    `members`, and each spool's members are read after it where `realize`.
    What dasrust refuses of an empty spool gives an empty one in Rust.
    """
    steps = _stepped(steps)
    rust = run(RUST.spool, patches, steps, realize, members, path)
    python = _python(patches, steps, realize, members)
    if python.error is not None and _of_none(patches, steps):
        assert rust.error is None, f"Rust raises {rust.error!r}"
        assert rust.value[:2] == (0, [])
        return
    if python.error is not None:
        assert rust.error is not None, (
            f"Rust selects where dasrust raises {python.error!r}"
        )
        assert type(rust.error) is type(python.error), (rust.error, python.error)
        if message:
            _assert_words(rust.error, python.error)
        return
    assert rust.error is None, f"Rust raises {rust.error!r}"
    (count, members, _), (length, held) = rust.value, python.value
    # a member emptied is counted until the members are read, as in dascore
    assert (count, len(members)) == (length, len(held))
    for got, patch in zip(members, held, strict=True):
        _assert_patch(Outcome(got), Outcome(patch))


def _matched(patch, name, query):
    """The labels of a patch's text coordinate a text matches, as `fnmatch`
    reads its patterns, `[^` as `[!`.
    """
    texts = [query] if isinstance(query, str) else list(query)
    patterns = [t.replace("[^", "[!") for t in texts]
    labels = [str(x) for x in np.asarray(patch.coords.get_array(name)).ravel()]
    return [x for x in labels if any(fnmatchcase(x, p) for p in patterns)]


def _stepped(steps):
    """Steps as the hook takes them, a dict a selection by value."""
    return [(q, False) if isinstance(q, dict) else q for q in steps]


def _same_members(rust, patches):
    """The Rust spool's length and members are these patches, in order."""
    count, members, _ = rust
    assert count == len(patches)
    for got, patch in zip(members, patches, strict=True):
        _assert_patch(Outcome(got), Outcome(patch))


def _stationed(stations, k):
    """A `(channel, time)` patch, a station along each channel, starting
    `k` minutes after START.
    """
    return dasrust.Patch(
        data=np.arange(3.0 * len(stations)).reshape(len(stations), 3) + 100 * k,
        coords={
            "channel": np.arange(len(stations)),
            "time": dasrust.get_coord(
                start=START + np.timedelta64(60 * k, "s"),
                step=np.timedelta64(1, "s"),
                shape=(3,),
            ),
            "station": ("channel", np.array(stations)),
        },
        dims=("channel", "time"),
    )


def _expressible(value) -> bool:
    """Whether a selector is one the Rust API states."""
    if isinstance(value, str) or value is None:
        return True
    if isinstance(value, tuple) and len(value) == 2:
        return all(_end(x) for x in value)
    if isinstance(value, list | tuple | set):
        return all(_expressible(x) and not isinstance(x, tuple) for x in value)
    return isinstance(value, int | float | np.datetime64 | np.timedelta64)


def _end(value) -> bool:
    """Whether a range end is one the Rust API states."""
    ends = (int, float, np.integer, np.floating, np.datetime64, np.timedelta64)
    return value is None or value is ... or isinstance(value, ends)


def _numbers_on_times(patches, queries) -> bool:
    """Whether a range of numbers meets a patch's time held as times, which
    dascore reads as seconds and the Rust API refuses.
    """
    for name, value in queries.items():
        if not (isinstance(value, tuple) and len(value) == 2):
            continue
        numbers = [x for x in value if x is not None and x is not ...]
        real = (
            isinstance(x, Real) and not isinstance(x, bool | np.bool_) for x in numbers
        )
        if not numbers or not all(real):
            continue
        for patch in patches:
            coord = patch.coords.coord_map.get(name)
            if coord is not None and np.asarray(coord.values).dtype.kind in "mM":
                return True
    return False


def _drawn(case):
    """A seeded case's patches and 1-3 selections of every attr form, ranges
    on time, distance and the rider of time, and samples; each draw the Rust
    API cannot state, a pattern, a quantity or a text bound, left out.
    """
    draws = (s_select_attr, s_select_time, s_select_distance, s_select_samples)
    draws = (*draws, s_select_rider)
    rng = np.random.default_rng([case, 11])
    spec = spool_case(case)
    patches = _case_patches(case)
    steps = []
    for _ in range(int(rng.integers(1, 4))):
        _, queries, options = draws[int(rng.integers(len(draws)))](rng, spec)
        if not all(_expressible(v) for v in queries.values()):
            continue
        samples = options.get("samples", False)
        if not samples and _numbers_on_times(patches, queries):
            continue
        steps.append((queries, samples))
    return patches, steps


# seeds of chains bounding a rider after a cut left its range unknown
RANGE_CUTS = (106, 149, 193, 289, 297, 302, 317, 358, 386, 392, 416, 424, 456)
RANGE_CUTS = (*RANGE_CUTS, 493, 516, 541, 555, 565, 572)
RIDER_CUTS = (245, 316, 536, 621, 638, 675, 694, 733, 756)


def _rider_chain(chain, seed):
    """A seeded rider case's patches and its chain's selections, relative
    ones left out.
    """
    specs, steps = chain(seed)
    patches = [rider_cases.build_patch(dasrust, spec) for spec in specs]
    kept = [(q, o.get("samples", False)) for q, o in steps if not o.get("relative")]
    return patches, kept


def _rider(x, y):
    """One patch along `x`, `y` riding it."""
    data = np.arange(len(x), dtype=np.float64)
    coords = {"x": np.asarray(x), "y": ("x", np.asarray(y, dtype=np.float64))}
    return dasrust.Patch(data=data, coords=coords, dims=("x",))


def _holed(runs, tag):
    """A patch whose times are `runs` runs of ten samples a millisecond
    apart, each a minute after the last.
    """
    ms = np.timedelta64(1, "ms")
    starts = START + np.timedelta64(60, "s") * np.arange(runs)
    parts = [dasrust.get_coord(start=t, step=ms, shape=(10,)) for t in starts]
    times = dasrust.concat_coords(*parts)
    coords = {"distance": np.arange(2.0), "time": times}
    data = np.arange(2 * len(times), dtype=np.float64).reshape(2, -1)
    dims, attrs = ("distance", "time"), {"tag": tag}
    return dasrust.Patch(data=data, coords=coords, dims=dims, attrs=attrs)


def _minute(minutes, ms=0):
    """The time `minutes` minutes and `ms` milliseconds after START."""
    return START + np.timedelta64(60 * minutes, "s") + np.timedelta64(ms, "ms")


class TestSelect:
    """Selections of a Rust spool, member by member as dasrust's."""

    @pytest.mark.parametrize(
        "case", [*range(80), 92, 143, 342, 348, 387, 442, 287, 486, 534]
    )
    def test_spool_cases(self, case):
        """The seeded cases' selections; of the later seeds, each a rider
        bounded after a cut, or numpy numbers on times.
        """
        patches, steps = _drawn(case)
        _assert_spool(patches, *steps)

    @pytest.mark.parametrize("case", [*range(0, 80, 5), 143, 342])
    def test_members_read_between_selections(self, case):
        """Each spool's members read before the next selection, which then
        starts from the rows read.
        """
        patches, steps = _drawn(case)
        _assert_spool(patches, *steps, realize=True)

    @pytest.mark.parametrize(
        "chain", [rider_cases.range_chain, rider_cases.rider_chain]
    )
    @pytest.mark.parametrize("case", [106, 245, 316, 386])
    def test_rider_chains_read_between_selections(self, chain, case):
        """Rider chains, each spool's members read before the next."""
        patches, steps = _rider_chain(chain, case)
        _assert_spool(patches, *steps, realize=True)

    @pytest.mark.parametrize("members", ["get", "load_all"])
    @pytest.mark.parametrize("case", range(0, 80, 8))
    def test_members_by_position_and_loaded(self, case, members):
        """Members made by `get` and by `load_all` are those `iter` makes."""
        patches, steps = _drawn(case)
        _assert_spool(patches, *steps, members=members)

    @pytest.mark.parametrize("name", ["mseed_small", "etna_9n_3chan_10s.mseed"])
    def test_read_patches_stay_lazy(self, name):
        """Patches the Rust API reads, selected: members lazy as `iter` makes
        them and loaded by `load_all`, each as dasrust's of its read.
        """
        path = _read_path(name)
        patches = list(dasrust.read(path))
        start = min(p.coords.min("time") for p in patches)
        steps = [
            {"time": (start + np.timedelta64(1, "s"), None)},
            ({"time": (2, -2)}, True),
        ]
        for members, lazy in [("iter", True), ("load_all", False)]:
            _assert_spool(patches, *steps, members=members, path=path)
            rust = RUST.spool([], [(q, False) for q in steps[:1]], False, members, path)
            assert rust[0] == len(patches)
            assert rust[2] is lazy

    @pytest.mark.parametrize(
        "steps",
        [
            [{"x": (None, 14)}, {"y": (None, 100.0)}],
            [{"x": (None, 14)}, {"y": (1.0, 6.0)}],
            [{"x": (None, 14)}, ({"y": (0, 2)}, True), {"y": (0.5, 3.5)}],
            [{"x": (None, 14)}, {"x": (13, None), "y": (1, 6)}],
            [({"x": (1, 3)}, True), {"y": (2.0, 4.0)}],
        ],
    )
    def test_riders_after_a_cut(self, steps):
        """A range on a rider whose labels a cut left of unknown range,
        which dascore reads before it selects: each member kept.
        """
        _assert_spool([_rider(np.arange(12, 16), [1, 3, 6, 10])], *steps)

    def test_a_rider_of_a_dimension_cut_empty(self):
        """A cut empties the dimension: once its rider is read, the spool
        states no labels of it, and a range on it is refused as dascore
        refuses it.
        """
        patches = [_rider(np.arange(4.0), [3, 0, 2, 1])]
        _assert_spool(patches, ({"x": (0, 0)}, True), {"x": (0, 2), "y": (0, 2)})
        _assert_spool(patches, {"x": (1, 2)}, {"y": (0, 1)})

    @pytest.mark.parametrize(
        ("chain", "case"),
        [
            *((rider_cases.range_chain, s) for s in [*range(60), *RANGE_CUTS]),
            *((rider_cases.rider_chain, s) for s in [*range(200, 240), *RIDER_CUTS]),
        ],
    )
    def test_rider_chains(self, chain, case):
        """Ranges and samples on dimensions and their riders, integers,
        floats, regular and not, chained.
        """
        patches, steps = _rider_chain(chain, case)
        _assert_spool(patches, *steps)

    @pytest.mark.parametrize(
        "steps",
        [
            [{"time": (_minute(5, 20), _minute(6, -1))}],
            [{"time": (_minute(5, 5), _minute(6, 2))}],
            [{"time": (_minute(270, 20), None)}],
            [{"time": (_minute(299, 20), None)}],
            [
                {"time": (_minute(5, 20), _minute(6, 30))},
                {"time": (_minute(6, 15), None)},
            ],
            [
                {"time": (_minute(1, 20), _minute(259, 30))},
                {"time": (_minute(259, 15), None)},
            ],
            [{"time": (None, _minute(0, 4))}, {"distance": (1.0, None)}],
            [({"time": (5, -5)}, True), {"time": (_minute(100, 3), _minute(102))}],
            [
                {"time": (_minute(1, 20), _minute(259, 30))},
                ({"time": (-3, None)}, True),
            ],
        ],
    )
    def test_more_runs_than_the_index_holds(self, steps):
        """Times of more runs than `max_index_runs` beside fewer, ranges
        in their holes, across them and past them: the runs a range clips
        to read from the patches.
        """
        patches = [_holed(300, "a"), _holed(3, "b"), _holed(260, "c")]
        _assert_spool(patches, *steps)

    @pytest.mark.parametrize("step", [0.25, 0.1])
    @pytest.mark.parametrize("depth", [1, 5, 10, 20])
    def test_ranges_inside_the_last(self, depth, step):
        """Ranges on time and distance in turn, each inside the last, its
        ends between samples: members cut at every depth.
        """
        steps = [_narrowing(k) for k in range(depth)]
        _assert_spool(_stations(GATHER, step), *steps)

    @pytest.mark.parametrize("depth", [1, 5, 10, 20])
    def test_every_kind_in_turn(self, depth):
        """Ranges, labels, globs, ranges wider than the last and open ones."""
        kinds = [k for i, k in enumerate(KINDS) if i != 4]
        steps = [kinds[k % len(kinds)](k) for k in range(depth)]
        _assert_spool(_stations(GATHER), *steps)

    @pytest.mark.parametrize(
        "queries",
        [
            {"time": (_at(3.5), None)},
            {"time": (None, _at(-1))},
            {
                "time": (
                    _at(-5),
                    _at(50),
                )
            },
            {
                "time": (
                    _at(9.5),
                    _at(10.5),
                )
            },
            {
                "time": (
                    _at(9.2),
                    _at(9.8),
                )
            },
            {"distance": (1.0, 1.0)},
            {"distance": (100.0, None)},
            {"distance": (None, 0.3), "time": (_at(20), None)},
        ],
    )
    def test_ranges_cut_drop_or_keep(self, queries):
        """A range cutting members, dropping them, keeping them whole, or
        falling between two samples of each.
        """
        _assert_spool(_stations(GATHER), queries)

    @pytest.mark.parametrize(
        "queries",
        [
            {"station": "S1"},
            {"station": ["S0", "S2"]},
            {"tag": "*v*"},
            {"tag": "od?"},
            {"station": "S9"},
            {"station": "S0", "tag": "even"},
            {"station": None},
            {"station": np.array(["S0", "S2"])},
            {"station": np.array(["S*"])},
            {"station": np.array([])},
            {"time": (None, None)},
        ],
    )
    def test_attrs(self, queries):
        """Labels, membership, globs, both at once, none matched, no-ops."""
        _assert_spool(_stations(GATHER), queries)

    @pytest.mark.parametrize(
        "samples",
        [
            {"time": (2, 5)},
            {"time": (None, -3)},
            {"time": (-2, None)},
            {"time": (20, None)},
            {"distance": (1, 3), "time": (0, 1)},
            {"time": (None, None)},
        ],
    )
    def test_samples(self, samples):
        """Samples of each member, after a range and before one."""
        before = {"time": (_at(4.5), _at(27.5))}
        _assert_spool(_stations(GATHER), (samples, True))
        _assert_spool(
            _stations(GATHER), before, (samples, True), {"distance": (0.3, 4.0)}
        )

    def test_chains_to_nothing(self):
        """A chain emptying the spool, and selections of it after."""
        steps = [{"station": "S0"}, {"tag": "nope"}, {"time": (None, START)}]
        _assert_spool(_stations(GATHER), *steps)

    def test_attrs_named_as_frame_columns(self):
        """An attr the frame leaves out still selects, as dascore's index
        holds it.
        """
        patches = [
            dasrust.get_example_patch().update_attrs(distance_units=units, tag=tag)
            for tag, units in [("a", "m"), ("b", "ft")]
        ]
        _assert_spool(patches, {"distance_units": "ft"})

    @pytest.mark.parametrize(
        "units",
        [
            "meter/second",
            "m / s",
            "m/s",
            "meter*second",
            "m*",
            "m/?",
            "[m]",
            "strain",
            "ϵ",
            "",
            "nonsense",
            ["meter/second", "foot"],
            {"m/s", "x"},
            ["kHz", 3],
            None,
        ],
    )
    def test_units_attrs_select_by_their_units(self, units):
        """A `*_units` attr's query is read as units: any spelling of them,
        and an extra attr's own text.
        """
        stated = ["m/s", "m*s", "strain", "ft", "kHz"]
        extra = ["meter/second", "m", "x", "ft", "m/?"]
        patches = [
            p.update_attrs(data_units=u, extra_units=x, tag=str(k))
            for k, (p, u, x) in enumerate(zip(_traces(0, count=5), stated, extra))
        ]
        _assert_spool(patches, {"data_units": units})
        _assert_spool(patches, {"extra_units": units})

    def test_a_patch_given_twice_is_one_member(self):
        """A spool holds an instance once, as dascore's does, and a copy of
        one is the instance; another of equal content is another member.
        """
        patch = dasrust.get_example_patch()
        _assert_spool([patch, patch, patch.update_attrs(tag="x"), patch])
        _assert_spool([patch, copy.copy(patch)])
        _assert_spool([patch, copy.deepcopy(patch), patch.update_attrs()])
        _assert_spool([dasrust.get_example_patch(), dasrust.get_example_patch()])

    @pytest.mark.parametrize(
        "queries",
        [
            {"gain": 2.5},
            {"gain": (2.0, None)},
            {"count": [3, 7]},
            {"code": 7},
            {"code": [7, "x"]},
            {"code": "x"},
            {"code": ("a", "b")},
            {"flag": True},
            {"flag": False},
            {"shot": START},
            {"shot": (START, None)},
            {"span": np.timedelta64(5, "s")},
            {"span": (None, np.timedelta64(1, "s"))},
            {"tag": ""},
            {"data_id": ""},
            {"gain": None},
            {"gain": "2.5"},
            {"count": np.timedelta64(1, "s")},
        ],
    )
    def test_values_of_every_kind(self, queries):
        """Numbers, flags, times and durations equal or in a range; text
        and values of a kind an attr holds none of matching nothing.
        """
        if not all(_expressible(v) for v in queries.values()):
            pytest.skip("a text range, which the Rust API does not state")
        _assert_spool(_assorted(), queries)

    @pytest.mark.parametrize("case", range(4))
    def test_traces(self, case):
        """One-channel traces by their code attrs: globs, labels, both; and
        by time, each trace cut to it.
        """
        patches = _traces(case, count=30)
        t0 = START + np.timedelta64(200, "s")
        for queries in [
            {"station": "S0[0-1]*"},
            {"network": ["IU", "XX"], "tag": "t1"},
            {"network": "UW", "time": (t0, t0 + np.timedelta64(300, "s"))},
            {"station": "S00?", "network": "IU"},
        ]:
            _assert_spool(patches, queries)


class TestRefusals:
    """Selectors refused as dasrust refuses them, in its class."""

    @pytest.mark.parametrize(
        "queries",
        [
            {"nope": 1},
            {"time": "0*"},
            {"time": "00"},
            {"time": 5},
            {"time": START},
            {"time": True},
            {"channel": {"0"}},
            {"tag": (None, None)},
            {"tag": (1, START)},
            {"time": (1, START)},
            {"time": (START, START - np.timedelta64(1, "s"))},
            {"network": np.nan},
            {"network": [np.nan]},
            {"network": [None]},
            {"time": (np.nan, None)},
        ],
    )
    def test_selectors(self, queries):
        """Unknown names; a coordinate of no text given other than a range;
        ranges of no bound, of two kinds or reversed; values the index cannot
        type.
        """
        _assert_spool(_traces(0), queries)

    def test_membership_on_a_coordinate(self):
        """Labels a coordinate of no text is one of, as a set states them:
        the Rust API shows them as a list.
        """
        _assert_spool(_traces(0), {"time": {"BHZ", "HHZ"}}, message=False)

    def test_arrays_on_a_coordinate(self):
        """Labels, positions and masks are for patches."""
        positions = {"time": np.array([0, 1])}
        for query in (positions, {"time": np.array([True, False])}):
            _assert_spool(_traces(0), (query, False), message=False)
        _assert_spool(_traces(0), (positions, True), message=False)

    def test_unknown_names_hint_where_codes_moved(self):
        """The hint dascore gives for the attrs its 0.1 releases held."""
        patch = dasrust.get_example_patch()
        _assert_spool([patch], {"station": "A"})
        _assert_spool([patch], {"instrument_id": "A"})

    @pytest.mark.parametrize(
        "samples", [{"time": 3}, {"tag": (0, 2)}, {"tag": (0, 2), "time": (0, 1)}]
    )
    def test_samples(self, samples):
        """An index of samples, and samples of attrs."""
        _assert_spool(_traces(0), (samples, True))

    def test_reversed_numbers(self):
        """A reversed range of numbers on an attr and on a coordinate."""
        _assert_spool(_stations(GATHER), {"distance": (4.0, 1.0)})
        _assert_spool(_assorted(), {"gain": (2000, 1000)})


class TestDeviations:
    """Where the Rust spool selects otherwise than dascore, each logged in
    `docs/deviations.md` under "The Rust API".
    """

    def _held(self, patches, queries):
        """How many members dasrust's spool and the Rust one hold."""
        python = len(dasrust.spool(patches).select(**queries))
        return python, RUST.spool(patches, [(queries, False)])[0]

    @pytest.mark.parametrize("patches", [[], [dasrust.get_example_patch()]])
    def test_an_empty_spool_selects_as_an_empty_spool(self, patches):
        """A spool of no patches, or a merge of what a selection left none
        of, takes any name in both (DASDAE/dascore#1999); one that a selection
        emptied, and a group by any name, only in the Rust API.
        """
        none = [({"tag": "none"}, False)] if patches else []
        python = dasrust.spool(patches)
        python = (python.select(tag="none") if patches else python).chunk(time=None)
        refused = dasrust.exceptions.InvalidSpoolQueryError
        asked = {"time": (START, None)}
        assert len(python.select(**asked)) == 0
        assert len(python.select(time=(0, 2), samples=True)) == 0
        if patches:
            with pytest.raises(refused):
                dasrust.spool(patches).select(tag="none").select(nope=1)
            assert RUST.spool(patches, [*none, ({"nope": (0, 1)}, False)])[0] == 0
        with pytest.raises(refused):
            python.chunk(time=None, group="tag")
        for step in [
            ("select", asked),
            ("iselect", {"time": (0, 2)}),
            ("merge", "time", {"group": ["tag"]}),
            ("concatenate", "time", {"group": ["tag"]}),
        ]:
            assert RUST.spool(patches, none, after=[("merge", "time"), step])[0] == 0

    def test_numbers_do_not_select_times(self):
        """A number on a datetime is seconds since 1970 to dascore; the Rust
        spool refuses it, as the Rust patch does.
        """
        patches = [dasrust.get_example_patch()]
        assert len(dasrust.spool(patches).select(time=(0, 2e9))) == 1
        with pytest.raises(TypeError, match="does not select labels of datetime64"):
            RUST.spool(patches, [({"time": (0, 2e9)}, False)])

    @pytest.mark.parametrize("items", [["0", "1"], [0, 1], [], ["0"], [0, 1, 2]])
    def test_items_on_a_coordinate_are_no_range(self, items):
        """A list on a coordinate of no text is its range's ends to dascore,
        which takes two numbers and refuses others; the Rust API refuses it as
        both refuse a set.
        """
        python = _python(_traces(0), [({"channel": items}, False)])
        assert (python.error is None) == (items == [0, 1])
        said = re.escape(f"does not select along 'channel' by {items}. Numbers, times")
        with pytest.raises(dasrust.exceptions.InvalidSpoolQueryError, match=said):
            RUST.spool(_traces(0), [({"channel": items}, False)])

    @pytest.mark.parametrize(
        "ends", [(0, 2), (None, 2.5), (np.datetime64(1, "ns"), None)]
    )
    def test_no_range_on_text(self, ends):
        """A range on a coordinate every patch holds as text is refused at
        select, as dasrust and dascore refuse it.
        """
        texts = {"s": np.array(["AX", "B", "AY"])}
        patches = [
            dasrust.Patch(np.arange(3.0), coords, ("s",))
            for coords in (texts, {"s": np.arange(3.0)})
        ]
        _assert_spool(patches[:1], {"s": ends}, message=False)
        with pytest.raises(dasrust.exceptions.InvalidSpoolQueryError):
            RUST.spool(patches[:1], [({"s": ends}, False)])
        if ends[0] == 0:
            _assert_spool(patches, {"s": ends})

    def test_numbers_select_times_no_member_left_holds(self):
        """The refusal is judged on the members a selection kept: where none
        holds times, numbers select the others' numbers, as in dascore.
        """
        timed = dasrust.get_example_patch().update_attrs(tag="a")
        coords = {"time": np.arange(6.0), "distance": np.arange(2.0)}
        numbered = dasrust.Patch(
            data=np.zeros((2, 6)),
            coords=coords,
            dims=("distance", "time"),
            attrs={"tag": "b"},
        )
        _assert_spool([timed, numbered], {"tag": "b"}, {"time": (2.0, 4.0)})
        with pytest.raises(TypeError, match="does not select labels"):
            RUST.spool([timed, numbered], [({"time": (2.0, 4.0)}, False)])

    def test_numbers_select_times_no_member_a_replay_kept_holds(self):
        """The members a selection kept are those its replay keeps: a row
        whose samples a cut left outside a range holds no member.
        """
        start = np.datetime64("2024-01-01", "ns")
        numbered = dasrust.Patch(
            data=np.zeros((10, 6)),
            coords={"x": np.arange(10), "time": np.arange(6)},
            dims=("x", "time"),
        )
        timed = dasrust.Patch(
            data=np.zeros((10, 6)),
            coords={
                "x": np.arange(5, 15),
                "time": start + np.arange(6) * np.timedelta64(1, "s"),
            },
            dims=("x", "time"),
        )
        steps = [({"x": (5, None)}, True), {"x": (0, 9)}, {"time": (2, 4)}]
        _assert_spool([numbered, timed], *steps)
        assert RUST.spool([numbered, timed], _stepped(steps))[1][0]["data"].shape == (
            5,
            3,
        )

    def test_text_does_not_select_times(self):
        """Text on an attr of times is a time to dascore; the Rust spool
        compares text with text, which no time equals.
        """
        patches = [dasrust.get_example_patch().update_attrs(shot=START)]
        assert self._held(patches, {"shot": "2024-01-02"}) == (1, 0)
        assert self._held(patches, {"shot": START}) == (1, 1)

    @pytest.mark.parametrize(
        ("queries", "alike"),
        [
            ({"source_id": "FDSN:*_S01*"}, True),
            ({"component": "BHZ"}, True),
            ({"component": ["BHZ", "HHZ"]}, True),
            ({"component": {"BHZ", "HH*"}}, True),
            ({"location": ["0?", "1*"]}, True),
            ({"location": ["00", "1?", "x"]}, True),
            ({"source_id": "FDSN:*_S0[!1]*"}, False),
            ({"location": ""}, True),
            ({"source_id": "FDSN:??_S0[^1]*", "component": "?HZ"}, True),
            ({"component": "nope"}, True),
        ],
    )
    def test_text_selects_a_spools_text_coordinates(self, queries, alike):
        """Text on a text coordinate keeps the members holding a label it
        matches (dascore#1833), as `fnmatch` reads it, and a later
        selection narrows them. dascore keeps the same but for its other
        reading of `[!...]`. The traces' network and station are attrs too,
        which a name selects first.
        """
        patches = _traces(0, count=40)
        names = queries.items()
        kept = [p for p in patches if all(_matched(p, n, q) for n, q in names)]
        python = run(lambda: list(dasrust.spool(patches).select(**queries)))
        assert (python.value == kept) == alike
        _same_members(RUST.spool(patches, [(queries, False)]), kept)
        later = {"time": (START + np.timedelta64(300, "s"), None)}
        steps = [(queries, False), (later, False)]
        narrowed = list(dasrust.spool(kept).select(**later)) if kept else []
        _same_members(RUST.spool(patches, steps), narrowed)

    @pytest.mark.parametrize(
        "query", ["AB*", "CD01", "*[^1]", "?D0?", ["AB01", "CD02"]]
    )
    @pytest.mark.parametrize("members", ["iter", "load_all"])
    def test_rows_of_several_labels_are_trimmed(self, query, members):
        """A text keeps the members holding a label it matches, each
        trimmed to those labels as its own select trims it (dascore#1833).
        dascore keeps others too, whose ends leave room for one, and loads
        them without samples.
        """
        stations = [
            ["AB01", "AB02", "CD01"],
            ["CD01", "CD02"],
            ["AB03"],
            ["CD03", "AB04"],
        ]
        patches = [_stationed(s, k) for k, s in enumerate(stations)]
        held = [p for p in patches if _matched(p, "station", query)]
        trimmed = [p.select(station=query) for p in held]
        steps = [({"station": query}, False)]
        _same_members(RUST.spool(patches, steps, False, members), trimmed)
        python = list(dasrust.spool(patches).select(station=query))
        assert [p for p in python if p.size] == trimmed
        later = {"time": (START + np.timedelta64(61, "s"), None)}
        rust = RUST.spool(patches, [*steps, (later, False)], True, members)
        _same_members(rust, list(dasrust.spool(trimmed).select(**later)))

    @pytest.mark.parametrize("label", ["*", ["A", "B"]])
    def test_riders_restated_by_text_still_resolve(self, label):
        """Text matching every label a cut left keeps the rows it restated
        to read them, whose other riders a later range still reads: as
        dascore selects without the text.
        """
        patch = dasrust.Patch(
            data=np.arange(3.0),
            coords={
                "x": np.arange(3),
                "label": ("x", np.array(["A", "B", "C"])),
                "y": ("x", np.array([0.0, 5.0, 1.0])),
            },
            dims=("x",),
        )
        cut, later = {"x": (0, 1)}, {"y": (0, 10)}
        rust = RUST.spool([patch], _stepped([cut, {"label": label}, later]))
        _same_members(rust, _python([patch], _stepped([cut, later])).value[1])
        assert list(rust[1][0]["coords"]["y"]["values"]) == [0.0, 5.0]

    @pytest.mark.parametrize("last", [{"depth": (1, 3)}, {"x": (1, 2)}])
    def test_a_rider_read_keeps_the_gap_a_flag_left(self, last):
        """A rider read after other selections hides no gap a flag left in the
        dimension beside it, across which no merge joins.
        """

        def patch(start, flag):
            coords = {
                "x": np.arange(5.0),
                "depth": ("x", np.array([0.0, 1, 3, 7, 9])),
                "time": np.arange(4.0) + start,
                "good": ("time", np.array(flag)),
            }
            data = np.arange(20.0).reshape(5, 4) + 100 * start
            return dasrust.Patch(data=data, coords=coords, dims=("x", "time"))

        patches = [patch(0, [1, 1, 0, 1]), patch(4, [1, 1, 1, 1])]
        steps = [{"good": (1, 1)}, {"x": (0, 3)}, last]
        spool = dasrust.spool(patches)
        for step in steps:
            spool = spool.select(**step)
        after = [("merge", "time")]
        merged = RUST.spool(patches, _stepped(steps), False, "iter", None, after)
        for got, want in zip(merged[1], spool.chunk(time=None), strict=True):
            np.testing.assert_array_equal(got["data"], want.data)
            for name, coord in got["coords"].items():
                np.testing.assert_array_equal(coord["values"], want.get_array(name))
        times = [list(x["coords"]["time"]["values"]) for x in merged[1]]
        assert times == [[0, 1], [3, 4, 5, 6, 7]]
        _same_members(RUST.spool(patches, _stepped(steps)), list(spool))

    def test_read_traces_select_by_their_codes(self):
        """Read traces select by their text coordinates, members lazy until
        loaded (dascore#1833).
        """
        path = _read_path("etna_9n_3chan_10s.mseed")
        patches = list(dasrust.read(path))
        kept = [p for p in patches if _matched(p, "station", "0006[!7]")]
        assert 0 < len(kept) < len(patches)
        steps = [({"station": "0006[!7]"}, False)]
        for members, lazy in [("iter", True), ("load_all", False)]:
            rust = RUST.spool([], steps, False, members, path)
            _same_members(rust, kept)
            assert rust[2] is lazy

    @pytest.mark.parametrize(
        ("query", "kept"),
        [
            ({"AB01", "CD*"}, ["AB01", "CD01"]),
            (["AB01", "CD*"], ["AB01", "CD01"]),
            (np.array(["AB0?", "x"]), ["AB01", "AB02"]),
            (["A?0[!1]", 7], ["AB01"]),
            ("AB0[!1]", ["AB01"]),
            ("AB0[^1]", ["AB02"]),
        ],
    )
    def test_attr_text_follows_one_glob_rule(self, query, kept):
        """A string is a Unix-style pattern and a set or list matches where
        any of its patterns does (dascore#1833), as `fnmatch` reads them;
        dascore keeps `kept`, `[!...]` being a set holding `!`.
        """
        stations = ["AB01", "AB02", "CD01"]
        patches = [
            p.update_attrs(station=s)
            for p, s in zip(_traces(0, count=3), stations, strict=True)
        ]
        patterns = [query] if isinstance(query, str) else query
        patterns = [p.replace("[^", "[!") for p in patterns if isinstance(p, str)]
        wanted = [s for s in stations if any(fnmatchcase(s, p) for p in patterns)]
        python = dasrust.spool(patches).select(station=query)
        assert [p.attrs.station for p in python] == kept
        count, members, _ = RUST.spool(patches, [({"station": query}, False)])
        assert count == len(wanted)
        assert [m["attrs"]["station"] for m in members] == wanted

    def test_units_left_to_pint_compare_as_text(self):
        """A `*_units` attr's query is units to dascore, any spelling of them;
        the Rust spool compares the text of units its core leaves to pint.
        """
        patches = [dasrust.get_example_patch().update_attrs(data_units="degC")]
        assert self._held(patches, {"data_units": "degC"}) == (1, 0)
        assert self._held(patches, {"data_units": "°C"}) == (1, 1)
        patches = [dasrust.get_example_patch().update_attrs(data_units="ms")]
        assert self._held(patches, {"data_units": "m,s"}) == (1, 0)

    def test_paths_count_the_process_patches(self):
        """A memory spool's sources are named by a random id each in dascore;
        in the Rust spool by each patch's number in the process.
        """
        patches = _traces(0, count=3)
        python = dasrust.spool(patches).get_contents()["source_path"]
        assert all(re.fullmatch("memorypatch://[0-9a-f]{32}", p) for p in python)
        uuid = {"source_path": "memorypatch://" + "?" * 32}
        assert self._held(patches, uuid) == (3, 0)
        assert self._held(patches, {"source_path": "memorypatch://*"}) == (3, 3)

    def test_reserved_names_are_left_out_unwarned(self):
        """An attr named as a structural index column is left out of the
        rows, as in dascore, which warns of it; the Rust spool leaves it out
        with no warning.
        """
        patches = [dasrust.get_example_patch().update_attrs(dtype="x", patch=3)]
        with pytest.warns(UserWarning, match="Skipping reserved attr name"):
            python, rust = RUST.relation(patches)
        assert rust == python
        assert not any(name.startswith(("dtype__", "patch__")) for name in rust)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            refused = run(RUST.spool, patches, [({"patch": 3}, False)])
        assert isinstance(refused.error, dasrust.exceptions.InvalidSpoolQueryError)

    def test_values_are_judged_at_select(self):
        """An attr's query is judged when the rows are first read in dascore;
        the Rust spool judges it when it selects.
        """
        spool = dasrust.spool(_traces(0)).select(tag=(None, None))
        with pytest.raises(dasrust.exceptions.InvalidSpoolQueryError):
            len(spool)
        rust = run(RUST.spool, _traces(0), [({"tag": (None, None)}, False)])
        assert isinstance(rust.error, dasrust.exceptions.InvalidSpoolQueryError)
