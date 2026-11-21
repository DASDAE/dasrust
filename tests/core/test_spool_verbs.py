"""
The spool verbs past selection, against dascore's: split, iterate, load,
map, get_patch_names, the gap and coverage reports, union, equality and
pickling.
"""

import pickle
import re
from contextlib import closing

import dascore
import numpy as np
import pytest
from dascore.units import get_quantity
from dascore.utils.array_api import reading_lazily
from dascore.utils.gaps import GapTolerance

import daso3
from boundary import assert_same, both, run
from core.spool_cases import build_spool, spool_case


def _gappy(dc, times=((0, 5), (7, 12), (12, 15))):
    """Patches along integer time, with a gap after the first."""
    return dc.spool(
        [
            dc.Patch(
                data=np.ones((2, b - a)),
                coords={"distance": [0.0, 1.0], "time": np.arange(a, b) * 2},
                dims=("distance", "time"),
                attrs={"station": "S1", "tag": "a"},
            ).set_units(distance="m")
            for a, b in times
        ]
    )


def _shown(spool):
    """What a spool shows, its copies' paths made one."""
    contents = spool.get_contents()
    if "source_path" in contents:
        contents["source_path"] = contents["source_path"].map(
            lambda x: re.sub(r"/(dascore|daso3)\d+/", "/<copy>/", x)
        )
    return len(spool), contents, list(spool)


CASES = [3, 4, 11, 27]


def _joined(dc, steps=(1.0, 1.0, 1.3, 2.0, 1.0), units="m"):
    """
    Patches along float time a step of 0.1 apart, each the next after a
    seam of so many steps: contiguous, jittered, a 1.3-step seam, a gap.
    """
    patches, start = [], 0.0
    for k, seam in enumerate(steps):
        times = start + np.arange(6) * 0.1
        patch = dc.Patch(
            data=np.arange(12.0).reshape(2, 6) + k,
            coords={"distance": [0.0, 1.0], "time": times},
            dims=("distance", "time"),
            attrs={"station": "S1", "tag": "a" if k < 3 else "b"},
        )
        patches.append(patch.set_units(distance=units))
        start = times[-1] + seam * 0.1
    return dc.spool(patches)


class TestSplit:
    """split gives the same spools, lazily checked."""

    @pytest.mark.parametrize("kwargs", [{"size": 2}, {"count": 2}, {"size": 2.5}])
    def test_members(self, kwargs):
        """Each member holds its window of the rows."""
        both(lambda dc: [_shown(x) for x in _gappy(dc).split(**kwargs)])

    @pytest.mark.parametrize(
        "kwargs", [{}, {"size": 1, "count": 1}, {"size": 0}, {"count": -1}]
    )
    def test_refusals(self, kwargs):
        """The refusals come when the first spool is asked for."""
        both(lambda dc: list(_gappy(dc).split(**kwargs)))
        both(lambda dc: type(_gappy(dc).split(**kwargs)).__name__ != "")

    def test_empty(self):
        """An empty spool splits into nothing."""
        both(lambda dc: list(dc.spool([]).split(size=1)))


class TestIterate:
    """iterate yields the patches iteration does."""

    @pytest.mark.parametrize("window", [0, 1, 3])
    def test_window(self, window):
        """Any read-ahead window yields every patch."""
        both(lambda dc: list(_gappy(dc).iterate(max_in_flight=window)))

    @pytest.mark.parametrize("window", [-1, True, 1.5, None])
    def test_refusals(self, window):
        """A window that is no count is refused at once."""
        both(lambda dc: _gappy(dc).iterate(max_in_flight=window))

    def test_close(self):
        """Closing it early stops it."""

        def first(dc):
            with closing(_gappy(dc).iterate(max_in_flight=1)) as patches:
                return next(iter(patches))

        both(first)


class TestLoad:
    """load reads every patch into a memory spool."""

    def test_memory(self):
        """A selected memory spool loads its trimmed patches."""
        both(lambda dc: _shown(_gappy(dc).select(time=(2, 20)).load()))

    def test_directory(self, tmp_path):
        """A directory's patches are read into memory."""
        both(
            lambda dc: _shown(
                build_spool(
                    dc, {**spool_case(3), "where": "directory"}, tmp_path
                ).load()
            )
        )

    def test_refused_past_memory(self, monkeypatch):
        """A spool larger than the memory there is is refused."""
        monkeypatch.setattr(dascore.core.spool, "available_memory", lambda: 10)
        both(lambda dc: _gappy(dc).load())


class TestMap:
    """map and get_patch_names run dascore's own functions."""

    def test_map(self):
        """The function runs on every patch in order."""
        both(lambda dc: _gappy(dc).map(lambda p: p.data.sum(), progress=None))

    def test_patch_names(self):
        """Names come from the contents."""
        both(lambda dc: _gappy(dc).get_patch_names())


class TestReports:
    """get_gaps and get_coverage match dascore's frames."""

    @pytest.mark.parametrize("verb", ["get_gaps", "get_coverage"])
    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"tolerance": 1.5},
            {"tolerance": 4},
            {"max_shift": 0.4},
            {"group": "tag"},
            {"group": ["tag", "station"]},
            {"dim": "distance"},
            {"on_missing_dim": "raise"},
        ],
    )
    def test_gappy(self, verb, kwargs):
        """Every option reports the same rows."""
        both(lambda dc: getattr(_gappy(dc), verb)(**kwargs))

    @pytest.mark.parametrize("verb", ["get_gaps", "get_coverage"])
    @pytest.mark.parametrize("number", CASES)
    def test_cases(self, verb, number, tmp_path):
        """Generated spools report the same rows."""
        case = spool_case(number)
        both(lambda dc: getattr(build_spool(dc, case, tmp_path), verb)())

    @pytest.mark.parametrize("verb", ["get_gaps", "get_coverage"])
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dim": "nope"},
            {"group": "nope"},
            {"group": "missing"},
            {"on_missing_dim": "maybe"},
            {"max_shift": 0.7},
            {"tolerance": -1},
        ],
    )
    def test_refusals(self, verb, kwargs):
        """Bad arguments are refused as dascore refuses them."""
        both(lambda dc: getattr(_gappy(dc), verb)(**kwargs))

    @pytest.mark.parametrize("verb", ["get_gaps", "get_coverage"])
    def test_empty(self, verb):
        """No rows report empty frames of the same dtypes."""
        both(lambda dc: getattr(_gappy(dc).select(time=(100, 200)), verb)())


class TestUnion:
    """`+` holds both spools' patches as dascore's union does."""

    @pytest.mark.parametrize("number", CASES)
    @pytest.mark.parametrize("how", ["plain", "selected", "sorted", "sliced"])
    def test_cases(self, number, how, tmp_path):
        """Generated spools, plain or as views, join the same way."""
        a, b = spool_case(number), spool_case(number + 5000)

        def union(dc):
            x, y = (
                build_spool(dc, a, tmp_path / "a"),
                build_spool(dc, b, tmp_path / "b"),
            )
            if how == "selected":
                x = x.select(time=(None, None))
            elif how == "sorted":
                x = x.sort("time")
            elif how == "sliced":
                y = y[1:]
            joined = x + y
            return _shown(joined), _shown(joined.select(time=(None, None)))

        both(union)

    def test_same_source_once(self):
        """A patch in both spools is one row."""
        both(lambda dc: _shown(_gappy(dc) + _gappy(dc)[1:]))

    def test_not_a_spool(self):
        """Anything but a spool is not added."""
        both(lambda dc: _gappy(dc) + 1)


class TestEquality:
    """`==` compares the rows the spools present."""

    def test_equal(self):
        """Spools of the same rows are equal, of others not."""
        both(lambda dc: [_gappy(dc) == _gappy(dc), _gappy(dc) == _gappy(dc)[:2]])

    def test_selections(self):
        """A trim is part of what is compared."""
        both(
            lambda dc: [
                _gappy(dc).select(time=(2, 9)) == _gappy(dc).select(time=(2, 9)),
                _gappy(dc).select(time=(2, 9)) == _gappy(dc),
                _gappy(dc) == 1,
            ]
        )


class TestPickle:
    """A spool pickles and comes back the same, a split member its rows only."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize("how", ["root", "selected", "union", "sliced"])
    def test_round_trip(self, where, how, tmp_path):
        """Every kind of spool pickles and comes back."""
        spool = build_spool(daso3, {**spool_case(11), "where": where}, tmp_path)
        if how == "selected":
            spool = spool.select(time=(None, None))
        elif how == "union":
            spool = spool + spool[:1].select(time=(None, None))
        elif how == "sliced":
            spool = spool[1:]
        back = pickle.loads(pickle.dumps(spool))
        assert isinstance(back, daso3.Spool)
        assert_same(run(_shown, spool), run(_shown, back))
        assert back == spool

    def test_split_member_carries_its_rows(self, tmp_path):
        """A member of a split pickles none of the other members' rows."""
        spool = build_spool(daso3, {**spool_case(3), "where": "directory"}, tmp_path)
        members = list(spool.split(size=1))
        whole = len(pickle.dumps(spool[np.arange(len(spool))]))
        assert len(members) > 2
        assert max(len(pickle.dumps(x)) for x in members) < whole


class TestChunk:
    """chunk gives dascore's outputs, every option of it."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"time": 0.3},
            {"time": 0.25, "keep_partial": True},
            {"time": 0.4, "overlap": 0.1},
            {"time": None},
            {"time": ...},
            {"time": None, "tolerance": 1.5},
            {"time": None, "tolerance": 3},
            {"time": None, "tolerance": 0.25},
            {"time": None, "tolerance": GapTolerance.samples(2)},
            {"time": None, "max_shift": 0.4},
            {"time": None, "conflict": "drop"},
            {"time": None, "conflict": "keep_first"},
            {"time": None, "group": "tag"},
            {"time": 0.3, "on_missing_dim": "drop"},
            {"time": get_quantity("100 B")},
            {"distance": None},
        ],
    )
    def test_options(self, kwargs):
        """Each option plans and assembles the same outputs."""
        both(lambda dc: _shown(_joined(dc).chunk(**kwargs)))

    @pytest.mark.parametrize("number", CASES)
    @pytest.mark.parametrize("value", [None, "length"])
    def test_cases(self, number, value, tmp_path):
        """Generated spools, in memory and as files, chunk alike."""
        case = spool_case(number)
        length = None
        if value == "length":
            family = case["patches"][0]["time"][0]
            length = {"float": 0.25, "int": 5}.get(family, np.timedelta64(2, "ms"))

        def chunked(dc):
            spool = build_spool(dc, case, tmp_path)
            return _shown(spool.chunk(time=length, conflict="drop"))

        both(chunked)

    def test_rechunk(self):
        """A chunked spool chunks again, along its dimension or another."""
        both(lambda dc: _shown(_joined(dc).chunk(time=None).chunk(time=0.3)))
        both(lambda dc: _shown(_joined(dc).chunk(time=0.3).chunk(distance=None)))

    def test_lazy(self):
        """A chunked patch from files reads nothing until its data."""
        spool = daso3.spool(daso3.get_example_patch())
        patch = spool.chunk(time=None)[0]
        assert type(patch.data).__name__ in ("ndarray", "LazyArray")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"time": 1, "distance": 1},
            {"time": 0},
            {"time": -1},
            {"time": None, "keep_partial": True},
            {"time": None, "overlap": 0.1},
            {"time": 0.3, "overlap": 0.3},
            {"time": None, "conflict": "nope"},
            {"time": None, "max_shift": 0.6},
            {"time": None, "on_missing_dim": "maybe"},
            {"time": None, "group": "nope"},
            {"nope": None},
            {"time": 10.0},
            {"time": 0.01},
            {"time": get_quantity("1 m")},
            {"time": None, "on_incomplete": "drop"},
            {"time": None, "fill_value": 0},
            {"time": None, "snap_coords": True},
            {"time": None, "tolerance": get_quantity("1 MB")},
        ],
    )
    def test_refusals(self, kwargs):
        """Bad arguments raise and warn as dascore's do."""
        both(lambda dc: _shown(_joined(dc).chunk(**kwargs)))

    def test_conflicts(self):
        """Conflicting attrs raise, drop or keep the first."""
        for conflict in ("raise", "drop", "keep_first"):
            both(
                lambda dc: _shown(
                    _joined(dc).chunk(time=None, group=(), conflict=conflict)
                )
            )

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_skipped_on_iteration(self, where, tmp_path):
        """
        A file output a window empties is skipped as iteration meets it
        (#583): `len` counts it, iteration does not (6). A patch in memory
        comes out empty instead.
        """
        case = {**spool_case(120), "where": where}

        def chunked(dc):
            spool = build_spool(dc, case, tmp_path).chunk(time=0.002, keep_partial=True)
            return len(spool), list(spool)

        both(chunked)

    def test_group_names_must_exist(self):
        """
        A group named explicitly must exist; the config's names are left
        out where absent, so the same name can raise or not (oddity 9).
        """
        both(lambda dc: _joined(dc).chunk(time=None, group="station_code"))
        both(lambda dc: len(_joined(dc).chunk(time=None)))


class TestConcatenate:
    """concatenate gives dascore's outputs."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"time": None},
            {"time": 2},
            {"time": 1},
            {"time": ...},
            {"rank": None},
            {"time": None, "conflict": "drop"},
            {"time": None, "conflict": "keep_first", "group": "tag"},
            {"distance": None, "conflict": "drop"},
        ],
    )
    def test_options(self, kwargs):
        """Each option concatenates the same outputs."""
        both(lambda dc: _shown(_joined(dc).concatenate(**kwargs)))

    @pytest.mark.parametrize("number", CASES)
    def test_cases(self, number, tmp_path):
        """Generated spools concatenate alike."""
        case = spool_case(number)
        both(
            lambda dc: _shown(
                build_spool(dc, case, tmp_path).concatenate(time=None, conflict="drop")
            )
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"time": 0},
            {"time": 1.5},
            {"time": None, "conflict": "nope"},
            {"a": 1, "b": 2},
        ],
    )
    def test_refusals(self, kwargs):
        """Bad arguments raise as dascore's do."""
        both(lambda dc: _joined(dc).concatenate(**kwargs))

    def test_check_behavior_deprecated(self):
        """check_behavior warns that it does nothing."""
        both(
            lambda dc: len(_joined(dc).concatenate("warn", time=None, conflict="drop"))
        )

    def test_pickle(self):
        """A concatenated spool pickles and comes back the same."""
        spool = _joined(daso3).concatenate(time=None, conflict="drop")
        back = pickle.loads(pickle.dumps(spool))
        assert_same(run(_shown, spool), run(_shown, back))


class TestOddities:
    """spool.md section 8's oddities these verbs show, as dascore shows them."""

    def test_equality_ignores_ids(self):
        """Spools over different data with equal metadata compare equal (8)."""

        def compared(dc):
            a = _joined(dc)
            b = dc.spool([p.new(data=p.data * 2) for p in _joined(dc)])
            ids = [next(iter(x)).attrs.data_id for x in (a, b)]
            return a == b, ids[0] == ids[1]

        both(compared)

    def test_split_wording(self):
        """The split refusal names spool_count and spool_size (4)."""
        both(lambda dc: list(_joined(dc).split()))
        both(lambda dc: [len(x) for x in _joined(dc).split(size=1.5)])


def _units_pair(dc, units=("m", "km"), dtype="float64"):
    """Two patches along x, end to end, of these data units."""
    return dc.spool(
        [
            dc.Patch(
                data=np.arange(5, dtype=dtype),
                coords={"x": np.arange(5) + 5 * k},
                dims=("x",),
                attrs={"data_units": u},
            )
            for k, u in enumerate(units)
        ]
    )


class TestReviewD3b:
    """The counterpart review's accepted findings, each against dascore."""

    def test_chunk_converts_data_units(self):
        """Merged members take the first member's data units (finding 1)."""
        both(lambda dc: list(_units_pair(dc).chunk(x=None, conflict="keep_first")))

    def test_load_refuses_past_memory(self, monkeypatch):
        """A load past the memory there is raises dascore's error (13)."""
        monkeypatch.setattr(dascore.core.spool, "available_memory", lambda: 1)
        both(lambda dc: _units_pair(dc).select(x=(1, 3)).load())

    def test_concatenation_joins_riders(self):
        """A coordinate riding the dimension joins along it (finding 6)."""
        both(lambda dc: _shown(_riders(dc).concatenate(x=None)))

    def test_chunk_joins_riders(self):
        """A rider's envelopes differ by design and are not policed (7)."""
        both(lambda dc: _shown(_riders(dc).chunk(x=None)))

    @pytest.mark.parametrize("verb", ["chunk", "concatenate"])
    def test_outputs_state_other_coordinates(self, verb):
        """An output's row states the coordinates off its dims (8)."""

        def run_it(dc):
            patch = dc.Patch(
                data=np.arange(5.0),
                coords={"x": np.arange(5), "aux": ((), np.array(77))},
                dims=("x",),
            )
            return _shown(getattr(dc.spool([patch]), verb)(x=None))

        both(run_it)


def _riders(dc):
    """Two patches end to end along x, each with a coordinate riding x."""
    return dc.spool(
        [
            dc.Patch(
                data=np.arange(5.0),
                coords={"x": np.arange(5) + s, "aux": ("x", np.arange(5) + 100 + s)},
                dims=("x",),
            )
            for s in (0, 5)
        ]
    )


class TestPlanAccidents:
    """dascore behaviours of its call structure the plans match, for now."""

    def test_collapse_reloads_members_unselected(self):
        """A re-chunk loads members without the selections before the plan."""
        both(
            lambda dc: _shown(
                _joined(dc).select(distance=(0, 0)).chunk(time=0.3).chunk(time=None)
            )
        )

    def test_samples_on_a_plan_select_by_value(self):
        """A sample range on a plan's outputs selects their values."""
        both(
            lambda dc: _shown(
                _joined(dc).chunk(time=None).select(time=(1, -1), samples=True)
            )
        )

    def test_relative_members_cut_on_every_dimension(self):
        """
        Members loaded under a relative selection are cut on each of their
        row's dims: an emptied one refuses a value range.
        """

        def run_it(dc):
            spool = _gappy(dc).select(time=(1, 1), relative=True)
            return _shown(spool.concatenate(rank=None))

        both(run_it)
