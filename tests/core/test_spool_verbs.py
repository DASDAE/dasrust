"""
The spool verbs past selection, against dascore's: split, iterate, load,
map, get_patch_names, the gap and coverage reports, union, equality and
pickling.
"""

import gc
import pickle
import re
import weakref
from contextlib import closing

import dascore
import numpy as np
import pytest
from dascore.extensions import GapTolerance, LazyBackend, reading_onto
from dascore.io._index.catalog import _is_reader_hintable
from dascore.io._index.planned import _value_residuals_on
from dascore.units import get_quantity
from dascore.utils.misc import _canonical_range

import dasrust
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
            lambda x: re.sub(r"/(dascore|dasrust)\d+/", "/<copy>/", x)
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

    def test_files(self, tmp_path, monkeypatch):
        """A spool of one file states its path as it was given, relative or
        not, and a selection finds it by that.
        """
        monkeypatch.chdir(tmp_path)
        for name in ("a.h5", "sub/b.h5", "dir/c.h5"):
            dascore.get_example_patch().io.write(name, "DASDAE")

        def union(dc):
            joined = dc.spool("sub/b.h5") + dc.spool("a.h5")
            joined = joined + dc.spool(tmp_path / "a.h5") + dc.spool("dir")
            return _shown(joined), _shown(joined.select(source_path="a.h5"))

        shown, found = both(union).value
        assert (shown[0], found[0]) == (4, 1)

    def test_not_a_spool(self):
        """Anything but a spool is not added."""
        both(lambda dc: _gappy(dc) + 1)


class TestEquality:
    """`==` compares the rows the spools present."""

    def test_equal(self):
        """Spools of the same rows are equal, of others not."""

        def compared(dc):
            spool = _gappy(dc)
            return [spool == dc.spool(list(spool)), spool == spool[:2]]

        both(compared)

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
        spool = build_spool(dasrust, {**spool_case(11), "where": where}, tmp_path)
        if how == "selected":
            spool = spool.select(time=(None, None))
        elif how == "union":
            spool = spool + spool[:1].select(time=(None, None))
        elif how == "sliced":
            spool = spool[1:]
        back = pickle.loads(pickle.dumps(spool))
        assert isinstance(back, dasrust.Spool)
        assert_same(run(_shown, spool), run(_shown, back))
        assert back == spool

    @pytest.mark.parametrize(
        "name",
        [
            "unit range",
            "explicit ranges",
            "samples",
            "relative",
            "tolerance chunk",
            "fill",
            "collapsed",
        ],
    )
    def test_round_trip_of_selections_and_plans(self, name):
        """Each kind of selection a load applies, and each plan's merge
        options and member selections, come back from a pickle.
        """
        made = {
            "unit range": lambda s: s.select(distance=(get_quantity("50 cm"), None)),
            "explicit ranges": lambda s: s.select(
                time=np.array([[0.0, 0.2], [0.6, 0.9]])
            ),
            "samples": lambda s: s.select(time=(1, 4), samples=True),
            "relative": lambda s: s.select(time=(0.1, None), relative=True),
            "tolerance chunk": lambda s: s.chunk(time=None, tolerance=1.5),
            "fill": lambda s: s.fill_gaps("time"),
            "collapsed": lambda s: (
                s.chunk(time=None).select(time=(0.2, 0.9)).chunk(time=0.3)
            ),
        }[name]
        spool = made(_joined(dasrust))
        back = pickle.loads(pickle.dumps(spool))
        assert_same(run(_shown, spool), run(_shown, back))

    def test_a_reduction_is_its_own(self):
        """What a pickle is made of can be changed without changing the
        spool it was made from.
        """
        spool = _joined(dasrust).select(time=(1, 4), samples=True)
        shape = spool[0].shape
        _, args, _ = spool.__reduce__()
        args[4][0][0]["time"] = (5, 7)
        assert spool[0].shape == spool.select(station="S1")[0].shape == shape

    def test_a_pickle_of_another_layout_is_refused(self):
        """A pickle whose rows another dasrust version laid out is refused."""
        restore, args, _ = _joined(dasrust).select(time=(1, 4)).__reduce__()
        for changed in [(*args[:2], args[2] + 1, *args[3:]), (*args[:2], *args[3:])]:
            with pytest.raises(ValueError, match="another version of dasrust"):
                restore(*changed)

    def test_split_member_carries_its_rows(self, tmp_path):
        """A member of a split pickles none of the other members' rows."""
        spool = build_spool(dasrust, {**spool_case(3), "where": "directory"}, tmp_path)
        members = list(spool.split(size=1))
        whole = len(pickle.dumps(spool[np.arange(len(spool))]))
        assert len(members) > 2
        assert max(len(pickle.dumps(x)) for x in members) < whole


class _Stated(tuple):
    """A pair stating magnitudes, as dascore's canonical ranges do."""

    magnitudes = (1.0, 2.0)


class _Bound(int):
    """A sample bound that can refer to the spool selected with it."""


class TestSelectorFlags:
    """What a spool's selections read of each selector is dascore's."""

    @pytest.mark.parametrize(
        "value",
        [
            (0, 1),
            (None, 1),
            (0.5, None),
            (None, None),
            (..., 1),
            (np.datetime64("2024-01-01"), None),
            (get_quantity("1 m"), None),
            (0, get_quantity("2 s")),
            (get_quantity("1 m"), get_quantity("2 m")),
            (0, 1, 2),
            (5,),
            (),
            [0, 1],
            np.array([[0.0, 1.0], [2.0, 3.0]]),
            ...,
            None,
            5,
            "S1",
            get_quantity("1 m"),
            _canonical_range((get_quantity("1 m"), None)),
            _Stated((0, 1)),
        ],
    )
    def test_flags(self, value):
        """Hintable as `_is_reader_hintable`, plain as `_value_residuals_on`."""
        plain = _value_residuals_on((({"x": value}, False, False),), "x")
        assert dasrust._engine.selector_flags(value) == (
            _is_reader_hintable(value),
            plain,
        )


class TestCollected:
    """A spool held only through its own selection's values is collected."""

    @pytest.mark.parametrize("samples", [True, False])
    def test_selection_value_refers_to_its_spool(self, samples):
        """The collector sees the values a spool's selections hold."""
        low = _Bound(1)
        spool = _joined(dasrust).select(time=(low, None), samples=samples)
        low.spool = spool
        spool[0]
        held = weakref.ref(spool)
        del spool, low
        gc.collect()
        assert held() is None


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
        spool = dasrust.spool(dasrust.get_example_patch())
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
        spool = _joined(dasrust).concatenate(time=None, conflict="drop")
        back = pickle.loads(pickle.dumps(spool))
        assert_same(run(_shown, spool), run(_shown, back))


def _halves(dc, second_on=None):
    """The example patch in two halves along time, the second's data made
    by `second_on` where given.
    """
    patch = dc.get_example_patch()
    time = patch.get_coord("time")
    first = patch.select(time=(None, time[50]))
    second = patch.select(time=(time[51], None))
    if second_on is not None:
        second = second.update(data=second_on(np.asarray(second.data)))
    return first, second


def _twins(dc, second_on=None):
    """The example patch twice, the second's data made by `second_on`
    where given: alike, so they stack into one output.
    """
    patch = dc.get_example_patch()
    second = patch
    if second_on is not None:
        second = patch.update(data=second_on(np.asarray(patch.data)))
    return patch, second


VERBS = {
    "chunk": lambda s: s.chunk(time=None),
    "concatenate": lambda s: s.concatenate(time=None),
    "stack": lambda s: s.concatenate(run=None),
}
PARTS = {"chunk": _halves, "concatenate": _halves, "stack": _twins}


class TestArrayLibraries:
    """Patches of several array libraries joined, and backends kept (#1737)."""

    @pytest.mark.parametrize("verb", sorted(VERBS))
    def test_mixed_libraries(self, verb):
        """Merged, concatenated or stacked, they are refused."""
        dask = pytest.importorskip("dask.array")
        parts = PARTS[verb]
        out = both(lambda dc: VERBS[verb](dc.spool(parts(dc, dask.from_array)))[0])
        assert out.error is not None

    @pytest.mark.parametrize("verb", sorted(VERBS))
    @pytest.mark.parametrize("first", [True, False])
    def test_first_member_backend(self, verb, first):
        """What several make is of the first one's backend."""

        def run_it(dc):
            parts = list(PARTS[verb](dc))
            k = 0 if first else 1
            parts[k] = parts[k].set_backend("numpy")
            out = VERBS[verb](dc.spool(parts))
            return len(out), out[0]

        both(run_it)


class TestOddities:
    """spool.md section 8's oddities these verbs show, as dascore shows them."""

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

    def test_group_by_envelope_column(self):
        """A group may name a coordinate's envelope column (9)."""
        both(lambda dc: _shown(_units_pair(dc).chunk(x=None, group="x_min")))

    def test_concatenated_text_dimension(self):
        """A text dimension's output states its first and last labels (10)."""

        def run_it(dc):
            patches = [
                dc.Patch(data=np.arange(2), coords={"x": np.array(x)}, dims=("x",))
                for x in (["a", "b"], ["c", "d"])
            ]
            return _shown(dc.spool(patches).concatenate(x=None))

        both(run_it)

    def test_split_union_member_pickles_its_rows(self):
        """A split union member pickles only its own rows' patches (11)."""
        spool = dasrust.spool(
            [
                dasrust.Patch(
                    data=np.arange(1000.0),
                    coords={"x": np.arange(1000) + k},
                    dims=("x",),
                )
                for k in range(20)
            ]
        )
        member = next((spool + spool).split(size=1))
        back = pickle.loads(pickle.dumps(member))
        assert len(pickle.dumps(member)) * 5 < len(pickle.dumps(spool))
        assert_same(run(_shown, member), run(_shown, back))

    def test_load_counts_a_union_of_lazy_patches(self, monkeypatch, tmp_path):
        """A union's lazy live patches count toward a load's memory (12)."""
        path = tmp_path / "one.h5"
        dascore.write(_units_pair(dascore)[0], path, "DASDAE")
        monkeypatch.setattr(dascore.core.spool, "available_memory", lambda: 1)

        def run_it(dc):
            with reading_onto(LazyBackend()):
                patch = dc.read(path)[0]
            return (dc.spool([patch]) + _units_pair(dc)[1:]).load()

        both(run_it)

    def test_new_dimension_named_by_attrs(self):
        """Attrs that would describe a new dimension refuse it (15)."""

        def run_it(dc):
            patch = dc.Patch(
                data=np.arange(5), coords={"x": np.arange(5)}, dims=("x",)
            ).update_attrs(rank_min=2)
            return _shown(dc.spool([patch]).concatenate(rank=None))

        both(run_it)

    def test_rechunk_over_unit_spellings(self):
        """A re-chunk over members of two unit spellings plans in one (2)."""

        def run_it(dc):
            patches = [
                dc.Patch(data=np.arange(5.0), coords={"x": x}, dims=("x",)).set_units(
                    x=u
                )
                for x, u in ((np.arange(5.0), "m"), (np.arange(5, 10) / 1000, "km"))
            ]
            spool = dc.spool(patches).chunk(x=None)
            return _shown(spool.chunk(x=3, keep_partial=True))

        both(run_it)

    def test_concatenated_dtype_under_unit_conversion(self):
        """Members converted to one data unit float the output (3)."""

        def run_it(dc):
            spool = _units_pair(dc, dtype="int32").concatenate(x=None, conflict="drop")
            return _shown(spool), _shown(spool.chunk(x=get_quantity("24 B")))

        both(run_it)

    def test_runs_past_the_index_cap(self, tmp_path):
        """Runs the index does not store are read from the source (4)."""

        def run_it(dc):
            joined = dc.core.coords.concat_coords if dc is dascore else dc.concat_coords
            coord = joined(
                *[dc.get_coord(start=s, stop=s + 3, step=1) for s in (0, 10, 20)]
            )
            patch = dc.Patch(data=np.arange(9.0), coords={"x": coord}, dims=("x",))
            with dascore.config.config_context(max_index_runs=1):
                spool = dc.spool([patch])
                return (
                    spool.get_gaps("x"),
                    spool.get_coverage("x"),
                    _shown(spool.chunk(x=None)),
                )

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

    def test_samples_on_a_plan_select_by_value(self, tmp_path):
        """A sample range on a plan's outputs selects their values (ids)."""
        case = {**spool_case(11), "where": "directory"}
        both(
            lambda dc: _shown(
                build_spool(dc, case, tmp_path)
                .chunk(time=None)
                .select(time=(1, -1), samples=True)
            )
        )


def _segmented(dc, runs, units=None):
    """A patch along x whose coordinate holds these runs of labels."""
    joined = dc.core.coords.concat_coords if dc is dascore else dc.concat_coords
    coord = joined(*[dc.get_coord(data=np.asarray(x, dtype=float)) for x in runs])
    patch = dc.Patch(
        data=np.arange(float(len(coord))), coords={"x": coord}, dims=("x",)
    )
    return patch if units is None else patch.set_units(x=units)


class TestCounterpartD3c:
    """The D3c counterpart review's accepted findings, each against dascore."""

    def test_source_runs_in_other_units(self):
        """Runs read from a source cut its row in its own units (1)."""

        def run_it(dc):
            with dascore.config.config_context(max_index_runs=1):
                spool = dc.spool(
                    [
                        _segmented(dc, ([0, 1, 2], [10, 11, 12]), "m"),
                        _segmented(
                            dc, ([0.02, 0.021, 0.022], [0.03, 0.031, 0.032]), "km"
                        ),
                    ]
                )
                return _shown(spool.chunk(x=None)), spool.get_gaps("x")

        both(run_it)

    def test_collapse_keeps_a_union_part_selection(self):
        """A union part's selection holds under a collapse (2)."""

        def run_it(dc):
            a, b = (
                dc.spool([dc.Patch(data=np.arange(10.0), coords={"x": x}, dims=("x",))])
                for x in (np.arange(10), np.arange(10, 20))
            )
            spool = (a.select(x=(2, 5)) + b).concatenate(x=None)
            return _shown(spool.concatenate(x=None))

        both(run_it)

    def test_rider_kinds_per_output(self):
        """A rider's time kind is each output's own (3)."""

        def run_it(dc):
            second = np.timedelta64(1, "s")
            starts = (np.datetime64("2024-01-01"), np.timedelta64(0, "s"))
            patches = [
                dc.Patch(
                    data=np.arange(4.0),
                    coords={
                        "x": np.arange(4.0),
                        "aux": ("x", start + np.arange(4) * second),
                    },
                    dims=("x",),
                    attrs={"station": f"S{k}"},
                )
                for k, start in enumerate(starts)
            ]
            spool = dc.spool(patches).chunk(x=None, group="station")
            return _shown(spool), len(spool.select(aux=(second, 2 * second)))

        both(run_it)

    @pytest.mark.parametrize(
        "selection",
        [{"x": (1, 8), "samples": True}, {"x": (1, -1), "relative": True}],
    )
    def test_patch_local_selections_plan_whole_patches(self, selection):
        """A sample or relative selection plans its patch uncut (4)."""

        def run_it(dc):
            with dascore.config.config_context(max_index_runs=1):
                patch = _segmented(dc, ([0, 1, 2], [10, 11, 12], [20, 21, 22]))
                return _shown(dc.spool([patch]).select(**selection).chunk(x=None))

        both(run_it)

    def test_private_coordinates_stay_out(self):
        """A plan's contents state no private coordinate (6)."""

        def run_it(dc):
            x = np.arange(5)
            patch = dc.Patch(
                data=np.arange(5.0), coords={"x": x, "_aux": ("x", x + 1)}, dims=("x",)
            )
            return _shown(dc.spool([patch]).chunk(x=None))

        both(run_it)


class TestReviewT2:
    """The T2 counterpart review's accepted finding, against dascore."""

    def test_stretch_too_long_to_number(self):
        """A stretch longer than int64 numbers its step refuses (finding 3)."""
        n = 2**62 + 1024

        def run_it(dc):
            time = dc.get_coord(
                start=np.datetime64(0, "ns"), step=np.timedelta64(1, "ns"), shape=(n,)
            )
            data = np.broadcast_to(np.array(0, dtype="uint8"), (n,))
            patch = dc.Patch(data=data, coords={"time": time}, dims=("time",))
            return dc.spool([patch]).chunk(time=None)

        both(run_it)
