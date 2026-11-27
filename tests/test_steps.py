"""
The engine's steps for the rest of the gate subset: derivatives, integrals,
decimation, tapers, rolls, magnitudes, fills, `where` and a correlation's
lags centred (`correlate_shift`). Each gives
what dascore's numpy kernel gives, bit for bit, on every view, float32 and
float64, or raises what it raises. A datetime time hands numpy its step as
a float64 scalar, which widens float32 arithmetic; a float time hands it a
Python float, which does not. Chained, in `test_chains.py`.
"""

import dascore
import numpy as np
import pytest

import daso3
from test_filters import outcome
from test_kernels import VIEWS, computed

CALCULUS = {
    "differentiate": lambda p: p.differentiate("time"),
    "differentiate_distance": lambda p: p.differentiate("distance"),
    "differentiate_step": lambda p: p.differentiate("time", step=3),
    "integrate": lambda p: p.integrate("time"),
    "integrate_distance": lambda p: p.integrate("distance"),
    "definite": lambda p: p.integrate("time", definite=True),
    "definite_distance": lambda p: p.integrate("distance", definite=True),
}
STEPS = {
    **CALCULUS,
    "decimate": lambda p: p.decimate(time=2),
    "decimate_5": lambda p: p.decimate(time=5),
    "decimate_unfiltered": lambda p: p.decimate(time=3, filter_type=None),
    "decimate_distance": lambda p: p.decimate(distance=2, filter_type=None),
    "taper": lambda p: p.taper(time=0.1),
    "taper_start": lambda p: p.taper(time=(0.2, None), window_type="triang"),
    "taper_distance": lambda p: p.taper(distance=0.3),
    "roll": lambda p: p.roll(time=5, samples=True),
    "roll_distance": lambda p: p.roll(distance=-9, samples=True),
    "abs": lambda p: p.abs(),
    "where": lambda p: p.where(p > 0),
    "where_zero": lambda p: p.where(p > 3, other=0),
    "where_patch": lambda p: p.where(p > 0, other=p * 2),
    "correlate_shift": lambda p: p.correlate_shift("time"),
    "correlate_shift_distance": lambda p: p.correlate_shift("distance"),
    "correlate_shift_unweighted": lambda p: p.correlate_shift("time", False),
}
# The steps that only copy or scale samples, which numpy runs as quickly on
# values already made: the engine runs them only inside a chain.
CHAIN_ONLY = {n for n in STEPS if n.startswith(("taper", "roll", "abs"))}
CHAIN_ONLY |= {"decimate_unfiltered", "decimate_distance"}
CHAIN_ONLY |= {"correlate_shift_unweighted"}
# The steps the engine runs only along lanes that lie end to end in memory;
# derivatives, tapers and rolls run a row at a time along any other.
CONTIGUOUS = {n for n in STEPS if n.startswith("definite")}
# The steps whose numpy kernels have NaN rules of their own (a skipping
# integral, warnings), which the engine leaves to them; it runs the others.
NUMPYS_NAN = {*CALCULUS, "decimate", "decimate_5", *(n for n in STEPS if "taper" in n)}
NUMPYS_NAN |= {"correlate_shift", "correlate_shift_distance"}
LENGTHS = [3, 40, 1001]


def sampled(dc, length, dtype, clock=False, seed=0, time_first=False):
    """
    A patch of random samples, its time in float seconds or a datetime;
    distance by time, or time by distance, in C order either way.
    """
    rng = np.random.default_rng(seed + length)
    data = (rng.standard_normal((7, length)) * 100 + 3).astype(dtype)
    time = np.arange(length) * 0.01
    if clock:
        time = np.datetime64("2020-01-01", "ns") + np.arange(length) * np.timedelta64(
            10, "ms"
        )
    coords = {"distance": np.arange(7.0) * 2.5, "time": time}
    dims = ("distance", "time")
    if time_first:
        data, dims = np.ascontiguousarray(data.T), dims[::-1]
    return dc.Patch(data=data, coords=coords, dims=dims)


def lies(name, view="whole"):
    """Whether a step's lanes lie end to end in memory in a view."""
    return name.endswith("_distance") == (view == "time_first")


def runs(name, view):
    """Whether the engine runs a step on values already made in a view."""
    return name not in CHAIN_ONLY and (name not in CONTIGUOUS or lies(name, view))


def matches(call, theirs, ours, run=True):
    """`call` gave dascore's result, or raised its error; the engine ran it."""
    expected = outcome(call, theirs)
    if isinstance(expected, type):
        with pytest.raises(expected):
            computed(call, ours)
        return
    got, ran = computed(call, ours)
    assert ran == run
    assert got.dtype == expected.dtype and got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)
    assert np.signbit(got).tolist() == np.signbit(expected).tolist()


class TestSteps:
    """Each step is dascore's, sample for sample."""

    @pytest.mark.parametrize("view", [*VIEWS, "time_first"])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("length", LENGTHS)
    @pytest.mark.parametrize("name", STEPS)
    def test_matches(self, name, length, dtype, view):
        """The result dascore gives on every view, or the error it raises."""
        shape = VIEWS.get(view, lambda p: p)
        first = view == "time_first"
        theirs = shape(sampled(dascore, length, dtype, time_first=first))
        ours = shape(sampled(daso3, length, dtype, time_first=first))
        matches(STEPS[name], theirs, ours, runs(name, view))

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", CALCULUS)
    def test_float64_step(self, name, dtype, view):
        """A datetime's step widens float32 arithmetic as numpy's does."""
        shape = VIEWS[view]
        theirs = shape(sampled(dascore, 300, dtype, clock=True))
        ours = shape(sampled(daso3, 300, dtype, clock=True))
        matches(CALCULUS[name], theirs, ours, runs(name, view))

    @pytest.mark.parametrize("name", STEPS)
    def test_nan(self, name):
        """Data holding NaN run in the engine where numpy keeps quiet of them."""
        patch = sampled(dascore, 300, "float64")
        data = patch.data.copy()
        data[2, 7] = np.nan
        data[4, 9] = np.inf
        ours = daso3.Patch(data=data, coords=patch.coords, dims=patch.dims)
        expected = STEPS[name](patch.new(data=data)).data
        got, ran = computed(STEPS[name], ours)
        assert ran == (runs(name, "whole") and name not in NUMPYS_NAN)
        np.testing.assert_array_equal(got, expected)

    def test_integers_are_numpys(self):
        """Integer data, which the kernels promote, run dascore's kernel."""
        patch = sampled(dascore, 40, "int32")
        call = STEPS["differentiate"]
        got, ran = computed(call, sampled(daso3, 40, "int32"))
        assert not ran
        np.testing.assert_array_equal(got, call(patch).data)

    def test_fir_is_scipys(self):
        """A decimation's FIR filter runs scipy's polyphase filter."""
        patch = sampled(dascore, 300, "float64")

        def call(p):
            return p.decimate(time=2, filter_type="fir")

        got, ran = computed(call, sampled(daso3, 300, "float64"))
        assert not ran
        np.testing.assert_array_equal(got, call(patch).data)


class TestCorrelateShift:
    """Lags the engine would not divide as numpy does are numpy's."""

    @pytest.mark.parametrize("name", ["correlate_shift", "correlate_shift_distance"])
    def test_overflow_is_numpys(self, name):
        """A quotient past the float, a lane or a row at a time, is numpy's,
        with its warning.
        """
        patch = sampled(dascore, 40, "float32")
        data = patch.data.copy()
        data[3, 5] = 3e38
        # steps under one along both axes
        coords = {
            "distance": np.arange(7) * 0.01,
            "time": patch.coords.get_array("time"),
        }
        patch = patch.new(data=data, coords=coords)
        ours = daso3.Patch(data=data, coords=coords, dims=patch.dims)
        with pytest.warns(RuntimeWarning, match="overflow"):
            got, ran = computed(STEPS[name], ours)
        assert not ran
        with pytest.warns(RuntimeWarning, match="overflow"):
            expected = STEPS[name](patch).data
        np.testing.assert_array_equal(got, expected)

    def test_unweighted_along_distance_is_numpys(self, tmp_path):
        """Without the division, along any axis but the last, numpy's roll,
        chained or not.
        """
        path = tmp_path / "steps.h5"
        sampled(daso3, 40, "float64").io.write(path, "dasdae")

        def call(p):
            return p.correlate_shift("distance", undo_weighting=False)

        before = daso3._engine.kernel_counts()
        got = np.asarray(call(daso3.spool(path)[0]).data)
        after = daso3._engine.kernel_counts()
        assert after["bridged"] - before["bridged"] == 1
        assert after["computed"] == before["computed"]
        np.testing.assert_array_equal(got, call(dascore.read(path)[0]).data)

    @pytest.mark.parametrize(
        "call",
        [
            lambda p: p.correlate_shift("time").roll(lag_time=1, samples=True),
            lambda p: p.differentiate("time").roll(time=1, samples=True),
        ],
        ids=["correlate_shift", "differentiate"],
    )
    def test_overflow_before_a_roll_is_numpys(self, call, tmp_path):
        """A roll after a step that overflowed checks nothing itself: the
        chain hands the overflow to numpy, with its warning.
        """
        patch = sampled(daso3, 40, "float32")
        data = patch.data.copy()
        data[3, 5] = 3e38
        coords = {"distance": patch.coords.get_array("distance")}
        coords["time"] = np.arange(40) * 1e-3
        path = tmp_path / "steps.h5"
        daso3.Patch(data=data, coords=coords, dims=patch.dims).io.write(path, "dasdae")
        with pytest.warns(RuntimeWarning, match="overflow"):
            got = np.asarray(call(daso3.spool(path)[0]).data)
        with pytest.warns(RuntimeWarning, match="overflow"):
            expected = call(dascore.read(path)[0]).data
        np.testing.assert_array_equal(got, expected)

    def test_integers_are_numpys(self):
        """Integer data, which numpy makes float64, run dascore's kernel."""
        call = STEPS["correlate_shift"]
        got, ran = computed(call, sampled(daso3, 40, "int32"))
        assert not ran
        np.testing.assert_array_equal(got, call(sampled(dascore, 40, "int32")).data)


class TestFill:
    """`fillna` replaces what numpy finds, and hands back a patch with none."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("inf", [True, False])
    @pytest.mark.parametrize("value", [0, 1.5, -0.0])
    def test_matches(self, value, inf, dtype, view):
        """NaN, and infinities where asked, replaced as numpy replaces them."""
        shape = VIEWS[view]
        patch = sampled(dascore, 40, dtype)
        data = patch.data.copy()
        data[1, 3], data[2, 5], data[6, 39] = np.nan, np.inf, -np.inf
        theirs = shape(patch.new(data=data))
        ours = shape(daso3.Patch(data=data, coords=patch.coords, dims=patch.dims))
        matches(lambda p: p.fillna(value, include_inf=inf), theirs, ours)

    def test_nothing_to_fill(self):
        """With nothing to fill, the patch comes back as it was, as dascore's."""
        ours = sampled(daso3, 40, "float64").set_backend("daso3")
        assert ours.fillna(0) is ours
        assert sampled(dascore, 40, "float64").fillna(0).data is not None

    def test_overflowing_value_is_numpys(self):
        """A value float32 cannot hold is cast by numpy, with its warning."""
        patch = sampled(dascore, 40, "float32")
        data = patch.data.copy()
        data[0, 0] = np.nan
        ours = daso3.Patch(data=data, coords=patch.coords, dims=patch.dims)
        with pytest.warns(RuntimeWarning):
            got, ran = computed(lambda p: p.fillna(1e300), ours)
        assert not ran and np.isinf(got[0, 0])


class TestWhere:
    """`where` with a condition the engine cannot take as it is runs numpy's."""

    def test_unaligned_is_numpys(self):
        """A condition patch of other coordinates is aligned by dascore."""
        patch = sampled(daso3, 40, "float64")
        cond = patch.select(time=(0, 20), samples=True) > 0
        got, ran = computed(lambda p: p.where(cond), patch)
        assert not ran
        theirs = sampled(dascore, 40, "float64")
        expected = theirs.where(theirs.select(time=(0, 20), samples=True) > 0)
        np.testing.assert_array_equal(got, expected.data)


class TestChained:
    """Each step chained on a file's unread patch: one run, dascore's values."""

    @pytest.fixture(scope="class")
    def files(self, tmp_path_factory):
        """A DASDAE file of each length and dtype, made when first asked for."""
        made = {}
        folder = tmp_path_factory.mktemp("steps")

        def path(length, dtype):
            key = (length, dtype)
            if key not in made:
                made[key] = folder / f"{length}_{dtype}.h5"
                sampled(daso3, length, dtype).io.write(made[key], "dasdae")
            return made[key]

        return path

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("length", LENGTHS[1:])
    @pytest.mark.parametrize("name", STEPS)
    def test_matches(self, name, length, dtype, files):
        """Chained, every step runs in the engine but those across lanes."""
        call, path = STEPS[name], files(length, dtype)
        expected = outcome(call, dascore.read(path)[0])
        before = daso3._engine.kernel_counts()
        got = outcome(call, daso3.spool(path)[0])
        after = daso3._engine.kernel_counts()
        if isinstance(expected, type):
            assert got is expected
            return
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)
        ran = name not in CONTIGUOUS or lies(name)
        assert (after["computed"] > before["computed"]) == ran
        assert after["runs"] - before["runs"] == 1
