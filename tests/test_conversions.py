"""
The engine's first K5 steps: derivatives, tapers and rolls along an axis
strided in memory, run a row at a time; the strain rate of velocity; and
the products and sums that convert units. Each gives what dascore's numpy
kernel gives, bit for bit, float32 and float64, on every view, with the
dtype numpy's promotion gives; chained, they run in one engine call.
"""

import dascore
import numpy as np
import pytest
from dascore.proc.units import ConvertUnits

import dasrust
from test_kernels import VIEWS, computed
from test_steps import matches


def velocity(dc, dtype, rows=9, length=50, step=2.5, clock=False):
    """A patch of velocity, distance by time, distance evenly spaced."""
    rng = np.random.default_rng(rows + length)
    data = (rng.standard_normal((rows, length)) * 100 + 3).astype(dtype)
    time = np.arange(length) * 0.01
    if clock:
        time = np.datetime64("2020-01-01", "ns") + np.arange(length) * np.timedelta64(
            10, "ms"
        )
    coords = {"distance": np.arange(rows) * step, "time": time}
    attrs = {"data_type": "velocity", "data_units": "m/s", "gauge_length": 10.0}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"), attrs=attrs)


ROWS = {
    "differentiate": lambda p: p.differentiate("distance"),
    "differentiate_step": lambda p: p.differentiate("distance", step=2),
    "strain_rate": lambda p: p.velocity_to_strain_rate(),
    "strain_rate_4": lambda p: p.velocity_to_strain_rate(step_multiple=4),
    # samples a gauge apart, over its length: float64, as the step is
    "edgeless": lambda p: p.velocity_to_strain_rate_edgeless(),
    "edgeless_3": lambda p: p.velocity_to_strain_rate_edgeless(step_multiple=3),
}
# a taper and a roll run in the engine only inside a chain; a roll along
# any axis but the last is numpy's even there (it tied or lost to it)
CHAINED = {
    "taper": lambda p: p.taper(distance=0.2),
    "roll": lambda p: p.roll(distance=3, samples=True),
}
UNITS = {
    "convert_units": lambda p: p.convert_units("mm/s"),
    "convert_kelvin": lambda p: p.update_attrs(data_units="degC").convert_units("K"),
    "simplify_units": lambda p: p.update_attrs(data_units="mm/s").simplify_units(),
    "radians_to_strain": lambda p: p.update_attrs(data_units="rad").radians_to_strain(),
    # a float64 scalar widens float32 data to float64, as numpy's
    "radians_to_strain_wide": lambda p: p.update_attrs(
        data_units="rad"
    ).radians_to_strain(wave_length=np.float64(1550e-9)),
}


class TestRows:
    """Along distance, a row at a time, as numpy's whole-array slices."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("clock", [False, True])
    @pytest.mark.parametrize("name", ROWS)
    def test_matches(self, name, clock, dtype, view):
        """The result dascore gives on every view, run by the engine."""
        shape = VIEWS[view]
        theirs = shape(velocity(dascore, dtype, clock=clock))
        ours = shape(velocity(dasrust, dtype, clock=clock))
        # transposed, distance lies end to end: the lane kernels run it
        matches(ROWS[name], theirs, ours)

    @pytest.mark.parametrize("name", [*ROWS, *CHAINED])
    def test_three_axes(self, name, tmp_path):
        """A middle axis strided in memory, on a file's unread patch."""
        patch = velocity(dasrust, "float64", rows=12).append_dims(shot=3)
        patch = patch.transpose("shot", "distance", "time")
        patch = patch.new(data=np.random.default_rng(3).standard_normal(patch.shape))
        patch.io.write(tmp_path / "three.h5", "dasdae")
        call = {**ROWS, **CHAINED}[name]
        before = dasrust._engine.kernel_counts()["computed"]
        got = np.asarray(call(dasrust.spool(tmp_path / "three.h5")[0]).data)
        ran = name != "roll"
        assert dasrust._engine.kernel_counts()["computed"] == before + ran
        expected = call(dascore.spool(tmp_path / "three.h5")[0]).data
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("name", ["strain_rate", "edgeless"])
    def test_nan_is_numpys(self, name):
        """A lane holding NaN runs numpy's kernel, which keeps quiet of it."""
        patch = velocity(dascore, "float64")
        data = patch.data.copy()
        data[3, 4] = np.nan
        ours = velocity(dasrust, "float64").new(data=data)
        got, ran = computed(ROWS[name], ours)
        assert not ran
        np.testing.assert_array_equal(got, ROWS[name](patch.new(data=data)).data)

    def test_short_runs_are_numpys(self):
        """Runs of fewer than three rows raise numpy's error."""
        call = ROWS["strain_rate_4"]
        with pytest.raises(Exception) as theirs:
            call(velocity(dascore, "float64", rows=5))
        with pytest.raises(type(theirs.value)):
            computed(call, velocity(dasrust, "float64", rows=5))


class TestUnits:
    """Products and sums with scalars, in numpy's precision and order."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", UNITS)
    def test_matches(self, name, dtype, view):
        """The values and dtype dascore gives, float64 where a scalar widens them."""
        shape = VIEWS[view]
        theirs, ours = shape(velocity(dascore, dtype)), shape(velocity(dasrust, dtype))
        # one product runs in the engine only inside a chain
        matches(UNITS[name], theirs, ours, run=name != "simplify_units")

    def test_nothing_to_convert(self):
        """A conversion that changes nothing hands the data back unread."""
        ours = velocity(dasrust, "float64").set_backend("dasrust")
        assert ours.convert_units("m/s").data is ours.data
        assert ours.update_attrs(data_units="m").simplify_units().data is ours.data

    def test_overflow_is_numpys(self):
        """A product past the float runs numpy's kernel, which warns of it."""
        patch = velocity(dascore, "float32")
        data = patch.data.copy()
        data[0, 0] = 3e38
        ours = velocity(dasrust, "float32").new(data=data)
        call = UNITS["convert_units"]
        with pytest.warns(RuntimeWarning):
            got, ran = computed(call, ours)
        assert not ran and np.isinf(got[0, 0])


@pytest.fixture(scope="module")
def velocity_file(tmp_path_factory):
    """A DASDAE file of velocity, written by dasrust."""
    out = tmp_path_factory.mktemp("conversions") / "velocity.h5"
    # large enough to be cut into jobs
    patch = velocity(dasrust, "float32", rows=200, length=6000)
    patch.io.write(out, "dasdae")
    return out


def conversion(patch):
    """A raw record's head: strain rate, units, the rows tapered, the samples
    rolled.
    """
    return (
        patch.velocity_to_strain_rate(step_multiple=4)
        .convert_units("mm/s")
        .simplify_units()
        .taper(distance=0.1)
        .roll(time=2, samples=True)
        .detrend("time", type="constant")
        .mean("time")
    )


class TestChained:
    """The conversions chain on a file's unread patch, in one run."""

    def test_one_run(self, velocity_file):
        """Seven steps, five of K5's among them, computed in one engine call."""
        lazy = dasrust.spool(velocity_file)[0]
        before = dasrust._engine.kernel_counts()
        out = conversion(lazy)
        values = np.asarray(out.data)
        after = dasrust._engine.kernel_counts()
        done = {
            k: after[k] - before[k] for k in ("runs", "computed", "bridged", "jobs")
        }
        assert (done["runs"], done["computed"], done["bridged"]) == (1, 7, 0)
        assert done["jobs"] > 1
        expected = conversion(dascore.spool(velocity_file)[0]).data
        assert values.dtype == expected.dtype
        np.testing.assert_array_equal(values, expected)

    def test_a_widening_term_in_jobs(self, velocity_file):
        """A float64 scalar makes float32 slabs float64, in jobs, as numpy's."""
        # no public call at the pin hands numpy one (pydantic and the attrs
        # make Python floats), so the kernel is given the plan directly
        kernel = ConvertUnits.kernel_for("dasrust", "dasrust")
        data = dasrust.spool(velocity_file)[0]._data
        plan = {"mult1": np.float64(0.1), "add": 2.0, "mult2": np.float64(3.0)}
        before = dasrust._engine.kernel_counts()
        out = kernel(ConvertUnits(data_units="mm/s"), data, **plan)
        values = np.asarray(out)
        after = dasrust._engine.kernel_counts()
        assert after["runs"] - before["runs"] == 1 and after["jobs"] > before["jobs"]
        raw = np.asarray(dasrust.spool(velocity_file).set_backend(None)[0].data)
        expected = (raw * plan["mult1"] + plan["add"]) * plan["mult2"]
        assert values.dtype == expected.dtype == np.float64
        np.testing.assert_array_equal(values, expected)
