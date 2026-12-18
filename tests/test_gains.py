"""
The engine's K7 envelopes: `taper_range`, `line_mute`, `slope_mute` and
`pow_coord` multiply the data by gains dascore plans, each product numpy's
in float64 rounded to the data's float. Each gives dascore's result bit for
bit, float32 and float64, on every view; chained, in one engine call. On
values already made the engine runs only a float64 gain on float32 data
(numpy's float64 copy cast back); any other is numpy's there.
"""

import dascore
import numpy as np
import pytest

import dasrust
from test_filters import outcome
from test_kernels import VIEWS, computed
from test_steps import matches


def shot(dc, dtype, rows=40, length=300):
    """A shot record, distance by time, distance and time from zero."""
    rng = np.random.default_rng(rows + length)
    data = (rng.standard_normal((rows, length)) * 100 + 3).astype(dtype)
    coords = {"distance": np.arange(rows) * 5.0, "time": np.arange(length) * 0.01}
    attrs = {"data_units": "m/s"}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"), attrs=attrs)


GAINS = {
    "taper_range": lambda p: p.taper_range(time=(0.5, 2.5)),
    "taper_range_four": lambda p: p.taper_range(time=(0.2, 0.6, 1.5, 2.5)),
    "taper_range_invert": lambda p: p.taper_range(distance=(30, 150), invert=True),
    "taper_range_samples": lambda p: p.taper_range(
        time=((10, 20, 40, 60), (100, 120, 150, 200)), samples=True
    ),
    "line_mute": lambda p: p.line_mute(time=(0, 0.5)),
    "line_mute_kept": lambda p: p.line_mute(time=(0.2, -0.2), invert=True),
    "line_mute_smooth": lambda p: p.line_mute(time=(0.2, 0.8), smooth=0.05),
    "line_mute_lines": lambda p: p.line_mute(
        time=(0, [0, 1.5]), distance=(None, [0, 195]), smooth=0.02
    ),
    "slope_mute": lambda p: p.slope_mute(slopes=(100, 300)),
    "slope_mute_kept": lambda p: p.slope_mute(slopes=(100, 300), invert=True),
    "pow_coord": lambda p: p.pow_coord(time=2),
    "pow_coord_both": lambda p: p.pow_coord(time=1, distance=0.5),
    "pow_coord_absolute": lambda p: p.pow_coord(distance=1, relative=False),
}


class TestGains:
    """Each envelope's product is dascore's, sample for sample."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", GAINS)
    def test_matches(self, name, dtype, view):
        """The values, dtype and layout dascore gives, run by the engine."""
        shape, call = VIEWS[view], GAINS[name]
        theirs, ours = shape(shot(dascore, dtype)), shape(shot(dasrust, dtype))
        # pow_coord's curves are of the data's float
        widens = dtype == "float32" and not name.startswith("pow_coord")
        matches(call, theirs, ours, run=widens)
        expected = outcome(call, theirs)
        if not isinstance(expected, type):
            got = call(ours.set_backend("dasrust")).data
            assert np.asarray(got).strides == expected.strides

    @pytest.mark.parametrize("name", ["taper_range", "line_mute_lines"])
    def test_nan_is_numpys(self, name):
        """Data holding NaN run numpy's kernel, as numpy multiplies them."""
        data = shot(dascore, "float32").data.copy()
        data[3, 4] = np.nan
        expected = GAINS[name](shot(dascore, "float32").new(data=data)).data
        got, ran = computed(GAINS[name], shot(dasrust, "float32").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    def test_overflow_is_numpys(self, tmp_path):
        """A chained product past the float runs numpy's kernel, which warns of it."""
        data = shot(dascore, "float32").data.copy()
        data[0, -1] = 3e38
        shot(dasrust, "float32").new(data=data).io.write(tmp_path / "a.h5", "dasdae")
        call = GAINS["pow_coord"]
        before = dasrust._engine.kernel_counts()["reentries"]
        with pytest.warns(RuntimeWarning):
            got = np.asarray(call(dasrust.spool(tmp_path / "a.h5")[0]).data)
        assert dasrust._engine.kernel_counts()["reentries"] == before + 1
        assert np.isinf(got[0, -1])

    def test_integers_are_numpys(self):
        """Integer data, which dascore makes float64 first, run numpy's kernel."""
        data = np.arange(40 * 300).reshape(40, 300)
        call = GAINS["taper_range"]
        expected = call(shot(dascore, "float64").new(data=data)).data
        got, ran = computed(call, shot(dasrust, "float64").new(data=data))
        assert not ran and got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)


@pytest.fixture(scope="module")
def shot_file(tmp_path_factory):
    """A DASDAE file of a shot record, large enough to be cut into jobs."""
    out = tmp_path_factory.mktemp("gains") / "shot.h5"
    shot(dasrust, "float32", rows=200, length=6000).io.write(out, "dasdae")
    return out


def muted(patch):
    """A shot's head: mutes, a taper of a range, a gain, then the trend out."""
    return (
        patch.taper_range(time=(1, 5, 50, 55))
        .pow_coord(time=1)
        .slope_mute(slopes=(100, 300), smooth=0.02)
        .detrend("time", type="constant")
        .mean("time")
    )


class TestChained:
    """The envelopes chain on a file's unread patch, in one run."""

    def test_one_run(self, shot_file):
        """Five steps in one run: the gains along time in jobs, the mute after."""
        lazy = dasrust.spool(shot_file)[0]
        before = dasrust._engine.kernel_counts()
        values = np.asarray(muted(lazy).data)
        after = dasrust._engine.kernel_counts()
        done = {k: after[k] - before[k] for k in ("runs", "computed", "bridged")}
        assert done == {"runs": 1, "computed": 5, "bridged": 0}
        assert after["jobs"] > before["jobs"]
        expected = muted(dascore.spool(shot_file)[0]).data
        assert values.dtype == expected.dtype
        np.testing.assert_array_equal(values, expected)

    def test_a_gain_along_the_cut(self, shot_file):
        """A gain along distance and one along time, the jobs cut along neither."""

        def call(patch):
            return (
                patch.taper_range(distance=(100, 800))
                .taper_range(time=(1, 55))
                .mean("distance")
            )

        before = dasrust._engine.kernel_counts()
        values = np.asarray(call(dasrust.spool(shot_file)[0]).data)
        after = dasrust._engine.kernel_counts()
        assert (
            after["runs"] - before["runs"],
            after["computed"] - before["computed"],
        ) == (1, 3)
        np.testing.assert_array_equal(values, call(dascore.spool(shot_file)[0]).data)

    def test_pow_coord_along_distance_is_numpys(self, shot_file):
        """A curve along distance alone ties with the chain split at it, so it
        is numpy's: the chain runs twice, the curve bridged between.
        """

        def call(patch):
            demeaned = patch.detrend("time", type="constant")
            return demeaned.pow_coord(distance=1).mean("distance")

        before = dasrust._engine.kernel_counts()
        values = np.asarray(call(dasrust.spool(shot_file)[0]).data)
        after = {k: v - before[k] for k, v in dasrust._engine.kernel_counts().items()}
        assert (after["runs"], after["computed"], after["bridged"]) == (2, 2, 1)
        np.testing.assert_array_equal(values, call(dascore.spool(shot_file)[0]).data)
