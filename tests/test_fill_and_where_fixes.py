"""
The counterpart review's findings on K4 (`.scratch/review-k4`), each a case
that failed before its fix.
"""

import dascore
import numpy as np
import pytest

import dasrust
from test_chains import counts, eager, large, lazy, path, since, write  # noqa: F401


def five(dc, dtype=np.float32):
    """A one-channel patch of 0..4 along time."""
    coords = {"distance": np.arange(1.0), "time": np.arange(5.0)}
    data = np.arange(5.0, dtype=dtype)[None, :]
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


def both(call, make):
    """`call` on dascore's patch and on dasrust's on the dasrust backend."""
    theirs = np.asarray(call(make(dascore)).data)
    ours = np.asarray(call(make(dasrust).set_backend("dasrust")).data)
    return theirs, ours


class TestNothingToFill:
    """A chained fill with nothing to fill keeps its input's layout."""

    def test_after_a_filter_across_rows(self, path):  # noqa: F811
        """The sum after it reads the filtered layout, as numpy's does."""

        def call(p):
            return p.decimate(distance=2).fillna(0).sum("distance")

        values = np.asarray(call(lazy(path)).data)
        theirs = np.asarray(call(dascore.read(path)[0]).data)
        np.testing.assert_array_equal(values, theirs)


class TestWhereLayout:
    """`where` lays its result out as numpy's iterator does."""

    def test_operands_partly_agreeing(self):
        """Axes two operands order alike keep that order; the sum follows."""
        x = np.random.default_rng(0).standard_normal((3, 7, 129)).transpose(0, 2, 1)
        cond = np.ones((7, 3, 129), bool).transpose(1, 2, 0)
        dims = ("d0", "d1", "d2")

        def make(dc):
            coords = {d: np.arange(float(n)) for d, n in zip(dims, x.shape)}
            return dc.Patch(data=x, coords=coords, dims=dims)

        def call(p):
            return p.where(cond, other=0.0).sum("d1")

        theirs, ours = both(call, make)
        np.testing.assert_array_equal(ours, theirs)


class TestOddArguments:
    """Arguments the engine does not take reach dascore's kernel."""

    @pytest.mark.parametrize("step", [1.0, -1, 0])
    def test_derivative_steps_up_to_one(self, step):
        """Any step not past one is the plain gradient, as in dascore."""
        theirs, ours = both(lambda p: p.differentiate("time", step=step), five)
        np.testing.assert_array_equal(ours, theirs)

    def test_huge_step_is_numpys_error(self):
        """A step whose three runs overflow is too long, as numpy says."""
        with pytest.raises(ValueError):
            five(dascore).differentiate("time", step=6148914691236517206)
        with pytest.raises(ValueError):
            patch = five(dasrust).set_backend("dasrust")
            patch.differentiate("time", step=6148914691236517206)

    def test_huge_roll(self):
        """A shift past int64 rolls as numpy rolls it."""
        theirs, ours = both(lambda p: p.roll(time=2**63, samples=True), five)
        np.testing.assert_array_equal(ours, theirs)


class TestFillsChained:
    """A chained fill replaces what it finds, whole and in jobs."""

    def test_whole(self, tmp_path):
        """NaN and infinities in a small file, filled, then detrended."""
        data = np.random.default_rng(7).standard_normal((8, 300)).astype(np.float32)
        data[2, 5], data[6, 0] = np.nan, np.inf
        path = write(tmp_path / "holes.h5", data)  # noqa: F811

        def call(p):
            return p.fillna(0).detrend("time").mean("time")

        before = counts()
        values = np.asarray(call(lazy(path)).data)
        done = since(before)
        assert done["runs"] == 1 and done["computed"] == 3 and done["jobs"] == 0
        np.testing.assert_array_equal(values, eager(path, call))

    def test_in_jobs(self, tmp_path):
        """The same over a file large enough for jobs, each filled in place."""
        data = np.random.default_rng(8).standard_normal((128, 16384))
        data[[3, 90], [7, 16000]] = np.nan
        path = write(tmp_path / "holes.h5", data.astype(np.float32))  # noqa: F811

        def call(p):
            return p.fillna(1.5).demean("time").max("time")

        before = counts()
        values = np.asarray(call(lazy(path)).data)
        done = since(before)
        assert done["runs"] == 1 and done["jobs"] > 1 and done["reentries"] == 0
        np.testing.assert_array_equal(values, eager(path, call))
