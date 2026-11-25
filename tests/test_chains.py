"""
Chains pushed down: on the daso3 backend, the operations the engine
computes chain onto a spool patch's unread data, and run, the fill with
them, in one engine call when the data are asked for. The engine's counts
show it: no spies.
"""

import numpy as np
import pytest

import daso3

COUNTS = ("computed", "bridged", "runs", "fills", "materialized", "reentries")


def counts():
    """The engine's kernel counts now."""
    return dict(daso3._engine.kernel_counts())


def since(before):
    """The counts since `before`."""
    now = counts()
    return {name: now[name] - before[name] for name in COUNTS}


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    """A DASDAE file of one float32 patch, one of its channels constant."""
    rng = np.random.default_rng(3)
    data = (rng.standard_normal((40, 3000)) * 50).astype(np.float32)
    data[5] = 7.0
    coords = {"distance": np.arange(40.0), "time": np.arange(3000) * 0.001}
    patch = daso3.Patch(data=data, coords=coords, dims=("distance", "time"))
    out = tmp_path_factory.mktemp("chains") / "one.h5"
    patch.io.write(out, "dasdae")
    return out


def lazy(path):
    """The file's patch on the daso3 backend, its data unread."""
    return daso3.spool(path).set_backend("daso3")[0]


def chain(patch):
    """Five operations the engine computes."""
    return (
        patch.detrend("time")
        .normalize("time")
        .demean("distance")
        .standardize("time")
        .mean("distance")
    )


class TestPushedDown:
    """A chain the engine computes runs once, when its data are asked for."""

    def test_nothing_runs_until_asked(self, path):
        """Chaining computes nothing and reads nothing."""
        patch = lazy(path)
        before = counts()
        out = chain(patch)
        assert since(before) == dict.fromkeys(COUNTS, 0)
        assert type(out.data) is daso3.Array and out.shape == (1, 3000)

    def test_one_run(self, path):
        """Asked for, the fill and all five steps run in one engine call."""
        out = chain(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["fills"] == 1
        assert done["materialized"] == 1 and done["reentries"] == 0
        assert done["computed"] == 5 and done["bridged"] == 0
        np.asarray(out.data)
        assert since(before)["runs"] == 1
        assert values.shape == out.shape

    def test_same_as_eager(self, path):
        """The chain gives what the operations give one at a time, in memory."""
        pushed = np.asarray(chain(lazy(path)).data)
        eager = np.asarray(chain(daso3.read(path)[0].set_backend("daso3")).data)
        np.testing.assert_array_equal(pushed, eager)

    def test_load_keeps_the_id(self, path):
        """Loading runs the chain and keeps the patch's id."""
        out = chain(lazy(path))
        loaded = out.load()
        assert loaded.attrs.data_id == out.attrs.data_id
        assert loaded.backend == out.backend
        np.testing.assert_array_equal(np.asarray(loaded.data), np.asarray(out.data))


class TestBrokenChains:
    """What the engine does not compute splits a chain, and is counted."""

    def test_bridge_splits_it_in_two(self, path):
        """An operation with only a bridge kernel makes two runs of the chain."""
        before = counts()
        out = lazy(path).detrend("time").pass_filter(time=(None, 100)).demean("time")
        done = since(before)
        assert done["runs"] == 1 and done["bridged"] == 1
        np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 2 and done["materialized"] == 2
        assert done["computed"] == 2 and done["reentries"] == 0
        eager = daso3.read(path)[0].set_backend("daso3")
        expected = eager.detrend("time").pass_filter(time=(None, 100)).demean("time")
        np.testing.assert_array_equal(np.asarray(out.data), np.asarray(expected.data))

    def test_declined_step_reenters_once(self, path):
        """A step the engine declines runs numpy's kernel inside the run."""
        # the constant channel standardizes to NaN, which the mean declines
        out = lazy(path).standardize("time").mean("time")
        before = counts()
        with pytest.warns(RuntimeWarning):
            values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["reentries"] == 1
        assert done["computed"] == 1 and done["bridged"] == 1
        with pytest.warns(RuntimeWarning):
            eager = (
                daso3.read(path)[0]
                .set_backend("daso3")
                .standardize("time")
                .mean("time")
            )
        np.testing.assert_array_equal(values, np.asarray(eager.data))
        assert np.isnan(values[5]).all() and not np.isnan(np.delete(values, 5, 0)).any()
