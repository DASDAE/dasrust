"""
Chains pushed down: on the dasrust backend, the operations the engine
computes chain onto a spool patch's unread data, and run, the fill with
them, in one engine call when the data are asked for. The engine's counts
show it: no spies.
"""

import os
import subprocess
import sys
import textwrap

import dascore
import numpy as np
import pytest

import dasrust
from test_kernels import DETREND_EPSILONS

COUNTS = ("computed", "bridged", "runs", "fills", "jobs", "materialized", "reentries")


def counts():
    """The engine's kernel counts now."""
    return dict(dasrust._engine.kernel_counts())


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
    patch = dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))
    out = tmp_path_factory.mktemp("chains") / "one.h5"
    patch.io.write(out, "dasdae")
    return out


def lazy(path):
    """The file's patch, of lazy[dasrust]: its data unread."""
    return dasrust.spool(path)[0]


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
        assert type(out.data) is dasrust.Array and out.shape == (1, 3000)

    def test_one_run(self, path):
        """Asked for, the fill and all five steps run in one engine call."""
        out = chain(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["fills"] == 1 and done["jobs"] == 0
        assert done["materialized"] == 1 and done["reentries"] == 0
        assert done["computed"] == 5 and done["bridged"] == 0
        np.asarray(out.data)
        assert since(before)["runs"] == 1
        assert values.shape == out.shape

    def test_same_as_eager(self, path):
        """The chain gives what the operations give one at a time, in memory."""
        pushed = np.asarray(chain(lazy(path)).data)
        eager = np.asarray(chain(dasrust.read(path)[0].set_backend("dasrust")).data)
        np.testing.assert_array_equal(pushed, eager)

    def test_load_keeps_the_id(self, path):
        """Loading runs the chain and keeps the patch's id."""
        out = chain(lazy(path))
        loaded = out.load()
        assert loaded.attrs.data_id == out.attrs.data_id
        assert str(out.backend) == "lazy[dasrust]" and str(loaded.backend) == "dasrust"
        np.testing.assert_array_equal(np.asarray(loaded.data), np.asarray(out.data))


class TestBrokenChains:
    """What the engine does not compute splits a chain, and is counted."""

    def test_bridge_splits_it_in_two(self, path):
        """An operation with only a bridge kernel makes two runs of the chain."""

        def call(p):
            return p.detrend("time").decimate(time=2, filter_type="fir").demean("time")

        before = counts()
        out = call(lazy(path))
        done = since(before)
        assert done["runs"] == 1 and done["bridged"] == 1
        np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 2 and done["materialized"] == 2
        assert done["computed"] == 2 and done["reentries"] == 0
        np.testing.assert_array_equal(np.asarray(out.data), eager(path, call))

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
                dasrust.read(path)[0]
                .set_backend("dasrust")
                .standardize("time")
                .mean("time")
            )
        np.testing.assert_array_equal(values, np.asarray(eager.data))
        assert np.isnan(values[5]).all() and not np.isnan(np.delete(values, 5, 0)).any()


def write(path, data):
    """A DASDAE file of `data`, distance by time."""
    rows, columns = data.shape
    coords = {"distance": np.arange(float(rows)), "time": np.arange(columns) * 0.001}
    patch = dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))
    patch.io.write(path, "dasdae")
    return path


@pytest.fixture(scope="module")
def large(tmp_path_factory):
    """A DASDAE file of 8 MiB, enough for a chain's run to fill in jobs."""
    rng = np.random.default_rng(5)
    data = (rng.standard_normal((128, 16384)) * 50).astype(np.float32)
    return write(tmp_path_factory.mktemp("jobs") / "large.h5", data)


def eager(path, call):
    """`call`'s values on the file's patch read into memory first."""
    return np.asarray(call(dasrust.read(path)[0].set_backend("dasrust")).data)


class TestJobs:
    """A chain over a large file fills and computes in jobs, as eager gives."""

    @pytest.mark.parametrize(
        "call",
        [
            chain,
            lambda p: p.detrend("time").normalize("time"),
            lambda p: p.detrend("time").normalize("time", norm="max").mean("time"),
            lambda p: p.demean("distance").mean("distance"),
            lambda p: p.max("time").min("distance"),
        ],
    )
    def test_same_as_eager(self, large, call):
        """The jobs' values are the eager run's, bit for bit, in one run."""
        out = call(lazy(large))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["fills"] == 1 and done["jobs"] > 1
        assert done["reentries"] == 0 and done["bridged"] == 0
        np.testing.assert_array_equal(values, eager(large, call))

    def test_declined_slab_fills_whole(self, tmp_path):
        """A slab holding NaN is numpy's: the chain then runs on the whole."""
        data = np.random.default_rng(6).standard_normal((128, 16384))
        data[100, 7] = np.nan
        path = write(tmp_path / "nan.h5", data.astype(np.float32))

        def call(p):
            return p.normalize("time").mean("time")

        out = call(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["jobs"] == 0 and done["reentries"] == 2
        np.testing.assert_array_equal(values, eager(path, call))


class TestWindows:
    """Window steps chain and run in the engine, the windows dascore's."""

    def test_window_chain_runs_once(self, path):
        """A detrend in windows, then a mean, is one run matching dascore."""

        def call(p):
            return p.window(time=64, samples=True).detrend("time").mean("distance")

        out = call(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["fills"] == 1 and done["computed"] == 2
        assert done["reentries"] == 0 and done["bridged"] == 0
        np.testing.assert_array_equal(values, eager(path, call))
        theirs = np.asarray(call(dascore.read(path)[0]).data)
        scale = np.abs(np.asarray(dasrust.read(path)[0].data)).max()
        bound = 2 * DETREND_EPSILONS * np.finfo(np.float32).eps * scale
        assert values.dtype == theirs.dtype
        assert np.all(np.abs(values - theirs) <= bound)

    def test_windows_across_rows(self, path):
        """A stepped window mean along distance chains, dascore's bit for bit."""

        def call(p):
            return p.demean("time").window(distance=20, step=10, samples=True).mean()

        out = call(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["computed"] == 2 and done["bridged"] == 0
        theirs = np.asarray(call(dascore.read(path)[0]).data)
        np.testing.assert_array_equal(values, theirs)

    def test_window_reduction_in_jobs(self, large):
        """A window mean after a detrend runs in jobs, in float32, as eager."""

        def call(p):
            return p.detrend("time").window(time=100, samples=True).mean()

        out = call(lazy(large))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["jobs"] > 1 and done["computed"] == 2
        assert values.dtype == np.float32 and out.dtype == np.float32
        np.testing.assert_array_equal(values, eager(large, call))


class TestFilterChains:
    """A filter chains with the engine's other steps, run once."""

    @staticmethod
    def call(p):
        """A detrend, a filter and a mean."""
        return p.detrend("time").pass_filter(time=(2, 50)).mean("distance")

    def test_one_run(self, path):
        """detrend, pass_filter and mean: one run, nothing bridged."""
        out = self.call(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["fills"] == 1 and done["computed"] == 3
        assert done["reentries"] == 0 and done["bridged"] == 0
        np.testing.assert_array_equal(values, eager(path, self.call))

    def test_close_to_dascore(self, path):
        """The chain is within the detrend's bound, filtered, of dascore's."""
        values = np.asarray(self.call(lazy(path)).data)
        theirs = np.asarray(self.call(dascore.read(path)[0]).data)
        scale = np.abs(np.asarray(dasrust.read(path)[0].data)).max()
        # the filter's gain is under two at every frequency
        bound = 2 * DETREND_EPSILONS * np.finfo(np.float32).eps * scale
        assert values.dtype == theirs.dtype
        assert np.all(np.abs(values - theirs) <= bound)

    def test_across_rows_whole(self, large):
        """A filter across rows lies as scipy's: filled whole, as eager runs it."""

        def call(p):
            return p.pass_filter(distance=(None, 0.1), zerophase=False).mean("time")

        out = call(lazy(large))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["jobs"] == 0 and done["computed"] == 2
        np.testing.assert_array_equal(values, eager(large, call))
        np.testing.assert_array_equal(values, call(dascore.read(large)[0]).data)

    def test_in_jobs(self, large):
        """Over a large file the filter runs in jobs along distance, as eager."""
        out = self.call(lazy(large))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["jobs"] > 1 and done["bridged"] == 0
        np.testing.assert_array_equal(values, eager(large, self.call))


class TestSpectralChains:
    """Transforms chain with the engine's other steps, run once."""

    def test_envelope_runs_once(self, path):
        """A detrend, an envelope and a mean: one run, close to dascore's."""

        def call(p):
            return p.detrend("time").envelope("time").mean("distance")

        out = call(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["fills"] == 1 and done["computed"] == 3
        assert done["reentries"] == 0 and done["bridged"] == 0
        np.testing.assert_array_equal(values, eager(path, call))
        theirs = np.asarray(call(dascore.read(path)[0]).data)
        assert values.dtype == theirs.dtype
        np.testing.assert_allclose(
            values, theirs, rtol=0, atol=1e-3 * np.abs(theirs).max()
        )

    def test_round_trip_runs_once(self, path):
        """A spectrum and its inverse: one run, the data back, single precision."""

        def call(p):
            return p.dft("time").idft()

        out = call(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["computed"] == 2 and done["bridged"] == 0
        assert values.dtype == np.complex64 and out.dims == ("distance", "time")
        np.testing.assert_array_equal(values, eager(path, call))
        data = np.asarray(dasrust.read(path)[0].data)
        atol = 1e-4 * np.abs(data).max()
        np.testing.assert_allclose(values, data, rtol=0, atol=atol)

    def test_single_one_sided_is_scipys(self, path):
        """A one-sided float32 spectrum is scipy's: a bridge, then the chain."""

        def call(p):
            return p.dft("time", real=True).idft()

        before = counts()
        values = np.asarray(call(lazy(path)).data)
        done = since(before)
        assert done["runs"] == 2 and done["bridged"] == 1 and done["computed"] == 1
        assert values.dtype == np.float32
        np.testing.assert_array_equal(values, eager(path, call))

    def test_spectrum_in_jobs(self, large):
        """A detrend and a spectrum along time run in jobs along distance."""

        def call(p):
            return p.detrend("time").dft("time")

        out = call(lazy(large))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["jobs"] > 1 and done["bridged"] == 0
        assert values.dtype == np.complex64
        np.testing.assert_array_equal(values, eager(large, call))


# What the memory test runs, in a process of its own: a 256 MB file written,
# then a chain over it, and the most resident bytes the run added.
MEMORY = """
import gc, sys
import numpy as np
import dasrust

path, rows, columns = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
data = np.empty((rows, columns), dtype=np.float32)
rng = np.random.default_rng(0)
for start in range(0, rows, 64):
    data[start:start + 64] = rng.standard_normal((64, columns))
coords = {"distance": np.arange(float(rows)), "time": np.arange(columns) * 0.001}
dasrust.Patch(data=data, coords=coords, dims=("distance", "time")).io.write(
    path, "dasdae"
)
del data, coords
gc.collect()


def status(key):
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) * 1024 for x in f if x.startswith(key))


patch = dasrust.spool(path)[0]
out = patch.detrend("time").normalize("time").mean("time")
before = status("VmRSS:")
with open("/proc/self/clear_refs", "w") as f:  # the peak starts again here
    f.write("5")
np.asarray(out.data)
print(status("VmHWM:") - before)
"""


def processing(p):
    """Eight steps of a processing flow, each the engine's."""
    return (
        p.fillna(0)
        .detrend("time", type="constant")
        .taper(time=0.05)
        .pass_filter(time=(1, 100))
        .decimate(time=2)
        .differentiate("time")
        .abs()
        .mean("distance")
    )


class TestProcessingChains:
    """The rest of the gate subset chains: a processing flow runs once."""

    def test_one_run_no_bridges(self, path):
        """Eight steps: one run, all eight computed, nothing bridged."""
        out = processing(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["fills"] == 1 and done["computed"] == 8
        assert done["reentries"] == 0 and done["bridged"] == 0
        np.testing.assert_array_equal(values, eager(path, processing))
        # every step is numpy's bit for bit, so the flow is dascore's
        theirs = processing(dascore.read(path)[0])
        np.testing.assert_array_equal(values, np.asarray(theirs.data))

    def test_in_jobs(self, large):
        """Over a large file the steps along time run in jobs along distance."""
        out = processing(lazy(large))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["jobs"] > 1 and done["computed"] == 8
        assert done["reentries"] == 0 and done["bridged"] == 0
        np.testing.assert_array_equal(values, eager(large, processing))

    @pytest.mark.parametrize(
        "call",
        [
            lambda p: p.taper(time=0.1).integrate("time").max("time"),
            lambda p: p.roll(time=7, samples=True).integrate("time", definite=True),
            lambda p: p.decimate(distance=3, filter_type=None).abs().sum("time"),
        ],
    )
    def test_shapes_change_in_jobs(self, large, call):
        """Steps that cut or take an axis run in jobs, as eager gives."""
        out = call(lazy(large))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["reentries"] == 0 and done["bridged"] == 0
        assert done["jobs"] > 1
        np.testing.assert_array_equal(values, eager(large, call))

    def test_where_with_a_mask(self, path):
        """A mask held in memory chains: one run, float64 as numpy's `where`."""
        mask = np.asarray(dasrust.read(path)[0].data) > 0

        def call(p):
            return p.demean("time").where(mask, other=0).abs()

        out = call(lazy(path))
        before = counts()
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 1 and done["computed"] == 3 and done["bridged"] == 0
        assert values.dtype == np.float64
        np.testing.assert_array_equal(values, eager(path, call))

    def test_dropna_ends_the_chain(self, path):
        """
        Which labels dropna keeps depends on the values, so the chain before
        it runs for dascore's kernel to find them; the steps after it chain
        on what it kept and run again: two runs.
        """
        mask = np.ones((40, 3000), dtype=bool)
        mask[3, ::7] = False

        def call(p):
            return p.where(mask).dropna("time").detrend("time").mean("time")

        before = counts()
        out = call(lazy(path))
        values = np.asarray(out.data)
        done = since(before)
        assert done["runs"] == 2 and done["bridged"] == 1 and done["computed"] == 3
        assert out.shape == (40, 1)
        np.testing.assert_array_equal(values, eager(path, call))


WHOLE = {
    "detrend": lambda p: p.detrend("time"),
    "pass_filter": lambda p: p.pass_filter(time=(5, 50)),
    "taper": lambda p: p.taper(time=0.1),
    "decimate": lambda p: p.decimate(time=2),
    "std": lambda p: p.std("time"),
    "in turn": lambda p: p.detrend("time").taper(time=0.1).pass_filter(time=(5, 50)),
}


class TestWholeNumbers:
    """Steps that make floats of whole numbers wait too (#72)."""

    @pytest.fixture(scope="class", params=["int16", "int32", "int64", "uint8", ">i4"])
    def record(self, request, tmp_path_factory):
        """A DASDAE file of whole numbers over all of their range."""
        dtype = np.dtype(request.param)
        lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
        native = dtype.newbyteorder("=")
        rng = np.random.default_rng(72)
        data = rng.integers(lo, hi, (4, 900), native, endpoint=True).astype(dtype)
        coords = {"distance": np.arange(4.0), "time": np.arange(900) * 0.001}
        patch = dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))
        out = tmp_path_factory.mktemp("whole") / "one.h5"
        patch.io.write(out, "dasdae")
        return out

    @pytest.mark.parametrize("name", WHOLE)
    def test_waits(self, record, name):
        """Nothing is read at the call; the values are those of a patch in
        memory, dascore's kernel run once.
        """
        call, before = WHOLE[name], counts()
        out = call(lazy(record))
        assert str(out.backend) == "lazy[dasrust]" and out.dtype == np.float64
        assert not any(since(before).values())
        got = np.asarray(out.data)
        ran = since(before)
        assert (ran["runs"], ran["fills"], ran["bridged"]) == (1, 1, 1)
        expected = np.asarray(call(lazy(record).load()).data)
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)

    def test_kept_whole_at_the_call(self, record):
        """A step that keeps whole numbers is computed."""
        out = lazy(record).abs()
        assert str(out.backend) == "dasrust" and out.dtype.kind in "iu"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
class TestMemory:
    """A chain's run holds about a job's input per thread, not the patch."""

    def test_peak_over_a_large_file(self, tmp_path):
        """Over a 256 MB file on two threads, the run adds under 32 MB."""
        rows, columns = 256, 1 << 18
        script = tmp_path / "memory.py"
        script.write_text(textwrap.dedent(MEMORY))
        # freed buffers go back at once: glibc keeps them where it raises its
        # threshold itself, some 150 MB the chain does not hold
        env = {**os.environ, "DASRUST_NUM_THREADS": "2"}
        env["MALLOC_MMAP_THRESHOLD_"] = "65536"
        path = tmp_path / "big.h5"
        args = [sys.executable, script, path, str(rows), str(columns)]
        ran = subprocess.run(args, env=env, capture_output=True, text=True, check=True)
        assert path.stat().st_size > rows * columns * 4
        assert int(ran.stdout) < 32 * 2**20


class TestK7Families:
    """A chain across K7's families on a file's unread patch, in one call."""

    @pytest.fixture(scope="class")
    def record(self, tmp_path_factory):
        """A DASDAE file of float32 traces, large enough for jobs."""
        rng = np.random.default_rng(7)
        data = rng.standard_normal((200, 6000)).astype("float32")
        coords = {"distance": np.arange(200) * 2.0, "time": np.arange(6000) * 0.001}
        patch = dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))
        out = tmp_path_factory.mktemp("k7") / "record.h5"
        patch.io.write(out, "dasdae")
        return out

    @staticmethod
    def flow(patch):
        """Gain, despike, smooth, take the median out (unmuted: a column
        of zeros of both signs makes the median numpy's).
        """
        return (
            patch.pow_coord(time=1)
            .pow_coord(time=0.5, distance=0.5)
            .hampel_filter(time=5, threshold=3.5, samples=True)
            .median_filter(time=3, samples=True)
            .gaussian_filter(time=2.0, samples=True)
            .savgol_filter(polyorder=2, time=9, mode="nearest", samples=True)
            .demedian("time")
            .median("distance")
        )

    def test_one_run(self, record):
        """Eight steps, one run, no bridge, in jobs; dascore's values."""
        before = dasrust._engine.kernel_counts()
        got = np.asarray(self.flow(dasrust.spool(record)[0]).data)
        after = {k: v - before[k] for k, v in dasrust._engine.kernel_counts().items()}
        assert (after["runs"], after["computed"], after["bridged"]) == (1, 8, 0)
        assert after["jobs"] > 0
        expected = self.flow(dascore.spool(record)[0]).data
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)


K8_FLOWS = {
    # demean, whiten (in jobs), the 2-D slope filter, correlate
    "spectral": lambda p: (
        p.detrend("time", type="constant")
        .whiten(smooth_size=5.0, water_level=0.05)
        .slope_filter(filt=[500, 800, 4000, 6000])
        .correlate(distance=[0, 50], samples=True)
    ),
    # a band's energy, its kurtosis and the ratio of its means
    "detection": lambda p: (
        p.fbe(window=0.02, db=False, time=(10, 100))
        .fillna(0)
        .kurtosis(time=0.05)
        .stalta(time=(0.01, 0.05))
    ),
    # the transform, a stack, a descriptor
    "described": lambda p: (
        p.taper(time=0.05).dft("time", real=True).spectral_centroid(fmin=5)
    ),
    "stacked": lambda p: p.detrend("time", type="constant").phase_weighted_stack(
        stack_dim="distance"
    ),
}


class TestK8Families:
    """Chains across K8's families on a file's unread patch, each in one call."""

    @pytest.fixture(scope="class")
    def record(self, tmp_path_factory):
        """A DASDAE file of float64 traces with units, large enough for jobs."""
        rng = np.random.default_rng(8)
        t = np.arange(6000) * 0.001
        data = np.sin(2 * np.pi * 40 * t) + rng.standard_normal((200, 6000))
        coords = {"distance": np.arange(200) * 2.0, "time": t}
        patch = dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))
        out = tmp_path_factory.mktemp("k8") / "record.h5"
        patch.set_units(time="s", distance="m").io.write(out, "dasdae")
        return out

    @pytest.mark.parametrize("name", K8_FLOWS)
    def test_one_run(self, record, name):
        """Each flow one run, no bridge; dascore's values within the bounds
        their steps compose.
        """
        flow = K8_FLOWS[name]
        before = dasrust._engine.kernel_counts()
        got = np.asarray(flow(dasrust.spool(record)[0]).data)
        after = {k: v - before[k] for k, v in dasrust._engine.kernel_counts().items()}
        steps = {"spectral": 4, "detection": 4, "described": 3, "stacked": 2}[name]
        assert (after["runs"], after["computed"], after["bridged"]) == (1, steps, 0)
        expected = np.asarray(flow(dascore.spool(record)[0]).data)
        assert got.dtype == expected.dtype and got.shape == expected.shape
        assert np.array_equal(np.isnan(got), np.isnan(expected))
        finite = ~np.isnan(expected)
        scale = np.abs(expected[finite]).max()
        np.testing.assert_allclose(
            got[finite], expected[finite], rtol=0, atol=1e-9 * scale
        )


K10_FLOWS = {
    # a correlation's lags: the spectrum, its inverse, the lags centred
    "lags": lambda p: (
        p.dft("time", real=True, pad=False).idft().correlate_shift("time")
    ),
    # a spectrogram's spectra
    "spectrogram": lambda p: p.detrend("time").taper(time=0.05).stft(time=0.064),
    # the spectra and the lanes back
    "round_trip": lambda p: p.demean("time").stft(time=0.1, overlap=0.075).istft(),
}


class TestK10Families:
    """Chains through K10's kernels on a file's unread patch, each in one call."""

    @pytest.fixture(scope="class")
    def record(self, tmp_path_factory):
        """A DASDAE file of float64 traces with units."""
        rng = np.random.default_rng(10)
        t = np.arange(6000) * 0.001
        data = np.sin(2 * np.pi * 40 * t) + rng.standard_normal((50, 6000))
        coords = {"distance": np.arange(50) * 2.0, "time": t}
        patch = dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))
        out = tmp_path_factory.mktemp("k10") / "record.h5"
        patch.set_units(time="s", distance="m").io.write(out, "dasdae")
        return out

    @pytest.mark.parametrize("name", K10_FLOWS)
    def test_one_run(self, record, name):
        """Each flow one run, no bridge; dascore's values within the bounds
        their transforms compose.
        """
        flow = K10_FLOWS[name]
        before = dasrust._engine.kernel_counts()
        got = np.asarray(flow(dasrust.spool(record)[0]).data)
        after = {k: v - before[k] for k, v in dasrust._engine.kernel_counts().items()}
        assert (after["runs"], after["computed"], after["bridged"]) == (1, 3, 0)
        expected = np.asarray(flow(dascore.spool(record)[0]).data)
        assert got.dtype == expected.dtype and got.shape == expected.shape
        scale = np.abs(expected).max()
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12 * scale)
