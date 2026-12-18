"""The engine's thread pool, and the calls it runs with the interpreter free."""

import os
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pytest

import dasrust


def _threads_in_child(env=None):
    """The pool size a fresh interpreter reports."""
    code = "import dasrust; print(dasrust.get_num_threads())"
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        check=True,
    )
    return int(out.stdout)


class TestPool:
    """One pool, sized by a setting, the environment, or the process."""

    def test_size_is_fixed_once_running(self):
        """The running size can be set again; another size is refused."""
        size = dasrust.get_num_threads()
        assert size >= 1
        dasrust.set_num_threads(size)
        with pytest.raises(ValueError, match="already runs"):
            dasrust.set_num_threads(size + 1)

    def test_a_fill_on_the_calling_thread_fixes_no_size(self):
        """A small fill starts no pool, so another size can still be set."""
        code = (
            "import numpy as np, dasrust; dasrust.set_num_threads(2); "
            "np.asarray(dasrust.lazy.array.LazyArray(np.arange(4))); "
            "dasrust.set_num_threads(3); print(dasrust.get_num_threads())"
        )
        env = {k: v for k, v in os.environ.items() if k != "DASRUST_NUM_THREADS"}
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "3"

    def test_environment_sets_the_size(self):
        """DASRUST_NUM_THREADS sizes the pool."""
        assert _threads_in_child({"DASRUST_NUM_THREADS": "3"}) == 3

    def test_worker_default_is_one(self, monkeypatch):
        """A worker process starts one thread unless told otherwise."""
        monkeypatch.delenv("DASRUST_NUM_THREADS", raising=False)
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            assert pool.submit(dasrust.get_num_threads).result() == 1


def _grid_in_fork():
    """A forked child's labels of a grid long enough to fill in parallel."""
    return len(dasrust.core.get_coord(start=0.0, step=0.5, shape=(100_000,)).values)


class TestFork:
    """A forked child does not use the pool its parent started."""

    def test_child_fills_labels(self):
        """After the parent fills labels on its pool, a forked child can too."""
        assert len(dasrust.core.get_coord(start=0.0, step=0.5, shape=(100_000,)).values)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            child = get_context("fork").Process(target=_grid_in_fork)
            child.start()
        child.join(timeout=60)
        if child.is_alive():
            child.kill()
            child.join()
            pytest.fail("the forked child hung on its parent's pool")
        assert child.exitcode == 0


def _labels():
    return np.cumsum(np.random.default_rng(0).uniform(1, 2, 10**7))


class TestDetached:
    """Calls linear in samples let other Python threads run."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda labels: dasrust.core.get_coord(data=labels),
            lambda labels: dasrust.core.get_coord(data=[1.0]).new(data=labels),
            lambda labels: dasrust.core.get_coord(data=[1.0]).update(values=labels),
        ],
        ids=["get_coord", "new", "update"],
    )
    def test_inference_frees_the_interpreter(self, call):
        """Python runs in another thread while 10^7 labels are inferred."""
        labels = _labels()
        ticks, done = [], threading.Event()

        def tick():
            while not done.is_set():
                ticks.append(time.perf_counter())
                time.sleep(0.001)

        ticker = threading.Thread(target=tick)
        ticker.start()
        time.sleep(0.01)
        start = time.perf_counter()
        call(labels)
        end = time.perf_counter()
        done.set()
        ticker.join()
        middle = [
            t for t in ticks if start + (end - start) / 3 < t < end - (end - start) / 3
        ]
        assert middle, f"no other thread ran in {end - start:.3f} s"
