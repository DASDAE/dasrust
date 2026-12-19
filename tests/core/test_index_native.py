"""Independent indexes agree on native formats and pooled scan behaviour."""

import json
import os
import pickle
import subprocess
import sys

import dascore
import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch

import dasrust
from boundary import Outcome, assert_same
from parity import NATIVE_FILES

INDEX = ".dasrust_index.sqlite3"


def _same_contents(ours, theirs):
    """Compare public contents, including row order."""
    assert_same(Outcome(theirs), Outcome(ours), provenance=False)


class TestNativeIndex:
    """Native scans agree with fallback scans and one-thread execution."""

    def test_native_formats(self, tmp_path):
        """Each library indexes native files with equal public contents."""
        for name in NATIVE_FILES:
            (tmp_path / name).hardlink_to(fetch(name))
        theirs = dascore.spool(tmp_path).get_contents()
        ours = dasrust.spool(tmp_path).get_contents()
        _same_contents(ours, theirs)

    @pytest.mark.parametrize("others", [False, True], ids=["dasdae", "formats"])
    def test_read_ahead(self, tmp_path, others):
        """DASDAE files stating their distances in two units, which the
        engine's pool reads only once the first file of each has been read,
        and with a file of each other format a kernel reads, whose readers
        the pool has not judged: equal public contents on the pool and
        on one thread, and no file scanned by dascore.
        """
        if others:
            for name in NATIVE_FILES:
                (tmp_path / name).hardlink_to(fetch(name))
        patch = dascore.get_example_patch()
        start = patch.get_coord("time").min()
        for i in range(6):
            moved = patch.update_coords(time_min=start + np.timedelta64(60 * i, "s"))
            if i % 2:
                moved = moved.set_units(distance="ft")
            dascore.write(moved, tmp_path / f"p{i}.h5", "DASDAE")
        theirs = dascore.spool(tmp_path).get_contents()
        code = (
            "import pickle, sys, dascore, dasrust, dasrust._borrowed as borrowed\n"
            "def refused(*args, **kwargs):\n"
            "    raise AssertionError('a file was scanned by dascore')\n"
            "borrowed._iter_scan_steps = refused\n"
            f"frame = dasrust.spool({str(tmp_path)!r}).get_contents()\n"
            "pickle.dump(frame, sys.stdout.buffer)\n"
        )
        for threads in ("4", "1"):
            (tmp_path / INDEX).unlink(missing_ok=True)
            env = {**os.environ, "DASRUST_NUM_THREADS": threads}
            run = subprocess.run(
                [sys.executable, "-c", code], check=True, env=env, capture_output=True
            )
            _same_contents(pickle.loads(run.stdout), theirs)

    def test_read_ahead_warnings(self, tmp_path):
        """A DASDAE file whose distances make more segments than
        `max_index_runs`, a file the pool reads ahead: the warnings the
        update and the next engine call give are those of one thread.
        """
        patch = dascore.get_example_patch()
        start = patch.get_coord("time").min()
        for i in range(5):
            moved = patch.update_coords(time_min=start + np.timedelta64(60 * i, "s"))
            dascore.write(moved, tmp_path / f"p{i}.h5", "DASDAE")
        gaps = [0, 1, 10, 11, 20, 21, *range(30, 30 + patch.shape[0] - 6)]
        late = start + np.timedelta64(600, "s")
        segmented = patch.update_coords(distance=np.array(gaps, float), time_min=late)
        # named so that the walk, in the folder's order, meets it after another
        for k in range(100):
            path = tmp_path / f"s{k}.h5"
            dascore.write(segmented, path, "DASDAE")
            with h5py.File(path, "a") as h5:
                for name in h5["waveforms"]:
                    h5[f"waveforms/{name}/_coord_distance"].attrs["step"] = 1.0
            if os.listdir(tmp_path)[0] != path.name:
                break
            path.unlink()
        code = (
            "import json, warnings, dascore, dasrust, numpy as np\n"
            "with dascore.config_context(max_index_runs=2), "
            "warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always')\n"
            f"    len(dasrust.spool({str(tmp_path)!r}))\n"
            "    dasrust.get_coord(data=np.arange(3.0))\n"
            "print(json.dumps([str(w.message) for w in caught]))\n"
        )
        given = {}
        for threads in ("4", "1"):
            (tmp_path / INDEX).unlink(missing_ok=True)
            env = {**os.environ, "DASRUST_NUM_THREADS": threads}
            run = subprocess.run(
                [sys.executable, "-c", code], check=True, env=env, capture_output=True
            )
            given[threads] = json.loads(run.stdout)
        assert any("4 segments" in w for w in given["1"])
        assert given["4"] == given["1"]
