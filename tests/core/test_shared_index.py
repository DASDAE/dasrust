"""
One index file, two libraries: daso3 writes the index dascore writes and
reads the one dascore writes, update after update.

dascore runs in a process of its own, so each process opens an index
through one SQLite, and the files are read by a third.
"""

import hashlib
import json
import multiprocessing
import os
import pickle
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import dascore
import h5py
import numpy as np
import pandas as pd
import pytest
from dascore.utils.downloader import fetch

import daso3
from boundary import Outcome, assert_same
from core.spool_cases import EDITS, build_patch, edit, spool_case
from parity import NATIVE_FILES

DUMP = Path(__file__).parent / "index_dump.py"


def _same_contents(ours, theirs):
    """daso3's contents frame against dascore's, as the comparator compares."""
    assert_same(Outcome(theirs), Outcome(ours), provenance=False)


INDEX = ".dascore_index.sqlite3"


def _dump(path: Path, whole=True) -> dict:
    """An index's contents, read in a process of its own."""
    args = [sys.executable, str(DUMP), str(path / INDEX)]
    out = subprocess.run(
        [*args, *([] if whole else ["content"])], check=True, capture_output=True
    )
    return json.loads(out.stdout)


# Each dascore run is a process of its own, forked from a server that has
# only imported dascore: it starts as a new interpreter would, its import
# already paid.
_FORKS = multiprocessing.get_context("forkserver")
_FORKS.set_forkserver_preload(["dascore"])


def _dascore(path: Path, then: str = "") -> pd.DataFrame:
    """The contents of dascore's spool of a directory, read in its own process."""
    frame = path.parent / f"{path.name}.contents.pkl"
    code = (
        "import pickle, dascore\n"
        f"spool = dascore.spool({str(path)!r})\n"
        f"{then}\n"
        f"pickle.dump(spool.get_contents(), open({str(frame)!r}, 'wb'))\n"
    )
    run = _FORKS.Process(target=exec, args=(code, {}))
    run.start()
    run.join()
    assert run.exitcode == 0, f"dascore's run failed:\n{code}"
    with open(frame, "rb") as file:
        return pickle.load(file)


def _row_order(path: Path) -> list:
    """An index's sources in the order of their rows."""
    with closing(sqlite3.connect(f"file:{path / INDEX}?mode=ro", uri=True)) as con:
        query = "SELECT source_path FROM sources ORDER BY source_row"
        return [row[0] for row in con.execute(query)]


def _digest(path: Path):
    index = path / INDEX
    return hashlib.sha256(index.read_bytes()).hexdigest(), index.stat().st_mtime_ns


def _case(seed: int) -> dict:
    """A case of a few stations and several patches each."""
    case = spool_case(seed)
    while len(case["patches"]) < 4:
        seed += 1000
        case = spool_case(seed)
    return case


def _write(case, root: Path) -> Path:
    """The case's DASDAE files, in hive folders, unindexed."""
    root.mkdir(parents=True)
    for i, spec in enumerate(case["patches"]):
        folder = root / f"station={spec['attrs']['station']}"
        folder.mkdir(exist_ok=True)
        dascore.write(build_patch(dascore, spec), folder / f"p{i}.h5", "DASDAE")
    return root


@pytest.fixture(params=[3, 11, 42])
def written(request, tmp_path):
    """A case's files and copies of them, none indexed yet."""
    case = _case(request.param)
    source = _write(case, tmp_path / "source")
    copies = {}
    for name in ("dascore", "daso3"):
        copies[name] = Path(shutil.copytree(source, tmp_path / name))
    return case, copies


class TestFreshIndex:
    """A directory indexed by each library."""

    def test_same_tables(self, written):
        """The two indexes hold equal tables, schema statements included."""
        _, copies = written
        _dascore(copies["dascore"])
        len(daso3.spool(copies["daso3"]))
        assert _dump(copies["daso3"]) == _dump(copies["dascore"])

    def test_same_contents(self, written):
        """Each spool of its own index shows the same contents."""
        _, copies = written
        theirs = _dascore(copies["dascore"])
        ours = daso3.spool(copies["daso3"]).get_contents()
        _same_contents(ours, theirs)

    def test_native_formats(self, tmp_path):
        """A file of each format a kernel reads, indexed by each library in
        turn, since its ids name its path: equal tables, ids included.
        """
        for name in NATIVE_FILES:
            (tmp_path / name).hardlink_to(fetch(name))
        _dascore(tmp_path)
        theirs = _dump(tmp_path)
        (tmp_path / INDEX).unlink()
        len(daso3.spool(tmp_path))
        assert _dump(tmp_path) == theirs

    @pytest.mark.parametrize("others", [False, True], ids=["dasdae", "formats"])
    def test_read_ahead(self, tmp_path, others):
        """DASDAE files stating their distances in two units, which the
        engine's pool reads only once the first file of each has been read,
        and with a file of each other format a kernel reads, whose readers
        the pool has not judged: equal tables, ids included, rows in the
        same order, indexed on the pool and on one thread, and no file
        scanned by dascore.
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
        _dascore(tmp_path)
        theirs = _dump(tmp_path), _row_order(tmp_path)
        code = (
            "import dascore, daso3\n"
            "def refused(*args, **kwargs):\n"
            "    raise AssertionError('a file was scanned by dascore')\n"
            "dascore.scan = refused\n"
            f"len(daso3.spool({str(tmp_path)!r}))\n"
        )
        for threads in ("4", "1"):
            (tmp_path / INDEX).unlink()
            env = {**os.environ, "DASO3_NUM_THREADS": threads}
            subprocess.run([sys.executable, "-c", code], check=True, env=env)
            ours = _dump(tmp_path), _row_order(tmp_path)
            assert ours == theirs, f"{threads} threads"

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
            "import json, warnings, dascore, daso3, numpy as np\n"
            "with dascore.config_context(max_index_runs=2), "
            "warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always')\n"
            f"    len(daso3.spool({str(tmp_path)!r}))\n"
            "    daso3.get_coord(data=np.arange(3.0))\n"
            "print(json.dumps([str(w.message) for w in caught]))\n"
        )
        given = {}
        for threads in ("4", "1"):
            (tmp_path / INDEX).unlink(missing_ok=True)
            env = {**os.environ, "DASO3_NUM_THREADS": threads}
            run = subprocess.run(
                [sys.executable, "-c", code], check=True, env=env, capture_output=True
            )
            given[threads] = json.loads(run.stdout)
        assert any("4 segments" in w for w in given["1"])
        assert given["4"] == given["1"]


class TestOpenTheOther:
    """Each library opens the other's index as it is."""

    def test_daso3_opens_dascore_index(self, written):
        """No rescan: the file is unchanged, and the contents are dascore's."""
        _, copies = written
        path = copies["dascore"]
        theirs = _dascore(path)
        before = _digest(path)
        spool = daso3.spool(path)
        ours = spool.get_contents()
        list(spool)
        assert _digest(path) == before
        _same_contents(ours, theirs)

    def test_dascore_opens_daso3_index(self, written):
        """No rescan by dascore, and its contents are daso3's."""
        _, copies = written
        path = copies["daso3"]
        ours = daso3.spool(path).get_contents()
        before = _digest(path)
        theirs = _dascore(path, then="list(spool)")
        assert _digest(path) == before
        _same_contents(ours, theirs)


class TestAlternatingUpdates:
    """
    Updates by either library, in turn, end where dascore's alone do, and
    where a fresh scan does, but for the ids a move forgets.
    """

    @pytest.mark.parametrize("number", [1, 2, 3, 4, 5, 6])
    def test_chain(self, number, tmp_path):
        """Edits and updates alternating libraries, against dascore's alone."""
        case = _case(number)
        source = _write(case, tmp_path / "source")
        _dascore(source)
        paths = {}
        for name in ("shared", "dascore"):
            paths[name] = Path(shutil.copytree(source, tmp_path / name))
        rng = np.random.default_rng(number)
        for step in range(8):
            how, seed = EDITS[int(rng.integers(len(EDITS)))], int(rng.integers(1 << 30))
            edit(paths["shared"], how, seed, case)
            _mirror(paths["shared"], paths["dascore"])
            _dascore(paths["dascore"], then="spool = spool.update(progress=None)")
            if step % 2:
                _dascore(paths["shared"], then="spool = spool.update(progress=None)")
            else:
                daso3.spool(paths["shared"]).update(progress=None).get_contents()
        assert _dump(paths["shared"]) == _dump(paths["dascore"])
        shared = _dump(paths["shared"], whole=False)
        for name in ("dascore", "daso3"):
            fresh = Path(
                shutil.copytree(
                    paths["shared"], tmp_path / f"fresh-{name}", ignore=_no_index
                )
            )
            if name == "dascore":
                _dascore(fresh)
            else:
                len(daso3.spool(fresh))
            assert _without_ids(_dump(fresh, whole=False)) == _without_ids(shared), name


def _mirror(source: Path, target: Path):
    """Make target's files source's, the same bytes and stats; its index stays."""
    for item in target.iterdir():
        if not item.name.startswith(INDEX):
            shutil.rmtree(item) if item.is_dir() else item.unlink()
    shutil.copytree(source, target, ignore=_no_index, dirs_exist_ok=True)


def _no_index(folder, names):
    return [x for x in names if x.startswith(INDEX)]


def _without_ids(dump: dict) -> dict:
    """A dump without the ids a moved source forgets."""
    attrs = [
        [key, [cell for cell in cells if cell[0][0] not in ("origin_id", "data_id")]]
        for key, cells in dump["attrs"]
    ]
    return {**dump, "attrs": attrs}


class TestDump:
    """The dump shows what dascore would read."""

    def test_zero_count_variant_shows(self, written):
        """A variant row left at zero is a difference."""
        _, copies = written
        len(daso3.spool(copies["daso3"]))
        other = Path(shutil.copytree(copies["daso3"], copies["daso3"].parent / "ghost"))
        with closing(sqlite3.connect(other / INDEX)) as con:
            con.execute(
                "INSERT INTO coord_variants VALUES "
                "('ghost', 'ghost', 'float64', 'num', NULL, NULL, 0)"
            )
            con.commit()
        assert _dump(other) != _dump(copies["daso3"])
