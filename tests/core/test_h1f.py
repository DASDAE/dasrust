"""
Boundary tests for the MVP verbs' dascore-suite bugs with daso3 in dascore's
place (H1f): each compares daso3 with dascore at the pin.
"""

import gc
import pickle
import shutil
import tempfile
from pathlib import Path

import dascore
import numpy as np
import pytest
from dascore.config import config_context
from dascore.utils.downloader import fetch

from boundary import both

_TERRA15 = "terra15_das_1_trimmed.hdf5"
_STEP = np.timedelta64(10_000_000, "ns")
_ORIGIN = np.datetime64("2020-01-01")


def _fresh(dc, tmp_path) -> Path:
    """A new folder for one call: the boundary may call dascore twice."""
    return Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))


def _shown(error: Exception, root) -> tuple[str, str]:
    """An error's class and text, its folder named alike in both libraries."""
    return type(error).__name__, str(error).replace(str(root), "<root>")


@pytest.fixture(scope="module")
def path():
    """The Terra15 example file."""
    return fetch(_TERRA15)


class TestTwoSnaps:
    """Spools reading one file under two snaps do not combine (`hold_decodes`)."""

    @pytest.mark.parametrize(
        "one, other",
        [
            (dict(snap=False), {}),
            ({}, dict(snap=False)),
            (dict(snap=True), {}),
            (dict(snap=["time", "distance"]), dict(snap=True)),
            ({}, dict(snap="time")),
            (dict(snap=False), dict(snap=[])),
            (dict(snap=["time", "time"]), dict(snap="time")),
            ({}, {}),
        ],
    )
    def test_file_and_file(self, path, one, other):
        """Snaps naming other dimensions are refused; spellings of one combine."""
        both(lambda dc: dc.spool(path, **one) + dc.spool(path, **other))

    def test_another_max_shift(self, path):
        """A file opened under another max_shift is decoded another way."""

        def add(dc):
            with config_context(max_shift=0.25):
                shifted = dc.spool(path)
            return shifted + dc.spool(path)

        both(add)

    @pytest.mark.parametrize(
        "view",
        [
            lambda x: x.select(time=(None, None)),
            lambda x: x[0:1],
            lambda x: x + x.__class__([]),
            lambda x: x.select(distance=(10, 20)),
            lambda x: x.sort("time"),
            lambda x: x.chunk(time=None),
        ],
        ids=["no-op select", "slice", "union", "trim", "sort", "chunk"],
    )
    def test_views(self, path, view):
        """A view entering as its rows holds their decodes; a plan holds none."""
        both(lambda dc: view(dc.spool(path, snap=False)) + dc.spool(path))

    @pytest.mark.parametrize("snap", [False, None])
    def test_directory_and_its_file(self, path, tmp_path, snap):
        """A directory's files are read under its index's snap."""

        def add(dc):
            root = _fresh(dc, tmp_path)
            shutil.copy(path, root / "terra15.hdf5")
            directory = dc.spool(root, snap=snap).update()
            try:
                out = directory + dc.spool(root / "terra15.hdf5")
            except Exception as error:
                return _shown(error, root)
            return [x.get_coord("time") for x in out]

        both(add)


def _indexed(dc, root):
    """Two abutting files indexed outside their folder, and the index."""
    data, index = root / "data", root / "cache" / "index.sqlite"
    data.mkdir()
    index.parent.mkdir()
    for num in range(2):
        start = _ORIGIN + _STEP * 8 * num
        time = dascore.get_coord(start=start, step=_STEP, shape=(8,))
        distance = dascore.get_coord(start=0.0, step=1.0, shape=(4,))
        coords = {"time": time, "distance": distance}
        values = np.random.default_rng(num).random((8, 4)).astype(np.float32)
        patch = dascore.Patch(data=values, coords=coords, dims=("time", "distance"))
        patch.io.write(data / f"m{num}.h5", "dasdae")
    return dc.spool(data, index=index).update(), index


def _planned(spool):
    """A chunk of a selection trimming both members."""
    return spool.select(time=(_ORIGIN + _STEP, _ORIGIN + _STEP * 12)).chunk(time=None)


class TestWithoutItsIndex:
    """A plan carries its members' rows, needing no index to load or compare."""

    @pytest.mark.parametrize(
        "plan, change",
        [
            (_planned, "removed"),
            (_planned, "garbled"),
            (lambda x: x.chunk(time=None), "removed"),
        ],
        ids=["selection-removed", "selection-garbled", "plan-removed"],
    )
    def test_loads_and_compares(self, tmp_path, plan, change):
        """Its patches load from their files, and it equals them."""

        def load(dc):
            spool, index = _indexed(dc, _fresh(dc, tmp_path))
            planned = plan(spool)
            del spool
            gc.collect()
            if change == "removed":
                index.unlink()
            else:
                index.write_bytes(b"not an index")
            patches = list(planned)
            return patches, planned == dc.spool(patches)

        both(load)

    @pytest.mark.parametrize("gone", ["index", "folder"])
    @pytest.mark.parametrize(
        "derive",
        [_planned, lambda x: x.chunk(time=None), lambda x: x + x.__class__([])],
        ids=["plan of a selection", "plan", "union"],
    )
    def test_unpickles(self, tmp_path, gone, derive):
        """A pickled plan or union reopens no index and writes none."""

        def load(dc):
            spool, index = _indexed(dc, _fresh(dc, tmp_path))
            blob = pickle.dumps(derive(spool))
            del spool
            gc.collect()
            index.unlink()
            if gone == "folder":
                index.parent.rmdir()
            return list(pickle.loads(blob)), index.exists()

        both(load)


def _cut_grid(dc, root, count, first, cut, last):
    """Two files cut from one float32 grid on a step the index keeps no terms of."""
    start = np.float32(-38.449)
    coord = dascore.get_coord(start=start, step=2.111, shape=(count,))
    data = np.arange(count, dtype=np.float64)
    parent = dascore.Patch(data=data, coords={"distance": coord}, dims=("distance",))
    for num, (lo, hi) in enumerate(((first, cut), (cut, last))):
        dascore.write(
            parent.isel(distance=slice(lo, hi)), root / f"p{num}.h5", "DASDAE"
        )
    return dc.spool(root).update(progress=None)


class TestFilesHoldingTheStretch:
    """Members merged from rows join to a stretch's grid each file holds."""

    @pytest.mark.parametrize(
        "cuts, lengths",
        [
            ((19, 0, 8, 19), (3.5, 4.5)),
            ((19, 0, 8, 19), (2.5, 3.5)),
            ((13, 3, 6, 10), (2.5, 4.5)),
        ],
    )
    def test_rechunk_equals_its_load(self, tmp_path, cuts, lengths):
        """A re-chunk of chunks of the files equals the patches it loads."""

        def chunk(dc):
            spool = _cut_grid(dc, _fresh(dc, tmp_path), *cuts)
            for length in lengths:
                spool = spool.chunk(distance=length * 2.111, keep_partial=True)
            loaded = list(spool)
            return loaded, spool == dc.spool(loaded), spool.get_contents()

        both(chunk)
