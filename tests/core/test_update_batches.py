"""
An update scanning and writing its sources in batches as dascore 1.0.0b1's
does (dascore#1825): 500 at a time, or the batches a caller's executor is
handed, each written as the scan moves past it once a batch has given a
patch, and a reader's missing dependency judged over the whole update.
"""

import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import dascore
import pytest
from dascore.exceptions import MissingOptionalDependencyError, ScanError
from dascore.io.pickle.core import PickleIO

from boundary import both

# An update's batch, as dascore's indexer writes them.
BATCH = 500


def _resolved(path, units):
    """A small DASDAE file whose patch states a resolution of 1 in units."""
    patch = dascore.get_example_patch().select(
        time=(None, 3), distance=(None, 2), samples=True
    )
    resolution = dascore.get_quantity(f"1 {units}")
    dascore.write(patch.update_attrs(resolution=resolution), path, "DASDAE")


@pytest.fixture(scope="module")
def seconds(tmp_path_factory):
    """A batch of files of a resolution of 1 s in a/, and b/ empty."""
    root = tmp_path_factory.mktemp("seconds")
    (root / "a").mkdir()
    (root / "b").mkdir()
    first = root / "a" / "0000.h5"
    _resolved(first, "s")
    for k in range(1, BATCH):
        shutil.copy(first, root / "a" / f"{k:04}.h5")
    return root


def _work(source, root, dc):
    """A copy of source for dc alone."""
    work = root / dc.__name__
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(source, work)
    return work


def _sources(dc, work):
    """The rows of the sources table dc's index of work holds."""
    with closing(sqlite3.connect(work / f".{dc.__name__}_index.sqlite3")) as con:
        return con.execute("SELECT count(*) FROM sources").fetchone()[0]


def _refused(dc, work, **kwargs):
    """The update of a/ then b/, which b/'s unreadable file stops."""
    bad = work / "b" / "bad.h5"
    bad.write_bytes(b"x")
    bad.chmod(0)
    try:
        dc.spool(work).update(paths=["a", "b"], on_error="raise", **kwargs)
    except ScanError:
        return True
    finally:
        bad.chmod(0o644)
    return False


@pytest.fixture
def unreadable_pickles(monkeypatch):
    """Pickle files read only with a dependency that is missing."""

    def unavailable(self, *args, **kwargs):
        raise MissingOptionalDependencyError("fixture", name="hf1_missing")

    monkeypatch.setattr(PickleIO, "scan", unavailable)
    with dascore.config_context(allow_pickle_format=True):
        yield


class TestUnits:
    """Each batch plans its attrs' units against what earlier ones wrote."""

    @pytest.mark.parametrize("workers", [None, 1, 3])
    def test_metres_after_a_batch_in_seconds(self, seconds, tmp_path, workers):
        """The seconds are indexed and the metres met later skipped."""
        client = workers and ThreadPoolExecutor(workers)

        def kept(dc):
            work = _work(seconds, tmp_path, dc)
            _resolved(work / "b" / "m.h5", "m")
            spool = dc.spool(work).update(
                paths=["a", "b"], progress=None, client=client
            )
            return int(spool.get_contents()["resolution"].notna().sum())

        try:
            assert both(kept).value == BATCH
        finally:
            if client:
                client.shutdown()


class TestInterrupted:
    """An update raising partway keeps the batches written before it."""

    def test_a_batch_with_patches(self, seconds, tmp_path):
        """The batch in a/ is kept."""

        def kept(dc):
            work = _work(seconds, tmp_path, dc)
            return _refused(dc, work, progress=None), _sources(dc, work)

        assert both(kept).value == (True, BATCH)

    def test_batches_without_patches_wait(self, tmp_path):
        """A batch of files no reader reads waits for a patch, so none is
        kept.
        """
        source = tmp_path / "source"
        (source / "a").mkdir(parents=True)
        (source / "b").mkdir()
        for k in range(BATCH):
            (source / "a" / f"{k:04}.txt").write_text("x")

        def kept(dc):
            work = _work(source, tmp_path, dc)
            return _refused(dc, work, progress=None), _sources(dc, work)

        assert both(kept).value == (True, 0)


class TestMissingDependency:
    """A reader's missing dependency warns where the update finds a patch."""

    def test_beside_a_patch(self, tmp_path, unreadable_pickles):
        """A file needing it beside one read without it."""

        def update(dc):
            work = tmp_path / dc.__name__
            work.mkdir()
            dascore.get_example_patch().io.write(work / "a.h5", "DASDAE")
            dascore.get_example_patch().io.write(work / "b.pkl", "PICKLE")
            return len(dc.spool(work).update(progress=None))

        outcome = both(update)
        assert outcome.value == 1
        assert any("hf1_missing (1 files)" in w for _, w in outcome.warnings)

    def test_alone(self, tmp_path, unreadable_pickles):
        """Files needing it and nothing else: raised, and none kept."""

        def update(dc):
            work = tmp_path / dc.__name__
            work.mkdir()
            for name in ("a.pkl", "b.pkl"):
                dascore.get_example_patch().io.write(work / name, "PICKLE")
            try:
                dc.spool(work).update(progress=None)
            except MissingOptionalDependencyError:
                return _sources(dc, work)

        assert both(update).value == 0

    def test_a_resumed_first_update(self, seconds, tmp_path, unreadable_pickles):
        """A first update stopped after a batch of patches, then resumed over
        a file needing it alone, warns as one update of them all would.
        """

        def resumed(dc):
            work = _work(seconds, tmp_path, dc)
            assert _refused(dc, work, progress=None)
            (work / "b" / "bad.h5").unlink()
            dascore.get_example_patch().io.write(work / "b" / "p.pkl", "PICKLE")
            return len(dc.spool(work).update(progress=None))

        outcome = both(resumed)
        assert outcome.value == BATCH
        assert any("hf1_missing (1 files)" in w for _, w in outcome.warnings)
