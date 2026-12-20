"""
An update scanning and writing its sources in batches as dascore 1.0.0b1's
does (dascore#1825): 500 at a time, or the batches a caller's executor is
handed, each written as the scan moves past it, those giving no patch once
the scan meets one, in walk order, and the last at its end, and a reader's
missing dependency judged over the whole update.
"""

import shutil
import sqlite3
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import dascore
import numpy as np
import pytest
from dascore.exceptions import MissingOptionalDependencyError, ScanError
from dascore.io.pickle.core import PickleIO

import dasrust
from boundary import both

# An update's batch, as dascore's indexer writes them.
BATCH = 500
# Windows reads a file whatever its mode bits, so `chmod(0)` stops no scan.
UNREADABLE = pytest.mark.skipif(
    sys.platform == "win32", reason="chmod leaves a file readable"
)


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


@pytest.fixture(scope="module")
def uneven(tmp_path_factory):
    """A batch of files whose times a snap evens in a/, and one more in b/."""
    root = tmp_path_factory.mktemp("uneven")
    (root / "a").mkdir()
    (root / "b").mkdir()
    patch = dascore.get_example_patch().select(
        time=(None, 30), distance=(None, 2), samples=True
    )
    times = patch.get_array("time")
    # each time off its grid by a hundredth of a step, or on it
    off = (np.arange(len(times)) % 3 - 1) * (np.diff(times)[0] / 100)
    first = root / "a" / "0000.h5"
    dascore.write(patch.update_coords(time=times + off), first, "DASDAE")
    for k in range(1, BATCH):
        shutil.copy(first, root / "a" / f"{k:04}.h5")
    shutil.copy(first, root / "b" / "last.h5")
    return root


def _small(path, file_format):
    """A small patch written to path."""
    patch = dascore.get_example_patch().select(
        time=(None, 3), distance=(None, 2), samples=True
    )
    patch.io.write(path, file_format)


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


def _refused(dc, work, decode=None, **kwargs):
    """The update of a/ then b/ (of a spool opened with decode), which b/'s
    unreadable file stops.
    """
    bad = work / "b" / "bad.h5"
    bad.write_bytes(b"x")
    bad.chmod(0)
    try:
        spool = dc.spool(work, **(decode or {}))
        spool.update(paths=["a", "b"], on_error="raise", **kwargs)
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


WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows' paths")


class TestPaths:
    """An update of the paths it is given."""

    @WINDOWS
    def test_a_folder_in_another_case(self, tmp_path):
        """Windows takes a path whatever its case, so one under the spool's
        folder is, however the folder is spelled.
        """

        def update(dc):
            work = tmp_path / dc.__name__ / "Data"
            dascore.get_example_patch().io.write(work / "sub" / "a.h5", "DASDAE")
            given = str(work).swapcase() + r"\sub"
            spool = dc.spool(work).update(paths=[given], progress=None)
            return len(spool), list(spool.get_contents()["source_path"])

        both(update)

    @WINDOWS
    def test_a_path_relative_to_its_drive(self, tmp_path):
        """`C:sub` is refused as outside a spool's folder on that drive, where
        dascore joins the two.
        """
        patch = dascore.get_example_patch()
        for dc in (dascore, dasrust):
            patch.io.write(tmp_path / dc.__name__ / "sub" / "a.h5", "DASDAE")
        given = f"{tmp_path.drive}sub"
        theirs = dascore.spool(tmp_path / "dascore")
        assert len(theirs.update(paths=[given], progress=None)) == 1
        with pytest.raises(ValueError, match="is not inside the spool directory"):
            dasrust.spool(tmp_path / "dasrust").update(paths=[given], progress=None)


class TestInterrupted:
    """An update raising partway keeps the batches written before it."""

    @UNREADABLE
    def test_a_batch_with_patches(self, seconds, tmp_path):
        """The batch in a/ is kept."""

        def kept(dc):
            work = _work(seconds, tmp_path, dc)
            return _refused(dc, work, progress=None), _sources(dc, work)

        assert both(kept).value == (True, BATCH)

    @UNREADABLE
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

    @pytest.mark.parametrize("native", [True, False])
    @pytest.mark.parametrize(
        "stop", [pytest.param("error", marks=UNREADABLE), "interrupt"]
    )
    @pytest.mark.parametrize(
        ("files", "patch", "kept"),
        [(BATCH, "b", BATCH), (BATCH, "c", 0), (BATCH + 1, "b", BATCH)],
    )
    def test_batches_waiting_kept_once_a_patch_is_met(
        self, tmp_path, monkeypatch, native, stop, files, patch, kept
    ):
        """A batch of files no reader reads, waiting, is kept where the scan
        meets a patch before it stops in the next batch, at a file walked
        after the patch or before it, the patch's batch holding a file no
        reader reads before it or not; the next update, of the patch's
        folder, walks the whole directory where some were kept.
        """
        source = tmp_path / "source"
        for name in "abc":
            (source / name).mkdir(parents=True)
        for k in range(files):
            (source / "a" / f"{k:04}.txt").write_text("x")
        _small(source / patch / "good.h5", "DASDAE")
        other = "c" if patch == "b" else "b"

        def interrupted(self, *args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(PickleIO, "scan", interrupted)

        def update(dc):
            # one folder for both, as the warnings name it
            work = _work(source, tmp_path, dascore)
            if stop == "error":
                bad = work / other / "bad.h5"
                bad.write_bytes(b"x")
                bad.chmod(0)
            else:
                bad = work / other / "bad.pkl"
                _small(bad, "PICKLE")
            config = dascore.config_context(allow_pickle_format=True)
            with dasrust.native_readers(native), config:
                try:
                    spool = dc.spool(work)
                    spool.update(paths=["a", "b", "c"], on_error="raise", progress=None)
                except (ScanError, KeyboardInterrupt):
                    written = _sources(dc, work)
                finally:
                    bad.chmod(0o644)
                bad.unlink()
                spool = dc.spool(work).update(paths=[patch], progress=None)
            return written, len(spool), _sources(dc, work)

        assert both(update).value == (kept, 1, files + 1 if kept else 1)

    @pytest.mark.parametrize("native", [True, False])
    def test_stopped_once_the_batch_is_scanned(self, tmp_path, native):
        """A batch of files no reader reads, waiting, is kept where the next
        batch's patch stops the update once that batch is scanned (its hive
        key refused with a warning raised as an error).
        """
        source = tmp_path / "source"
        (source / "a").mkdir(parents=True)
        (source / "b" / "time_min=1").mkdir(parents=True)
        for k in range(BATCH):
            (source / "a" / f"{k:04}.txt").write_text("x")
        _small(source / "b" / "time_min=1" / "good.h5", "DASDAE")

        def update(dc):
            # one folder for both, as the warnings name it
            work = _work(source, tmp_path, dascore)
            with dasrust.native_readers(native):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", UserWarning)
                        dc.spool(work).update(paths=["a", "b"], progress=None)
                except UserWarning:
                    written = _sources(dc, work)
                spool = dc.spool(work).update(paths=["b"], progress=None)
            return written, len(spool), _sources(dc, work)

        assert both(update).value == (BATCH, 1, BATCH + 1)

    @UNREADABLE
    def test_resumed_under_another_snap(self, uneven, tmp_path):
        """Resumed under another snap, the batch kept is scanned again, so no
        file keeps the snap it was first read with (dascore#1825).
        """

        def resumed(dc):
            work = _work(uneven, tmp_path, dc)
            assert _refused(dc, work, decode={"snap": True}, progress=None)
            (work / "b" / "bad.h5").unlink()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                spool = dc.spool(work, snap=False).update(progress=None)
            contents = spool.get_contents()
            # each names the library's own copy
            said = [str(x.message).replace(str(work), "<work>") for x in caught]
            return said, len(contents), int(contents["time_step"].notna().sum())

        said, count, stepped = both(resumed).value
        assert any("rescanning its files with snap=[]" in x for x in said)
        assert (count, stepped) == (BATCH + 1, 0)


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

    @pytest.mark.parametrize("native", [True, False])
    def test_warned_as_an_error(self, tmp_path, unreadable_pickles, native):
        """Its warning raised as an error stores nothing: the last batch waits
        for the scan's end.
        """

        def update(dc):
            work = tmp_path / dc.__name__
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir()
            dascore.get_example_patch().io.write(work / "a.h5", "DASDAE")
            dascore.get_example_patch().io.write(work / "b.pkl", "PICKLE")
            try:
                with dasrust.native_readers(native), warnings.catch_warnings():
                    warnings.simplefilter("error", UserWarning)
                    dc.spool(work).update(progress=None)
            except UserWarning:
                return _sources(dc, work)

        assert both(update).value == 0

    @pytest.mark.parametrize("native", [True, False])
    def test_warned_as_an_error_after_a_batch(
        self, tmp_path, unreadable_pickles, native
    ):
        """Files needing it in a batch and the next, then a patch: its
        warning raised as an error keeps the first batch, met before the
        patch; the next update, scoped, walks the whole directory.
        """
        source = tmp_path / "source"
        (source / "p").mkdir(parents=True)
        (source / "z").mkdir()
        _small(source / "p" / "000.pkl", "PICKLE")
        for k in range(1, BATCH + 100):
            shutil.copy(source / "p" / "000.pkl", source / "p" / f"{k:03}.pkl")
        _small(source / "z" / "zz.h5", "DASDAE")

        def update(dc):
            # one folder for both, as the warnings name it
            work = _work(source, tmp_path, dascore)
            with dasrust.native_readers(native):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", UserWarning)
                        dc.spool(work).update(paths=["p", "z"], progress=None)
                except UserWarning:
                    kept = _sources(dc, work)
                spool = dc.spool(work).update(paths=["z"], progress=None)
            return kept, len(spool), _sources(dc, work)

        assert both(update).value == (BATCH, 1, BATCH + 101)

    @UNREADABLE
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
