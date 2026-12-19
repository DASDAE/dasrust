"""Directory updates report every scanned file through the public progress API."""

import io
import shutil
from concurrent.futures import ThreadPoolExecutor

import dascore
import pytest
from dascore.exceptions import MissingOptionalDependencyError
from dascore.io.pickle.core import PickleIO
from rich.console import Console
from rich.progress import Progress

import dasrust
from boundary import both


@pytest.fixture(params=[24, 129])
def scan_directory(tmp_path, request):
    """Enough files to pass the scan bar's minimum length."""
    source = tmp_path / "source"
    source.mkdir()
    patch = dascore.get_example_patch(shape=(2, 20))
    dascore.write(patch, source / "native.h5", "DASDAE")
    for i in range(request.param - 1):
        shutil.copy2(source / "native.h5", source / f"native_{i}.h5")
    return source


class TestScanProgress:
    """The scan total includes both native and delegated reads."""

    @pytest.mark.parametrize("scan_directory", [24], indirect=True)
    def test_large_update(self, tmp_path, scan_directory):
        """One bar spans index write batches, including a short final batch."""
        for i in range(24, 2005):
            (scan_directory / f"large_{i}.h5").hardlink_to(scan_directory / "native.h5")
        work = tmp_path / "work"

        def run(lib):
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(scan_directory, work)
            bar = Progress(console=Console(file=io.StringIO()), auto_refresh=False)
            with dascore.config_context(debug=False):
                spool = lib.spool(work).update(progress=bar)
            return len(spool), [(t.total, t.completed) for t in bar.tasks]

        outcome = both(run)
        assert outcome.error is None
        assert outcome.value == (2005, [(2005, 2005)])

    @pytest.mark.parametrize("readable", [False, True])
    def test_dependency_warning_spans_batches(self, tmp_path, monkeypatch, readable):
        """A later readable fallback keeps dependency failures as one warning."""
        source = tmp_path / "template.pkl"
        dascore.write(dascore.get_example_patch(shape=(2, 20)), source, "PICKLE")
        work = tmp_path / "work"
        scan = PickleIO.scan

        def run(lib):
            calls = 0

            def unavailable(self, *args, **kwargs):
                nonlocal calls
                calls += 1
                if calls <= 128 or not readable:
                    raise MissingOptionalDependencyError("fixture", name="hf1_missing")
                return scan(self, *args, **kwargs)

            monkeypatch.setattr(PickleIO, "scan", unavailable)
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir()
            for i in range(129):
                shutil.copy2(source, work / f"p{i:03d}.pkl")
            bar = Progress(console=Console(file=io.StringIO()), auto_refresh=False)
            try:
                with dascore.config_context(debug=False, allow_pickle_format=True):
                    spool = lib.spool(work).update(progress=bar)
            finally:
                assert not bar.live.is_started
                assert [(t.total, t.completed) for t in bar.tasks] == [(129, 129)]
            return len(spool), [(t.total, t.completed) for t in bar.tasks]

        outcome = both(run)
        if readable:
            assert outcome.error is None
            assert outcome.value == (1, [(129, 129)])
            assert len(outcome.warnings) == 1
            assert "hf1_missing (128 files)" in outcome.warnings[0][1]
        else:
            assert isinstance(outcome.error, MissingOptionalDependencyError)

    @pytest.mark.parametrize("mixed", [False, True])
    @pytest.mark.parametrize("debug", [False, True])
    def test_custom_bar(self, tmp_path, scan_directory, mixed, debug):
        """One caller-supplied bar covers every file and honors debug mode."""
        if mixed:
            patch = dascore.get_example_patch(shape=(2, 20))
            dascore.write(patch, scan_directory / "fallback.pkl", "PICKLE")
        work = tmp_path / "work"

        def run(lib):
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(scan_directory, work)
            output = io.StringIO()
            bar = Progress(console=Console(file=output), auto_refresh=False)
            with dascore.config_context(debug=debug, allow_pickle_format=True):
                spool = lib.spool(work).update(progress=bar)
            tasks = [
                (t.description.strip(), t.total, t.completed, t.finished)
                for t in bar.tasks
            ]
            expected = len(list(scan_directory.iterdir()))
            assert len(spool) == expected
            assert tasks == ([] if debug else [("scan", expected, expected, True)])
            assert bool(output.getvalue()) is not debug
            assert not bar.live.is_started
            return tasks

        outcome = both(run)
        assert outcome.error is None

    @pytest.mark.parametrize("scan_directory", [24], indirect=True)
    def test_client_bar(self, tmp_path, scan_directory):
        """A client's batches are tracked to the last, and the bar finishes."""
        work = tmp_path / "work"

        def run(lib):
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(scan_directory, work)
            bar = Progress(console=Console(file=io.StringIO()), auto_refresh=False)
            with ThreadPoolExecutor(2) as client, dascore.config_context(debug=False):
                lib.spool(work).update(progress=bar, client=client)
            assert not bar.live.is_started
            return [
                (t.description, t.total, t.completed, t.finished) for t in bar.tasks
            ]

        assert both(run).value == [("Scanning file batches", 8, 8, True)]

    @pytest.mark.parametrize("progress", ["default", "standard", "basic", None, False])
    def test_output(self, tmp_path, scan_directory, capsys, progress):
        """Default and named bars render; either off switch suppresses them."""
        work = tmp_path / "work"

        def run(lib):
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(scan_directory, work)
            capsys.readouterr()
            kwargs = {} if progress == "default" else {"progress": progress}
            with dascore.config_context(debug=False):
                lib.spool(work).update(**kwargs)
            captured = capsys.readouterr()
            return "scan" in captured.out + captured.err

        outcome = both(run)
        assert outcome.error is None
        assert outcome.value is (progress is not None and progress is not False)

    @pytest.mark.parametrize("native", [True, False])
    def test_config_turns_bars_off(self, tmp_path, scan_directory, native):
        """The progress config, False, draws no bar of a caller's, as
        dascore 1.0.0b1's does, whichever reader scans.
        """
        work = tmp_path / "work"

        def run(lib):
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(scan_directory, work)
            output = io.StringIO()
            bar = Progress(console=Console(file=output), auto_refresh=False)
            with (
                dasrust.native_readers(native),
                dascore.config_context(progress=False),
            ):
                lib.spool(work).update(progress=bar)
            return [t.total for t in bar.tasks], bool(output.getvalue())

        assert both(run).value == ([], False)
