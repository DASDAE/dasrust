"""Chunked time labels keep scan IO bounded without changing their meaning."""

import json
import re
import shutil
import subprocess
import sys

import dascore as dc
import h5py
import numpy as np
import pytest

from boundary import both
from parity import counted, directory


def chunked_times(tmp_path, kind="regular", stated=True, unit=True, compression=None):
    """A small acquisition with sixty chunks of time labels."""
    path = tmp_path / "chunked.h5"
    patch = dc.get_example_patch(shape=(2, 60_000))
    dc.write(patch, path, "PRODML", file_version="2.1")
    with h5py.File(path, "a") as h5:
        h5["Acquisition"].attrs["schemaVersion"] = "2.0"
        raw = h5["Acquisition/Raw[0]"]
        times = raw["RawDataTime"]
        attrs, values = dict(times.attrs), times[:]
        if kind == "jittered":
            values[1::2] += 10
        elif kind == "gapped":
            values[len(values) // 2 :] += 5_000_000
        del raw["RawDataTime"]
        times = raw.create_dataset(
            "RawDataTime", data=values, chunks=(1000,), compression=compression
        )
        times.attrs.update(attrs)
        if not stated:
            del raw.attrs["OutputDataRate"]
        if not unit:
            del times.attrs["Uom"]
        assert times.dtype == np.dtype("int64") and times.compression == compression
    return path


# Linux's strace, which counts the reads; Git for Windows ships another.
TRACED = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("strace") is None,
    reason="Linux's strace unavailable",
)


def _trace(path, tmp_path, library):
    """Count full time-chunk reads and require the native reader to run."""
    trace = tmp_path / f"{library}.trace"
    code = (
        "import importlib, json, sys; dc=importlib.import_module(sys.argv[1]); "
        "dc.scan(sys.argv[2]); "
        "print(json.dumps("
        "dc._engine.native_counts() if sys.argv[1]=='dasrust' else []))"
    )
    result = subprocess.run(
        [
            "strace",
            "-f",
            "-e",
            "trace=pread64",
            "-o",
            str(trace),
            sys.executable,
            "-c",
            code,
            library,
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    if library == "dasrust":
        assert json.loads(result.stdout)[0] > 0
    return len(re.findall(r" = 8000$", trace.read_text(encoding="utf-8"), re.M))


class TestChunkedTimes:
    """Scan summaries, selected data, coordinates and warnings match."""

    @pytest.mark.parametrize("kind", ["regular", "jittered", "gapped"])
    @pytest.mark.parametrize("stated", [False, True])
    @pytest.mark.parametrize("unit", [False, True])
    @pytest.mark.parametrize("compression", [None, "gzip"])
    def test_boundary(self, tmp_path, kind, stated, unit, compression):
        """Regular, noisy and broken grids retain summaries and selected samples."""
        path = chunked_times(tmp_path, kind, stated, unit, compression)
        for snap in [None, False]:
            decoded, _ = counted(lambda: both(lambda lib: lib.scan(path, snap=snap)))
            assert decoded
            outcome = both(
                lambda lib: lib.read(
                    path, snap=snap, time=(29_990, 30_010), samples=True
                )
            )
            assert outcome.error is None
        decoded, _ = directory(tmp_path, [path])
        assert decoded

    @TRACED
    @pytest.mark.parametrize("unit", [False, True])
    def test_time_chunk_reads(self, tmp_path, unit):
        """A single scan reads no more complete time chunks than the reference."""
        path = chunked_times(tmp_path, unit=unit)
        counts = {lib: _trace(path, tmp_path, lib) for lib in ("dascore", "dasrust")}
        assert counts["dasrust"] <= counts["dascore"], counts

    @TRACED
    @pytest.mark.parametrize("ends", [False, True])
    def test_unwritten_chunks(self, tmp_path, ends):
        """An unwritten sampled chunk triggers at most one full-label read."""
        path = chunked_times(tmp_path, stated=False, unit=False)
        with h5py.File(path, "a") as h5:
            raw = h5["Acquisition/Raw[0]"]
            times = raw["RawDataTime"]
            attrs, values = dict(times.attrs), times[:]
            del raw["RawDataTime"]
            times = raw.create_dataset(
                "RawDataTime",
                shape=values.shape,
                dtype=values.dtype,
                chunks=(1000,),
                fillvalue=values[0],
            )
            times[:1000] = values[:1000]
            if ends:
                for at in (15000, 30000, 45000, 59000):
                    times[at : at + 1000] = values[at : at + 1000]
            times.attrs.update(attrs)
        outcome = both(lambda lib: lib.scan(path))
        assert outcome.error is None
        counts = {lib: _trace(path, tmp_path, lib) for lib in ("dascore", "dasrust")}
        assert counts["dasrust"] <= counts["dascore"], counts
