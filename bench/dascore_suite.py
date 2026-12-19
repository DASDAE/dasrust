"""
Run dascore's own benchmark suite against dascore and against dasrust.

The pinned dascore source's `benchmarks/` files are copied unchanged into a
work folder and run with pytest-codspeed's walltime mode, one process per
file and library: (a) as they are, (b) with `dascore_swap` swapping each
module's dascore names for dasrust's, and (c) the same with the engine's pool
at one thread ("dasrust 1t"). They run interleaved by file, in alternating
order, twice, on an idle box, each pytest under a memory cap; every
benchmark's time is the median of the two runs' medians.

    OMP_NUM_THREADS=1 .venv/bin/python bench/dascore_suite.py WORK CODSPEED

WORK is a scratch folder; CODSPEED a folder pytest-codspeed is installed
in (`uv pip install --target`). Writes bench/results/dascore-suite.json.
"""

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import dascore
import fair
from idle import load, wait_idle

ROOT = Path(__file__).parents[1]
PIN = dascore.__version__.rpartition("+g")[2][:8]
SOURCE = ROOT / ".scratch" / f"dascore-{PIN}" / "benchmarks"
RESULTS = ROOT / "bench" / "results" / "dascore-suite.json"
CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G"]
CAP += ["-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue", "timeout", "3600"]
LIBRARIES = ("dascore", "dasrust", "dasrust 1t")

# Benchmarks whose timed code dasrust does not replace: the ratio compares the
# same code, run on dasrust's objects (processing, viz) or on none of them.
PROCESSING = (
    "pass_filter",
    "median_filter",
    "interpolate",
    "decimate",
    "sobel_filter",
    "standardize",
    "taper",
    "test_roll",
    "hampel_filter",
    "wiener_filter",
    "line_mute",
    "slope_mute",
    "TestTransformBenchmarks",
    "TestAggregationBenchmarks",
    "TestRollingBenchmarks",
    "TestAlignBenchmarks",
    "array_argument",
    "real_work",
)
VIZ = ("waterfall", "wiggle")
DASCORE_ONLY = (
    "test_import_benchmarks",
    "TestFiberIOLookupBenchmarks",
    "TestRemoteCacheLookupBenchmarks",
    "TestIOResourceBenchmarks",
    "TestTableBenchmarks",
    "TestLoadBenchmarks",
    "processor_operation_id",
)


def kind(uri: str) -> str:
    """What the benchmark's timed code is: dasrust's, or the same code."""
    for label, names in (
        ("same code: dascore only", DASCORE_ONLY),
        ("same code: viz", VIZ),
        ("same code: processing", PROCESSING),
    ):
        if any(x in uri for x in names):
            return label
    return "dasrust"


def prepare(work: Path) -> list[str]:
    """Copy the benchmark files into work; return their names."""
    target = work / "benchmarks"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    files = sorted(x.name for x in SOURCE.glob("test_*.py"))
    for name in files:
        shutil.copy2(SOURCE / name, target / name)
    (work / "pytest.ini").write_text("[pytest]\n")
    plugin = work / "plugin"
    plugin.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__).parent / "dascore_swap.py", plugin)
    return files


def field(lib: str) -> str:
    """A library's name as part of a result's field names."""
    return lib.replace(" ", "_")


def run_file(work: Path, codspeed: Path, name: str, lib: str, tag: str) -> dict:
    """One pytest run of one benchmark file under one library."""
    out = work / "runs" / tag
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    swapped = lib.startswith("dasrust")
    paths = [str(codspeed)] + ([str(work / "plugin")] if swapped else [])
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(paths),
        CODSPEED_PROFILE_FOLDER=str(out),
        OMP_NUM_THREADS="1",
        DASRUST_SWAPPED=str(out / "swapped.json"),
        MPLBACKEND="Agg",
    ) | fair.env_for(lib)
    command = [sys.executable, "-m", "pytest", f"benchmarks/{name}", "--codspeed"]
    command += ["-q", "-p", "no:cacheprovider", "--basetemp", str(work / "basetemp")]
    command += ["-o", "tmp_path_retention_policy=failed"]
    command += [f"--junitxml={out / 'junit.xml'}"]
    command += ["-p", "dascore_swap"] if swapped else []
    record = {"file": name, "lib": lib, "tag": tag, "load_start": wait_idle()}
    start = time.perf_counter()
    done = subprocess.run(
        CAP + command, cwd=work, env=env, capture_output=True, text=True
    )
    record.update(
        wall_s=round(time.perf_counter() - start, 1),
        load_end=load(),
        exit=done.returncode,
        tail=done.stdout.splitlines()[-3:],
    )
    (out / "stdout.txt").write_text(done.stdout + done.stderr)
    print(json.dumps(record), flush=True)
    return record


def medians(out: Path) -> dict[str, float]:
    """Each benchmark's median seconds in one run, by file::class::test."""
    times = {}
    for path in (out / "results").glob("*.json"):
        for bench in json.loads(path.read_text())["benchmarks"]:
            name = bench["uri"].rpartition("benchmarks/")[2]
            times[name] = bench["stats"]["median_ns"] / 1e9
    return times


def failures(out: Path) -> dict[str, str]:
    """Each failed or erroring test's first message line, by its node."""
    path = out / "junit.xml"
    found = {}
    if not path.exists():
        return found
    for case in ET.parse(path).getroot().iter("testcase"):
        for bad in (*case.iter("failure"), *case.iter("error")):
            name = f"{case.get('classname')}::{case.get('name')}"
            lines = (bad.get("message") or "").splitlines()
            found[name] = lines[0][:300] if lines else bad.tag
    return found


def geomean(values) -> float | None:
    """The geometric mean, or None for no values."""
    values = [x for x in values if x]
    if not values:
        return None
    return math.exp(statistics.fmean(math.log(x) for x in values))


def summarize(work: Path, runs: list[dict]) -> dict:
    """The benchmarks, per file and overall, from the run folders."""
    times: dict[str, dict[str, list[float]]] = {}
    files: dict[str, str] = {}
    errors: dict[str, dict[str, str]] = {lib: {} for lib in LIBRARIES}
    for run in runs:
        out = work / "runs" / run["tag"]
        for uri, value in medians(out).items():
            times.setdefault(uri, {}).setdefault(run["lib"], []).append(value)
            files[uri] = run["file"]
        errors[run["lib"]].update(failures(out))
    benches = {}
    for uri in sorted(times):
        row = {"file": files[uri], "kind": kind(uri)}
        for lib in LIBRARIES:
            got = row[f"{field(lib)}_runs_s"] = times[uri].get(lib, [])
            row[f"{field(lib)}_s"] = statistics.median(got) if got else None
        for lib, ratio in (("dasrust", "ratio"), ("dasrust 1t", "ratio_1t")):
            ours = row.get(f"{field(lib)}_s")
            row[ratio] = ours / row["dascore_s"] if ours and row["dascore_s"] else None
        benches[uri] = row
    per_file = {}
    for name in sorted(set(files.values())):
        rows = [x for x in benches.values() if x["file"] == name]
        per_file[name] = {
            "count": len(rows),
            "geomean": geomean(x["ratio"] for x in rows),
            "dasrust_code_geomean": geomean(
                x["ratio"] for x in rows if x["kind"] == "dasrust"
            ),
            "same_code_geomean": geomean(
                x["ratio"] for x in rows if x["kind"] != "dasrust"
            ),
        }
    ratios = [x["ratio"] for x in benches.values()]
    overall = {
        "count": len(benches),
        "measured_both": sum(x is not None for x in ratios),
        "geomean": geomean(ratios),
        "dasrust_code_geomean": geomean(
            x["ratio"] for x in benches.values() if x["kind"] == "dasrust"
        ),
        "same_code_geomean": geomean(
            x["ratio"] for x in benches.values() if x["kind"] != "dasrust"
        ),
        "slower_by_10pct": sorted(
            uri for uri, x in benches.items() if x["ratio"] and x["ratio"] > 1.1
        ),
    }
    return {
        "benchmarks": benches,
        "files": per_file,
        "overall": overall,
        "errors": errors,
    }


def git(*args: str) -> str:
    """The output of a git command run in this repo."""
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def main():
    """Run the suite twice, interleaved by file, and write the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("work", type=Path, help="the scratch folder")
    parser.add_argument("codspeed", type=Path, help="where pytest-codspeed is")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--only", default="", help="files whose name has this")
    parser.add_argument("--out", type=Path, default=RESULTS, help="the result file")
    parser.add_argument("--who", default=",".join(LIBRARIES), help="comma separated")
    args = parser.parse_args()
    work = args.work.resolve()
    files = [x for x in prepare(work) if args.only in x]
    who = args.who.split(",")
    runs = []
    for round_ in range(1, args.rounds + 1):
        for i, name in enumerate(files):
            for lib in fair.order(who, round_ + i):
                tag = f"{round_}-{field(lib)}-{name.removesuffix('.py')}"
                runs.append(run_file(work, args.codspeed.resolve(), name, lib, tag))
    swapped, threads = {}, {}
    for run in runs:
        path = work / "runs" / run["tag"] / "swapped.json"
        if path.exists():
            found = json.loads(path.read_text())
            swapped.update(found["swapped"])
            threads[run["lib"]] = found["threads"]
    result = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "dascore": dascore.__version__,
        "benchmarks_from": str(SOURCE.relative_to(ROOT)),
        "timing": "pytest-codspeed 5.0.4 walltime (1 s warmup, up to 3 s of "
        "rounds, gc off); each run's median per benchmark, then the median of "
        f"{args.rounds} runs, interleaved by file in alternating order",
        "omp_num_threads": "1",
        "threads": threads,
        "swapped": swapped,
        "runs": runs,
        **summarize(work, runs),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
