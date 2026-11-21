"""
Time each row against dascore and daso3, writing bench/results/<label>.json.

Run one benchmark at a time on a shared machine:

    OMP_NUM_THREADS=1 .venv/bin/python bench/run.py LABEL [-k NAME]
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import dascore
from rows import ROWS

import daso3

RESULTS = Path(__file__).parent / "results"


def measure(row, dc, budget: float) -> dict:
    """Time row.call until budget seconds pass, at least three times."""
    state = row.setup(dc)
    row.call(dc, state)
    times: list[float] = []
    while len(times) < 3 or budget > 0:
        start = time.perf_counter()
        row.call(dc, state)
        times.append(time.perf_counter() - start)
        budget -= times[-1]
    return {"median_s": statistics.median(times), "min_s": min(times), "n": len(times)}


def git(*args: str) -> str:
    """The output of a git command run in this repo."""
    cwd = Path(__file__).parent
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def main():
    """Measure the selected rows and write the result file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("label", help="the result's name: bench/results/LABEL.json")
    parser.add_argument(
        "-k", default="", help="only rows whose name contains this, or one of a|b"
    )
    parser.add_argument("--budget", type=float, default=1.0, help="seconds per call")
    args = parser.parse_args()
    rows = {}
    for row in ROWS:
        if any(k in row.name for k in args.k.split("|")):
            rows[row.name] = {
                lib.__name__: measure(row, lib, args.budget) for lib in (dascore, daso3)
            }
            rows[row.name]["daso3"]["threads"] = daso3.get_num_threads()
            print(row.name, rows[row.name])
    result = {
        "label": args.label,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "dascore": dascore.__version__,
        "daso3": daso3.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "rows": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    staged = RESULTS / f"{args.label}.json.tmp"
    staged.write_text(json.dumps(result, indent=2) + "\n")
    staged.replace(RESULTS / f"{args.label}.json")


if __name__ == "__main__":
    main()
