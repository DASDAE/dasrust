"""
Time each row against dascore and daso3, writing bench/results/<label>.json.

Run one benchmark at a time on a shared machine:

    OMP_NUM_THREADS=1 .venv/bin/python bench/run.py LABEL [-k NAME]

Rows of an existing LABEL that -k leaves out are kept, so a ledger can be
measured in parts; each row records the commit it was measured at.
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
    """
    Time row.call until budget seconds pass, at least three times, each
    after its untimed reset and divided by row.per.
    """
    state = row.setup(dc)
    row.reset(dc, state)
    row.call(dc, state)
    times: list[float] = []
    while len(times) < 3 or budget > 0:
        row.reset(dc, state)
        start = time.perf_counter()
        row.call(dc, state)
        times.append(time.perf_counter() - start)
        budget -= times[-1]
    per = [x / row.per for x in times]
    return {"median_s": statistics.median(per), "min_s": min(per), "n": len(times)}


def git(*args: str) -> str:
    """The output of a git command run in this repo."""
    cwd = Path(__file__).parent
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def save(path: Path, label: str, rows: dict) -> None:
    """Write the result file, replacing it whole."""
    result = {
        "label": label,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "dascore": dascore.__version__,
        "daso3": daso3.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "rows": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(result, indent=2) + "\n")
    staged.replace(path)


def main():
    """Measure the selected rows, writing the result file after each."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("label", help="the result's name: bench/results/LABEL.json")
    parser.add_argument(
        "-k", default="", help="only rows whose name contains this, or one of a|b"
    )
    parser.add_argument("--budget", type=float, default=1.0, help="seconds per call")
    args = parser.parse_args()
    path = RESULTS / f"{args.label}.json"
    rows = json.loads(path.read_text())["rows"] if path.exists() else {}
    commit = git("rev-parse", "--short", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    for row in ROWS:
        if not any(k in row.name for k in args.k.split("|")):
            continue
        rows[row.name] = {
            lib.__name__: measure(row, lib, args.budget) for lib in (dascore, daso3)
        }
        rows[row.name]["daso3"]["threads"] = daso3.get_num_threads()
        rows[row.name].update(commit=commit, dirty=dirty)
        if row.earlier is not None:
            rows[row.name]["earlier_s"] = row.earlier
        print(row.name, rows[row.name], flush=True)
        order = [x.name for x in ROWS if x.name in rows]
        save(path, args.label, {x: rows[x] for x in [*order, *rows]})


if __name__ == "__main__":
    main()
