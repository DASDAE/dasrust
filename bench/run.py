"""
Time each row against dascore and dasrust, writing bench/results/<label>.json.

Run one benchmark at a time on a shared machine:

    OMP_NUM_THREADS=1 .venv/bin/python bench/run.py LABEL [-k NAME] \
        [--rounds 2] [--who "dascore,dasrust,dasrust 1t"]

Each library runs in its own subprocess: dascore, dasrust at its default
threads, and "dasrust 1t" with the engine's pool at one thread. The rows go in
batches, each batch once per round with the libraries in alternating order,
and a row's time per library is the median of its rounds' medians. A call
taking under a millisecond, with nothing put back before it, is timed in
loops of 1,000.

Rows of an existing LABEL that -k leaves out are kept, and so are the
libraries --who leaves out, so a ledger can be measured in parts; each row
records the commit it was measured at, and each library's result the run it
came from, so the report pairs only results measured together.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import fair
from idle import wait_idle

RESULTS = Path(__file__).parent / "results"
WHO = ("dascore", "dasrust", "dasrust 1t")
# Rows per subprocess.
BATCH = 8


def measure(row, dc, budget: float) -> dict:
    """
    Time row.call until budget seconds pass, at least three times, each
    after its untimed reset and divided by row.per; in loops of fair.LOOP
    calls where one takes under a millisecond and the row has no reset.
    """
    state = row.setup(dc)
    row.reset(dc, state)
    start = time.perf_counter()
    row.call(dc, state)
    quick = time.perf_counter() - start < fair.SUB_MS and not row.resets
    loops = fair.LOOP if quick else 1
    times: list[float] = []
    while len(times) < 3 or budget > 0:
        row.reset(dc, state)
        start = time.perf_counter()
        for _ in range(loops):
            row.call(dc, state)
        took = time.perf_counter() - start
        times.append(took / loops)
        budget -= took
    per = [x / row.per for x in times]
    return {
        "median_s": statistics.median(per),
        "min_s": min(per),
        "n": len(times),
        "loops": loops,
    }


def worker(spec: dict) -> dict:
    """Measure spec's rows on its library, in this subprocess."""
    from rows import ROWS  # noqa: PLC0415 (a worker imports only its library)

    if spec["who"].startswith("dasrust"):
        import dasrust as dc  # noqa: PLC0415
    else:
        import dascore as dc  # noqa: PLC0415
    out = {}
    for row in (x for x in ROWS if x.name in spec["rows"]):
        try:
            out[row.name] = measure(row, dc, spec["budget"])
        except Exception as exc:  # recorded, and the next row runs
            out[row.name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if spec["who"] != "dascore":
            out[row.name]["threads"] = dc.get_num_threads()
    return {"rows": out, "version": dc.__version__}


def run_worker(work: Path, spec: dict) -> dict:
    """One worker subprocess; its rows' results, or the error for each."""
    spec_path, out_path = work / "spec.json", work / "out.json"
    spec_path.write_text(json.dumps(spec | {"out": str(out_path)}))
    out_path.unlink(missing_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1") | fair.env_for(spec["who"])
    start_load = wait_idle(need_load=False)
    done = subprocess.run(
        [sys.executable, __file__, "worker", str(spec_path)],
        env=env,
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
    )
    if done.returncode == 0 and out_path.exists():
        found = json.loads(out_path.read_text())
    else:
        tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
        error = f"exit {done.returncode}: " + " | ".join(tail)
        found = {"rows": {name: {"error": error} for name in spec["rows"]}}
    for result in found["rows"].values():
        result["load_start"] = start_load
    return found


def combined(rounds: list[dict], run: str) -> dict:
    """One library's rounds of a row as one result, marked with its run."""
    out = fair.combined(rounds, fields=("median_s",)) | {"run": run}
    if mins := [x["min_s"] for x in rounds if "min_s" in x]:
        out["min_s"], out["n"] = min(mins), sum(x["n"] for x in rounds if "n" in x)
    return out


def git(*args: str) -> str:
    """The output of a git command run in this repo."""
    cwd = Path(__file__).parent
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def save(path: Path, label: str, rows: dict, versions: dict) -> None:
    """Write the result file, replacing it whole."""
    result = {
        "label": label,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "dascore": versions.get("dascore"),
        "dasrust": versions.get("dasrust"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "rows": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(result, indent=2) + "\n")
    staged.replace(path)


def measure_batch(work: Path, batch: list, args, first: int) -> tuple[dict, list]:
    """
    Each library's rounds of a batch of rows, by row and library, and the
    order the libraries ran in each round.
    """
    who = args.who.split(",")
    found = {row.name: {w: [] for w in who} for row in batch}
    orders = [fair.order(who, first + r) for r in range(args.rounds)]
    for order in orders:
        for each in order:
            spec = {"who": each, "rows": list(found), "budget": args.budget}
            result = run_worker(work, spec)
            args.versions[each.split()[0]] = result.get("version")
            for name, value in result["rows"].items():
                found[name][each].append(value)
    return found, orders


def main():
    """Measure the selected rows in batches, writing the result after each."""
    from rows import ROWS  # noqa: PLC0415 (names only: nothing is set up here)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("label", help="the result's name: bench/results/LABEL.json")
    parser.add_argument(
        "-k", default="", help="only rows whose name contains this, or one of a|b"
    )
    parser.add_argument("--budget", type=float, default=1.0, help="seconds per call")
    parser.add_argument("--rounds", type=int, default=2, help="interleaved rounds")
    parser.add_argument("--who", default=",".join(WHO), help="comma separated")
    args = parser.parse_args()
    args.versions = {}
    run = datetime.now(UTC).isoformat(timespec="seconds")
    path = RESULTS / f"{args.label}.json"
    rows = json.loads(path.read_text())["rows"] if path.exists() else {}
    commit = git("rev-parse", "--short", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    chosen = [r for r in ROWS if any(k in r.name for k in args.k.split("|"))]
    for first in range(0, len(chosen), BATCH):
        batch = chosen[first : first + BATCH]
        with tempfile.TemporaryDirectory() as work:
            found, orders = measure_batch(Path(work), batch, args, first // BATCH)
        for row in batch:
            new = {w: combined(x, run) for w, x in found[row.name].items()}
            rows[row.name] = rows.get(row.name, {}) | new
            rows[row.name].update(order=orders, commit=commit, dirty=dirty)
            if row.earlier is not None:
                rows[row.name]["earlier_s"] = row.earlier
            print(row.name, json.dumps(_shown(rows[row.name])), flush=True)
        order = [x.name for x in ROWS if x.name in rows]
        save(path, args.label, {x: rows[x] for x in [*order, *rows]}, args.versions)


def _shown(row: dict) -> dict:
    """A row's medians, and their ratios to dascore's, for the console."""
    base = row.get("dascore", {}).get("median_s")
    out = {}
    for who, result in row.items():
        if not isinstance(result, dict):
            continue
        if "median_s" in result:
            ratio = f" ({result['median_s'] / base:.2f}x)" if base else ""
            out[who] = f"{result['median_s']:.3g} s{ratio}"
        elif "error" in result:
            out[who] = result["error"][:120]
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        spec = json.loads(Path(sys.argv[2]).read_text())
        Path(spec["out"]).write_text(json.dumps(worker(spec)))
    else:
        main()
