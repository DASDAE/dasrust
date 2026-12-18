"""
Print the ledger as a markdown table of median times.

The dascore column comes from the newest result; each label's column gives
dasrust's time and its ratio to dascore in the same run, and the last column
the earlier engine's time where it measured the same thing.

    .venv/bin/python bench/summarize.py [LABEL ...]
"""

import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
# raw results are not tracked
UNTRACKED = (
    "Runs stay out of git (bench/ledger.md holds the last ledger's table): "
    "bench/run.py LABEL writes bench/results/LABEL.json."
)


def seconds(value: float) -> str:
    """A duration in the unit that reads best."""
    for unit, scale in (("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if value >= scale:
            return f"{value / scale:.3g} {unit}"
    return f"{value / 1e-9:.3g} ns"


def cell(run: dict | None) -> str:
    """DASRust's time in one run, its ratio to dascore's, and its threads."""
    if run is None:
        return ""
    ours = run.get("dasrust", {}).get("median_s")
    theirs = run.get("dascore", {}).get("median_s")
    if ours is None or theirs is None:
        return "no time"
    threads = run["dasrust"].get("threads")
    return f"{seconds(ours)} ({ours / theirs:.2f}x" + (
        f", {threads}t)" if threads else ")"
    )


def table(results: list[dict]) -> str:
    """The markdown table for results, oldest first."""
    labels = [r["label"] for r in results]
    names = list(dict.fromkeys(n for r in results for n in r["rows"]))
    lines = [
        "| row | dascore | " + " | ".join(labels) + " | earlier engine |",
        "|---" * (len(labels) + 3) + "|",
    ]
    for name in names:
        runs = [r["rows"].get(name) for r in results]
        newest = next(x for x in reversed(runs) if x is not None)
        dascore = newest.get("dascore", {}).get("median_s")
        dascore = "" if dascore is None else seconds(dascore)
        earlier = newest.get("earlier_s")
        earlier = "" if earlier is None else seconds(earlier)
        cells = " | ".join(map(cell, runs))
        lines.append(f"| {name} | {dascore} | {cells} | {earlier} |")
    return "\n".join(lines)


def main():
    """Print the table for the labels given, or for every result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("labels", nargs="*", help="results to show; all by default")
    args = parser.parse_args()
    paths = [RESULTS / f"{x}.json" for x in args.labels]
    paths = paths or sorted(RESULTS.glob("*.json"))
    if missing := [p.name for p in paths if not p.exists()]:
        raise SystemExit(f"No {', '.join(missing)} in bench/results/. {UNTRACKED}")
    if not paths:
        raise SystemExit(f"No results in bench/results/. {UNTRACKED}")
    results = [json.loads(p.read_text()) for p in paths]
    print(table(sorted(results, key=lambda r: r["created"])))


if __name__ == "__main__":
    main()
