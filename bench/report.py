"""
The benchmark results judged by the plan's rules, group by group, and the
dashboard's CSVs.

The rules (docs/plan.md, phase B): a row is won when dasrust's median is
under 0.95x the contender's in two interleaved runs: here the ratio of the
medians over the rounds is under 0.95, and so is the ratio in at least two
paired rounds, all from one run of the driver. At one thread dasrust must not
lose to dascore, losing being the same rule turned round. A row whose
libraries' outputs differ, or where dasrust has no time (or a failed round)
and the contender has one, is not won. Exempt by name: rows running
dascore's processing code on both sides (until K), and rows dasrust reads
through dascore's FiberIO (until D6). A row reading over about 1 GB with a
round started at a load over 2 is refused. Rows with one round, or whose
libraries came from different runs, are not judged. The contenders are
dascore, and in the lazy comparison xdas at its best (the quickest of its
arrays, or scans, at each row). Value checks that failed are listed first.

Each group (priority operations first, then catalog, readers, lazy,
coordinates and patches, processing) lists every row not won, with first
and second calls side by side where both are recorded, the one-thread
losses, the rows whose libraries' outputs differ, the refused and exempt
rows by name, and its geomean as a footnote.

    .venv/bin/python bench/report.py [--ledger LABEL] [--previous LABEL] \
        [--csv DIR]

With --csv the dashboard's datasets are written to DIR: scaling.csv,
fits.csv, ledger.csv, suite.csv and lazy.csv, their earlier columns first.
"""

import argparse
import csv
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import fair
from rows import GATE

RESULTS = Path(__file__).parent / "results"
# raw results are not tracked
UNTRACKED = (
    "Runs stay out of git (bench/ledger.md holds the last ledger's table): "
    "bench/run.py LABEL writes bench/results/LABEL.json."
)
WIN = 0.95
GROUPS = (
    "priority operations",
    "catalog",
    "readers",
    "lazy",
    "coordinates and patches",
    "processing",
)
GIB = 2**30

# Exempt until K: the ledger's rows timing dascore's processing on both sides.
PROCESSING = {f"{name} on the example patch" for name in GATE} | {
    "dft then idft on the example patch",
    "dft then idft with six coordinates",
    "lazy patch pass_filter read, dascore's lazy patch loaded",
}
# Exempt until D6: files of formats dasrust reads through dascore's FiberIO.
FIBERIO = ("sintela_protobuf",)
READER_FORMATS = (
    "DASDAE", "PRODML", "Febus", "Terra15", "OptoDAS", "Silixa", "TDMS",
    "SEG-Y", "AP Sensing", "Neubrex", "GDR", "ODH4", "Nokia", "H5Simple",
    "DASHDF5", "SAC",
)  # fmt: skip
WHO_NAMES = {
    "dasrust 1t": "dasrust 1 thread",
    "xdas tiles": "xdas TileArray",
    "xdas vds": "xdas VirtualStack",
    "xdas tiles serial": "xdas TileArray, serial scan",
    "xdas vds serial": "xdas VirtualStack, serial scan",
}


@dataclass
class Line:
    """One comparison of dasrust with a contender, round by round."""

    source: str
    name: str
    group: str
    contender: str
    ours: list
    theirs: list
    one: list = field(default_factory=list)
    exempt: str = ""
    refused: str = ""
    again: str = ""
    differs: bool = False
    missing: str = ""
    apart: bool = False

    @property
    def rule(self) -> str:
        """
        won; not won; exempt; refused; not judged (one round, or not run
        together); or no contender.
        """
        if self.exempt:
            return "exempt"
        if not _timed(self.theirs):
            return "no contender"
        if self.missing or self.differs:
            return "not won"
        if self.refused:
            return "refused"
        if self.apart or len(_ratios(self.ours, self.theirs)) < 2:
            return "not judged"
        return "won" if beats(self.ours, self.theirs) else "not won"

    @property
    def one_loses(self) -> bool | None:
        """Whether dasrust at one thread loses to dascore; None if not known."""
        if self.contender != "dascore" or len(_ratios(self.one, self.theirs)) < 2:
            return None
        return beats(self.theirs, self.one)


def _timed(values: list) -> list[float]:
    """The rounds that have a time."""
    return [x for x in values if x]


def _ratios(ours: list, theirs: list) -> list[float]:
    """The ratios of paired rounds that both have a time."""
    return [a / b for a, b in zip(ours, theirs, strict=False) if a and b]


def ratio(ours: list, theirs: list) -> float | None:
    """DASRust's median over the contender's, over the rounds with a time."""
    if not _timed(ours) or not _timed(theirs):
        return None
    return statistics.median(_timed(ours)) / statistics.median(_timed(theirs))


def beats(ours: list, theirs: list) -> bool:
    """The ratio of medians under WIN, and at least two paired rounds."""
    r = ratio(ours, theirs)
    paired = sum(x < WIN for x in _ratios(ours, theirs))
    return r is not None and r < WIN and paired >= 2


def geomean(values) -> float | None:
    """The geometric mean, or None for no values."""
    values = [x for x in values if x]
    if not values:
        return None
    return math.exp(statistics.fmean(math.log(x) for x in values))


def _runs(result: dict | None, field_: str) -> list:
    """A result's per-round values of a field, or its one value."""
    if not result or field_ not in result:
        return []
    return result.get(f"{field_}_rounds") or [result[field_]]


def _together(*results) -> bool:
    """Whether the results came from one run of their driver."""
    return len({(r or {}).get("run") for r in results}) <= 1


def _loads(result: dict | None) -> list[float]:
    """The loads its rounds started at."""
    loads = (result or {}).get("load_start", [])
    return [x for x in (loads if isinstance(loads, list) else [loads]) if x]


def _missing(result: dict | None, field_: str) -> str:
    """Why dasrust's result has no time or a failed round, if so."""
    result = result or {}
    if "error" in result or field_ not in result:
        return result.get("error") or result.get("skipped") or "not run"
    return ""


def _refused(*results) -> str:
    """
    Why a row reading over fair.LARGE_BYTES is refused, if one of its
    rounds started on a busy box.
    """
    if max((r or {}).get("read_bytes", 0) for r in results) <= fair.LARGE_BYTES:
        return ""
    loads = [x for r in results for x in _loads(r)]
    if loads and max(loads) > fair.MAX_LOAD:
        return f"a round started at load {max(loads)}"
    return ""


# The ledger.


def ledger_group(name: str) -> str:
    """A ledger row's rule group."""
    if name in PROCESSING:
        return "processing"
    if name.startswith(READER_FORMATS):
        if name.endswith(("spool fill", "merged read")) or "spool[i]" in name:
            return "priority operations"
        return "readers"
    if name.startswith("lazy"):
        return "lazy"
    catalog = ("chunk50k", "q20k", "memory 5k", "update", "walk", "dir 3k", "mixed")
    return "catalog" if name.startswith(catalog) else "coordinates and patches"


def dashboard_group(name: str) -> str:
    """A ledger row's group on the dashboard, as it has always been."""
    for prefixes, group in (
        (READER_FORMATS, "Readers"),
        (("lazy",), "Lazy arrays"),
        (("chunk50k",), "Chunking and gaps"),
        (("q20k", "memory 5k"), "Spool queries"),
        (("update", "walk", "dir 3k", "mixed-format"), "Index updates"),
    ):
        if name.startswith(prefixes):
            return group
    if " on the example patch" in name or name.startswith("dft then idft"):
        return "Processing"
    if name.startswith(("get_example_patch", "Patch(")):
        return "Patches"
    return "Coordinates"


def ledger_lines(result: dict) -> list[Line]:
    """The ledger's comparisons, dasrust with dascore."""
    lines = []
    for name, row in result["rows"].items():
        lines.append(
            Line(
                "ledger",
                name,
                ledger_group(name),
                "dascore",
                _runs(row.get("dasrust"), "median_s"),
                _runs(row.get("dascore"), "median_s"),
                _runs(row.get("dasrust 1t"), "median_s")
                if _together(row.get("dasrust 1t"), row.get("dascore"))
                else [],
                exempt="dascore's processing on both sides"
                if name in PROCESSING
                else "",
                missing=_missing(row.get("dasrust"), "median_s"),
                apart=not _together(row.get("dasrust"), row.get("dascore")),
            )
        )
    return [x for x in lines if x.theirs]


def ledger_csv(result: dict, previous: dict | None) -> list[dict]:
    """The ledger's dashboard rows."""
    lines = {x.name: x for x in ledger_lines(result)}
    out = []
    for name, row in result["rows"].items():
        ours, theirs = row.get("dasrust", {}), row.get("dascore", {})
        one = row.get("dasrust 1t", {})
        line = lines.get(name) or Line("ledger", name, ledger_group(name), "", [], [])
        r = ratio(line.ours, line.theirs)
        before = (previous or {}).get("rows", {}).get(name)
        out.append(
            {
                "row": name,
                "group": dashboard_group(name),
                "dasrust_ms": _ms(ours.get("median_s")),
                "dascore_ms": _ms(theirs.get("median_s")),
                "ratio": _sig(r, 3),
                "previous_ratio": _sig(
                    ratio(
                        _runs((before or {}).get("dasrust"), "median_s"),
                        _runs((before or {}).get("dascore"), "median_s"),
                    ),
                    3,
                ),
                "verdict": _verdict(r),
                "dasrust_1t_ms": _ms(one.get("median_s")),
                "ratio_1t": _sig(ratio(line.one, line.theirs), 3),
                "rule": line.rule,
                "one_thread_loses": line.one_loses,
                "rule_group": line.group,
            }
        )
    return out


# The scaling run.


def scaling_group(row: dict) -> str:
    """A scaling row's rule group."""
    if row["part"] in ("ops", "realistic") or row["op"].endswith("loading"):
        return "priority operations"
    return "catalog"


def _scaling_key(row: dict) -> tuple:
    return (row["part"], row["op"], row["n"], row["fill"])


def scaling_lines(data: dict) -> list[Line]:
    """The scaling run's comparisons, dasrust with dascore, size by size."""
    by_key: dict[tuple, dict[str, dict]] = {}
    for row in data["rows"]:
        by_key.setdefault(_scaling_key(row), {})[row["lib"]] = row
    lines = []
    for (part, op, n, fill), libs in by_key.items():
        ours, theirs = libs.get("dasrust") or {}, libs.get("dascore") or {}
        one = libs.get("dasrust 1t")
        if "first_s" not in theirs:
            continue
        again = ""
        if ours.get("again_s") and theirs.get("again_s"):
            again = f"again {_time(ours['again_s'])} against {_time(theirs['again_s'])}"
        lines.append(
            Line(
                "scaling",
                f"{part} | {op} | {fill} | n={n:,}",
                scaling_group(theirs),
                "dascore",
                _runs(ours, "first_s"),
                _runs(theirs, "first_s"),
                _runs(one, "first_s") if _together(one, theirs) else [],
                refused=_refused(*libs.values()),
                again=again,
                differs=any(x.get("agrees") is False for x in libs.values()),
                missing=_missing(ours, "first_s"),
                apart=not _together(ours, theirs),
            )
        )
    return lines


def scaling_csv(data: dict) -> tuple[list[dict], list[dict]]:
    """The scaling run's rows and fits, as the dashboard takes them."""
    judged = {
        line.name: line for line in scaling_lines(data) if line.contender == "dascore"
    }
    rows = []
    for r in data["rows"]:
        line = judged.get(f"{r['part']} | {r['op']} | {r['fill']} | n={r['n']:,}")
        mine = r["lib"] != "dascore" and line is not None
        ours = (line.one if r["lib"] == "dasrust 1t" else line.ours) if mine else []
        rows.append(
            {
                "part": r["part"],
                "op": r["op"],
                "n": r["n"],
                "lib": r["lib"],
                "fill": r.get("fill", ""),
                "seconds": _sig(r.get("first_s")),
                "again_seconds": _sig(r.get("again_s")),
                "peak_gib": _sig(r["peak_rss"] / GIB, 3) if r.get("peak_rss") else "",
                "patches_per_s": _sig(r.get("patches_per_s")),
                "mb_per_s": _sig(r.get("mb_per_s")),
                "index_mb": _sig(r["index_bytes"] / 1e6, 3)
                if r.get("index_bytes")
                else "",
                "not_run": r.get("skipped") or r.get("error") or "",
                "rounds": len(_runs(r, "first_s")),
                "ratio": _sig(ratio(ours, line.theirs), 3) if mine else "",
                "rule": _rule_of(r["lib"], line) if mine else "",
                "agrees": r.get("agrees", ""),
                "rule_group": scaling_group(r),
            }
        )
    fits = []
    for key, f in data.get("fits", {}).items():
        part, op, lib, *fill = [x.strip() for x in key.split("|")]
        sizes = f["sizes"]
        fits.append(
            {
                "part": part,
                "op": op,
                "lib": lib,
                "sizes": f"{sizes[0]:.0e} to {sizes[-1]:.0e}".replace("e+0", "e"),
                "largest_n": sizes[-1],
                "time_slope": f.get("first_s_slope"),
                "seconds_at_1e7": _sig(f.get("first_s_at_1e7")),
                "gib_at_1e7_fit": _gib(f.get("peak_rss_at_1e7")),
                "gib_at_1e7_linear": _gib(f.get("peak_rss_linear_at_1e7")),
                "index_gib_at_1e7": _gib(f.get("index_bytes_at_1e7")),
                "flag": "yes" if f.get("flag") else "no",
                "fill": fill[0] if fill else "",
            }
        )
    return rows, fits


def _rule_of(lib: str, line: Line) -> str:
    """The rule a dasrust row of a line meets: its own, or the one-thread rule."""
    if lib == "dasrust 1t":
        loses = line.one_loses
        return "not known" if loses is None else ("loses" if loses else "does not lose")
    return line.rule


# The lazy-array comparison.


def _lazy_key(row: dict) -> tuple:
    return (row["group"], row["op"], row["shape"], row["n"])


def lazy_lines(data: dict) -> list[Line]:
    """
    The lazy comparison's rows, dasrust with dascore and with xdas at its best
    (its quickest array or scan at that row).
    """
    by_key: dict[tuple, dict[str, dict]] = {}
    for row in data["rows"]:
        by_key.setdefault(_lazy_key(row), {})[row["who"]] = row
    lines = []
    for (group, op, shape, n), who in by_key.items():
        ours = who.get("dasrust") or {}
        xdas = [r for w, r in who.items() if w.startswith("xdas") and "first_s" in r]
        best = min(xdas, key=lambda r: r["first_s"], default=None)
        for contender in (who.get("dascore"), best):
            if not contender or "first_s" not in contender:
                continue
            one = who.get("dasrust 1t")
            lines.append(
                Line(
                    "lazy",
                    f"{group} | {op} | {shape} | n={n:,}",
                    "priority operations" if group == "directory" else "lazy",
                    contender["who"],
                    _runs(ours, "first_s"),
                    _runs(contender, "first_s"),
                    _runs(one, "first_s") if _together(one, contender) else [],
                    refused=_refused(*who.values()),
                    missing=_missing(ours, "first_s"),
                    apart=not _together(ours, contender),
                )
            )
    return lines


def lazy_csv(data: dict) -> list[dict]:
    """
    The lazy comparison's rows, as the dashboard takes them. A contender's
    ratio is dasrust's time over its own, and its rule dasrust's against it
    where it is the contender judged; dasrust at one thread's is its time over
    dascore's, and whether it loses.
    """
    judged = {(x.name, x.contender): x for x in lazy_lines(data)}
    dasrust = {_lazy_key(r): r for r in data["rows"] if r["who"] == "dasrust"}
    out = []
    for r in data["rows"]:
        name = f"{r['group']} | {r['op']} | {r['shape']} | n={r['n']:,}"
        status = "ok" if "first_s" in r else "unsupported"
        if "skipped" in r or "error" in r:
            status = "not run"
        r_ratio, rule = None, ""
        if r["who"] == "dasrust 1t" and (line := judged.get((name, "dascore"))):
            r_ratio, rule = ratio(line.one, line.theirs), _rule_of("dasrust 1t", line)
        elif line := judged.get((name, r["who"])):
            r_ratio, rule = ratio(line.ours, line.theirs), line.rule
        elif r["who"] != "dasrust" and "first_s" in r:
            ours = dasrust.get(_lazy_key(r), {})
            r_ratio = ratio(_runs(ours, "first_s"), _runs(r, "first_s"))
        out.append(
            {
                "group": r["group"],
                "op": r["op"],
                "shape": r["shape"],
                "n": r["n"],
                "who": WHO_NAMES.get(r["who"], r["who"]),
                "seconds": _sig(r.get("first_s")),
                "mb_per_s": _sig(r.get("mb_per_s")),
                "peak_gib": _sig(r["peak_rss"] / GIB, 3) if r.get("peak_rss") else "",
                "bytes_per_member": _sig(r.get("bytes_per_member"), 3),
                "status": status,
                "why": r.get("unsupported") or r.get("skipped") or r.get("error", ""),
                "note": r.get("note", ""),
                "rounds": len(_runs(r, "first_s")),
                "ratio": _sig(r_ratio, 3),
                "rule": rule,
                "rule_group": "priority operations"
                if r["group"] == "directory"
                else "lazy",
            }
        )
    return out


# dascore's suite.


def suite_group(uri: str, row: dict) -> str:
    """A suite benchmark's rule group."""
    if row["kind"] == "same code: processing":
        return "processing"
    file = row["file"]
    if "spool" in file and any(x in uri for x in ("merge", "iterate", "chunk")):
        return "priority operations"
    if "Keyed" in uri:
        return "priority operations"
    groups = {"spool": "catalog", "lookup": "catalog", "io": "readers", "lazy": "lazy"}
    for word, group in groups.items():
        if word in file:
            return group
    return "coordinates and patches"


def _suite_exempt(uri: str, row: dict) -> str:
    """Why a suite benchmark is exempt, if it is."""
    if row["kind"] == "same code: processing":
        return "dascore's processing on both sides"
    if row["kind"].startswith("same code"):
        return f"{row['kind'].removeprefix('same code: ')}: no dasrust code timed"
    if any(x in uri for x in FIBERIO):
        return "read through dascore's FiberIO"
    return ""


def suite_lines(data: dict) -> list[Line]:
    """The suite run with dasrust swapped in, each benchmark beside dascore's."""
    return [
        Line(
            "suite",
            uri,
            suite_group(uri, row),
            "dascore",
            row.get("dasrust_runs_s", []),
            row.get("dascore_runs_s", []),
            row.get("dasrust_1t_runs_s", []),
            exempt=_suite_exempt(uri, row),
            missing="" if row.get("dasrust_runs_s") else "no dasrust run",
        )
        for uri, row in data["benchmarks"].items()
        if row.get("dascore_runs_s")
    ]


def suite_csv(data: dict) -> list[dict]:
    """The suite's rows, as the dashboard takes them."""
    files = {
        "test_spool_benchmarks.py": "spool",
        "test_io_benchmarks.py": "io",
        "test_patch_benchmarks.py": "patch",
        "test_lookup_benchmarks.py": "lookup",
        "test_lazy_array_benchmarks.py": "lazy array",
        "test_import_benchmarks.py": "import",
    }
    out = []
    lines = {x.name: x for x in suite_lines(data)}
    for uri, b in data["benchmarks"].items():
        line = lines.get(uri) or Line("suite", uri, suite_group(uri, b), "", [], [])
        out.append(
            {
                "benchmark": uri.partition("::")[2],
                "file": files.get(b["file"], b["file"]),
                "timed_code": "dascore's own" if b["kind"] != "dasrust" else "dasrust",
                "kind": b["kind"],
                "dasrust_ms": _ms(b.get("dasrust_s")),
                "dascore_ms": _ms(b.get("dascore_s")),
                "ratio": _sig(b.get("ratio"), 3),
                "dasrust_1t_ms": _ms(b.get("dasrust_1t_s")),
                "ratio_1t": _sig(b.get("ratio_1t"), 3),
                "rule": line.rule,
                "one_thread_loses": line.one_loses,
                "rule_group": line.group,
            }
        )
    return out


# Printing and writing.


def _sig(value, digits: int = 4):
    """A number to `digits` significant figures, or blank."""
    return "" if value is None else float(f"{value:.{digits}g}")


def _ms(seconds):
    return _sig(None if seconds is None else seconds * 1e3)


def _gib(value):
    return _sig(value / GIB, 3) if value else ""


def _time(seconds: float) -> str:
    """A duration in the unit that reads best."""
    for unit, scale in (("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds / 1e-9:.3g} ns"


def _verdict(r: float | None) -> str:
    """The dashboard's verdict on one ratio."""
    if r is None:
        return ""
    return "faster" if r < WIN else ("level" if r <= 1 / WIN else "slower")


def _described(line: Line) -> str:
    """A line not won: its ratio, the rounds' ratios, the one-thread ratio."""
    text = f"{line.source} | {line.name} vs {line.contender}: "
    if line.missing:
        return text + f"dasrust has no time ({line.missing[:160]})"
    rounds = ", ".join(f"{x:.2f}x" for x in _ratios(line.ours, line.theirs))
    text += f"{ratio(line.ours, line.theirs):.2f}x (rounds {rounds})"
    if line.contender == "dascore" and (one := ratio(line.one, line.theirs)):
        text += f"; 1 thread {one:.2f}x"
    return text + (f"; {line.again}" if line.again else "")


def report(lines: list[Line]) -> None:
    """Print each group's rows not won and its footnotes."""
    for group in GROUPS:
        mine = [x for x in lines if x.group == group]
        if not mine:
            continue
        rules = [x.rule for x in mine]
        counts = ", ".join(f"{rules.count(r)} {r}" for r in dict.fromkeys(rules))
        print(f"\n## {group} ({len(mine)} comparisons: {counts})\n")
        sections = {
            "Not won": [_described(x) for x in mine if x.rule == "not won"],
            "Not judged: one round, or not run together": [
                _described(x) for x in mine if x.rule == "not judged"
            ],
            "One thread loses to dascore": [
                _described(x) for x in mine if x.one_loses and not x.exempt
            ],
            "Outputs differ between the libraries": [
                f"{x.source} | {x.name}" for x in mine if x.differs
            ],
            "Refused": [
                f"{x.source} | {x.name}: {x.refused}" for x in mine if x.refused
            ],
            "Exempt": sorted(
                {f"{x.source} | {x.name}: {x.exempt}" for x in mine if x.exempt}
            ),
        }
        for title, items in sections.items():
            if items:
                print(f"{title}:")
                print("\n".join(f"- {x}" for x in items))
        notes = []
        for family in sorted({x.contender.split()[0] for x in mine}):
            pairs = [x for x in mine if x.contender.split()[0] == family]
            pairs = [x for x in pairs if not x.exempt]
            if g := geomean(ratio(x.ours, x.theirs) for x in pairs):
                notes.append(f"{g:.3f} against {family} over {len(pairs)}")
        ones = [x for x in mine if x.contender == "dascore" and x.one and not x.exempt]
        if g := geomean(ratio(x.one, x.theirs) for x in ones):
            notes.append(f"{g:.3f} at one thread against dascore over {len(ones)}")
        if notes:
            print(f"\nFootnote, geomean of dasrust's ratio: {'; '.join(notes)}.")


def failed_checks(scaling: dict | None, lazy: dict | None) -> list[str]:
    """The value checks run before timing that did not pass, by name."""
    out = []
    for label, found in (scaling or {}).get("check", {}).items():
        out += [f"scaling | {label} | {k}" for k, ok in found["same"].items() if not ok]
    for label, found in (lazy or {}).get("check", {}).items():
        bad = [k for k, v in found.items() if v is False or k == "error"]
        out += [f"lazy | {label} | {k}" for k in bad]
    return out


def write(folder: Path, name: str, rows: list[dict]) -> None:
    """A CSV of rows, columns in their first row's order."""
    if not rows:
        return
    with open(folder / name, "w", newline="") as fi:
        writer = csv.DictWriter(fi, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def newest_ledger() -> str | None:
    """The label of the newest ledger result."""
    found = []
    for path in RESULTS.glob("*.json"):
        data = json.loads(path.read_text())
        if "label" in data and isinstance(data.get("rows"), dict):
            found.append((data["created"], data["label"]))
    return max(found)[1] if found else None


def main():
    """Print the report, and write the CSVs if asked."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--ledger", help="the ledger's label; the newest by default")
    parser.add_argument("--previous", help="an earlier ledger, for previous_ratio")
    parser.add_argument("--csv", type=Path, help="a folder for the dashboard's CSVs")
    args = parser.parse_args()
    label = args.ledger or newest_ledger()
    ledger = _read(f"{label}.json") if label else None
    previous = _read(f"{args.previous}.json") if args.previous else None
    # a run asked for by name must be there
    for name, data in ((args.ledger, ledger), (args.previous, previous)):
        if name and data is None:
            raise SystemExit(f"No bench/results/{name}.json. {UNTRACKED}")
    scaling, lazy = _read("scaling.json"), _read("lazy-compare.json")
    suite = _read("dascore-suite.json")
    if not any((ledger, scaling, lazy, suite)):
        raise SystemExit(f"No results in bench/results/. {UNTRACKED}")
    lines = []
    for data, make in (
        (ledger, ledger_lines),
        (scaling, scaling_lines),
        (lazy, lazy_lines),
        (suite, suite_lines),
    ):
        lines += make(data) if data else []
    print(f"# Benchmarks by the plan's rules (ledger: {label})")
    if failed := failed_checks(scaling, lazy):
        print("\nValue checks that failed:")
        print("\n".join(f"- {x}" for x in failed))
    report(lines)
    if args.csv is None:
        return
    args.csv.mkdir(parents=True, exist_ok=True)
    if ledger:
        write(args.csv, "ledger.csv", ledger_csv(ledger, previous))
    if scaling:
        rows, fits = scaling_csv(scaling)
        write(args.csv, "scaling.csv", rows)
        write(args.csv, "fits.csv", fits)
    if lazy:
        write(args.csv, "lazy.csv", lazy_csv(lazy))
    if suite:
        write(args.csv, "suite.csv", suite_csv(suite))


if __name__ == "__main__":
    main()
