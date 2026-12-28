"""
Seeded patches along (x, t) that hold text along either, and chains of
selections by label with other selections, loads and plans among them. The
patches of a spool are alike in whether x itself is text, which holds no
blank label: dascore plans over neither.
"""

import pickle
import re
import shutil

import dascore
import numpy as np

T0 = np.datetime64("2024-01-01", "ns")
MS = np.timedelta64(1_000_000, "ns")
WORDS = ["", "AA", "AB", "B", "BC", "C", "CAB", "É"]
GLOBS = ["A*", "*B", "?", "*", "[AC]*", "CA?", "[!A]*"]
PATTERNS = ["A", "^A", "B$", "^.$", "", "a"]


def _pick(rng, options):
    options = list(options)
    return options[int(rng.integers(len(options)))]


def _text(rng, n, how):
    """One label throughout, or several in or out of order."""
    out = [_pick(rng, WORDS) for _ in range(n)]
    return np.array({"one": out[:1] * n, "sorted": sorted(out), "any": out}[how])


def _patch(rng, start, how):
    """One patch's coordinates, either text left out at times."""
    n, m = (int(x) for x in rng.integers(2, 6, 2))
    coords = {
        "x": np.arange(n) * 1.0,
        "t": T0 + (start + np.arange(m)) * MS,
        "s": ("x", _text(rng, n, how["s"])),
        "c": ("t", _text(rng, m, how["c"])),
    }
    if how["x"]:
        coords["x"] = np.array(sorted(rng.choice(WORDS[1:], n, replace=False)))
    elif rng.random() < 0.3:
        coords["x"] = coords["x"] ** 2
    return {k: v for k, v in coords.items() if k in "xt" or rng.random() < 0.9}


def _labels(rng, held):
    """What selects labels: some there, others not."""
    a, b = (_pick(rng, held) for _ in range(2))
    kinds = ["one", "one", "list", "array", "glob", "glob", "pattern", "pattern"]
    kinds += ["globs", "set"]
    return {
        "one": _pick(rng, [a, a, a, "ZZZ"]),
        "list": _pick(rng, [[a], [a, b], [a, "ZZZ"], [f"{a}*", b], []]),
        "array": np.array([a, b]),
        "globs": _pick(rng, [list, np.array])([a, _pick(rng, GLOBS)]),
        "set": {a, _pick(rng, GLOBS)},
        "glob": _pick(rng, GLOBS),
        "pattern": re.compile(_pick(rng, PATTERNS), _pick(rng, [0, re.IGNORECASE])),
    }[_pick(rng, kinds)]


def _range(rng, name, end):
    """A range of times or of numbers, at times open."""
    low, high = sorted(int(x) for x in rng.integers(0, end if name == "t" else 6, 2))
    ends = [T0 + x * MS if name == "t" else float(x) for x in (low, high)]
    if rng.random() < 0.5:
        ends[int(rng.integers(2))] = None
    return tuple(ends)


def label_chain(seed: int):
    """A seeded spool's coordinates, where it is, and the steps over it."""
    rng = np.random.default_rng([seed, 13])
    how = {name: _pick(rng, ["one", "one", "sorted", "any"]) for name in "sc"}
    how["x"] = rng.random() < 0.15
    patches, start = [], 0
    for _ in range(int(rng.integers(1, 5))):
        patches.append(_patch(rng, start, how))
        start += len(patches[-1]["t"]) + _pick(rng, [0, 0, 2])
    text = {
        name: [str(x) for p in patches if name in p for x in p[name][1]]
        for name in "sc"
        if any(name in p for p in patches)
    }
    steps = []
    kinds = ["label"] * 5 + ["both", "range", "counted", "load", "sort", "take"]
    for _ in range(int(rng.integers(1, 4))):
        kind = _pick(rng, kinds)
        name, other = (_pick(rng, text or "x"), _pick(rng, "xt"))
        chosen = {name: _labels(rng, text[name])} if text else {}
        if kind == "both":
            chosen[other] = _range(rng, other, start)
        elif kind == "range" or not chosen:
            chosen = {other: _range(rng, other, start)}
        elif kind == "counted":
            chosen = {other: _pick(rng, [(0, 2), (1, None), (-2, None)])}
        steps.append((kind, chosen))
    steps.append((_pick(rng, PLANS), None))
    return patches, ("memory", "directory", "union")[seed % 3], steps


# What a chain ends with.
PLANS = {
    "merge": lambda s: s.chunk(t=None),
    "windows": lambda s: s.chunk(t=2 * MS, keep_partial=True),
    "along x": lambda s: s.chunk(x=None),
    "concatenate": lambda s: s.concatenate(t=None),
    "stack": lambda s: s.concatenate(shot=None),
    "cut": lambda s: s.cut(t=T0 + np.array([[0, 2], [2, 6]]) * MS),
    "doubled": lambda s: s + s,
    "pickled": lambda s: pickle.loads(pickle.dumps(s)),
    "snapped": lambda s: s.snap_coords("t"),
    "gaps": lambda s: s.get_gaps("t"),
    "coverage": lambda s: s.get_coverage("t"),
}


def label_spool(dc, patches, where, root):
    """The patches in memory, in files, or files and the first in memory."""

    def built(lib, coords):
        shape = len(coords["x"]), len(coords["t"])
        data = np.arange(float(np.prod(shape))).reshape(shape)
        return lib.Patch(data=data, coords=coords, dims=("x", "t"))

    if where == "memory":
        return dc.spool([built(dc, x) for x in patches])
    pristine, folder = root / "pristine", root / "files"
    if not pristine.exists():
        pristine.mkdir()
        for k, coords in enumerate(patches):
            built(dascore, coords).io.write(pristine / f"{k}.h5", "DASDAE")
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(pristine, folder)
    files = dc.spool(folder).update(progress=None)
    return files if where == "directory" else files + dc.spool([built(dc, patches[0])])


def _seen(call):
    """What a call gives, or how dascore refuses it."""
    try:
        return call()
    except dascore.exceptions.DASCoreError as error:
        return type(error).__name__, str(error)


def _shown(spool):
    """What a spool says of itself, and the patches it loads."""
    asks = (len, lambda s: s.get_contents(), lambda s: s.unresolved_coords, list)
    return [_seen(lambda ask=ask: ask(spool)) for ask in asks]


def run_label_chain(dc, patches, where, steps, root):
    """Every step of a chain, until one is refused, or leaves no patch."""
    spool, out = label_spool(dc, patches, where, root), []
    for kind, chosen in steps:
        does = {
            "load": lambda s: s.load_coords(),
            "sort": lambda s: s.sort("t"),
            "take": lambda s: s[[-1, 0]],
            "counted": lambda s, x=chosen: s.select(samples=True, **x),
            **PLANS,
        }.get(kind, lambda s, x=chosen: s.select(**x))
        spool = _seen(lambda does=does, s=spool: does(s))
        if not hasattr(spool, "get_contents"):
            return [*out, spool]
        out.append(_shown(spool))
        if any(isinstance(x, tuple) for x in out[-1][:2]) or not out[-1][0]:
            break
    return out
