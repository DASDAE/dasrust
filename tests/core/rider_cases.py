"""
Seeded spools whose coordinates share a dimension or state an exact grid,
and chains of selections on them.

Each patch has a dimension `x` (integers, floats on a grid exact or
rounded, floats running down, or two runs with a hole between them) with
riders on it: `y` linear, single, integer or irregular, or in another spool
times counted in microseconds, and sometimes `z` running down; and sometimes
a second dimension `time` on a fractional or a nanosecond grid. A chain
selects 1-3 times, by value (one coordinate or `x` and `y` together), by
samples or relative to each patch's ends; a range chain selects up to six
times by value; a plan chain selects up to twice, then plans or reports. The
spool holds the patches in memory, or as DASDAE files dascore writes and
indexes, each library reading its own copy.
"""

import shutil
from fractions import Fraction
from pathlib import Path

import dascore
import numpy as np

START = np.datetime64("2024-01-01", "ns")


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def rider_case(seed: int) -> list[dict]:
    """The specs of a seeded spool's patches."""
    rng = np.random.default_rng([seed, 7])
    xs = ["int", "float", "down", "tenth", "runs"]
    ys = _pick(rng, [["int", "linear", "irregular", "single"], ["micro"]])
    patches = []
    for k in range(int(rng.integers(1, 4))):
        patches.append(
            {
                "n": int(rng.integers(2, 7)),
                "x": (_pick(rng, xs), _pick(rng, [0, 2, 10]) + k),
                "y": _pick(rng, ys) if rng.random() < 0.75 else None,
                "z": bool(rng.random() < 0.3),
                "time": _pick(rng, [None, "fraction", "ns"]),
                "m": int(rng.integers(2, 5)),
                "start": k * 3,
            }
        )
    return patches


def build_patch(dc, spec):
    """One patch of a spec, built with dc."""
    n = spec["n"]
    kind, origin = spec["x"]
    x = {
        "int": (origin + np.arange(n)).astype(np.int64),
        "float": origin + np.arange(n) * 0.5,
        "down": origin - np.arange(n) * 1.0,
        "tenth": origin + np.arange(n) * 0.1,
        "runs": origin + np.arange(n) * 0.5,
    }[kind]
    if kind == "runs" and n > 3:
        runs = x[: n // 2], x[n // 2 :] + 1.25
        x = dc.core.coords.concat_coords(*(dc.get_coord(data=run) for run in runs))
    coords = {"x": x}
    riders = {
        "linear": np.arange(n) * 0.25 + 1.0,
        "int": np.arange(n) * 10,
        "irregular": np.cumsum(np.arange(1, n + 1)) * 1.0,
        "single": (np.arange(n) * 0.1 + 1).astype(np.float32),
        "micro": START.astype("M8[us]") + np.arange(n) * np.timedelta64(1, "ms"),
    }
    if spec["y"]:
        coords["y"] = ("x", riders[spec["y"]])
    if spec["z"]:
        coords["z"] = ("x", np.arange(n)[::-1] * 2.0)
    dims, shape = ("x",), (n,)
    if spec["time"]:
        start = START + np.timedelta64(spec["start"], "s")
        one = {"fraction": Fraction(1, 1024), "ns": np.timedelta64(1, "ms")}
        step = one[spec["time"]]
        coords["time"] = dc.get_coord(start=start, shape=(spec["m"],), step=step)
        dims, shape = ("x", "time"), (n, spec["m"])
    # samples unlike each other, so that a wrong one shows
    data = np.arange(float(np.prod(shape))).reshape(shape)
    return dc.Patch(data=data, coords=coords, dims=dims)


def _values(patches) -> dict:
    """Each coordinate's values in each patch, as dascore builds them."""
    out: dict = {}
    for spec in patches:
        patch = build_patch(dascore, spec)
        for name in patch.coords.coord_map:
            out.setdefault(name, []).append(patch.get_array(name))
    return out


def _bounds(rng, values):
    """A range over some values: open, inside, or one value."""
    values = sorted(values)
    lo, mid, hi = values[0], values[len(values) // 2], values[-1]
    pairs = [(lo, mid), (mid, hi), (None, mid), (mid, None), (lo, hi), (mid, mid)]
    return _pick(rng, pairs)


def _relative(rng, values):
    if values[0].dtype.kind == "M":
        ms = np.timedelta64(1, "ms")
        return _pick(rng, [(ms, None), (None, -ms), (ms, 2 * ms)])
    return _pick(rng, [(0.5, None), (None, -0.5), (1, 2), (0.25, 1.0)])


def rider_chain(seed: int):
    """A seeded spool's specs and 1-3 selections on it."""
    patches = rider_case(seed)
    values = _values(patches)
    rng = np.random.default_rng([seed, 8])
    steps = []
    for _ in range(int(rng.integers(1, 4))):
        name = _pick(rng, ["x", "y", "time", "x+y"])
        hows = ["value"] if name == "x+y" else ["value", "value", "samples", "relative"]
        how = _pick(rng, hows)
        if how == "samples":
            ends = _pick(rng, [(1, None), (None, -1), (1, 3), (0, 2), (-2, None)])
            steps.append(({name: ends}, {"samples": True}))
        elif how == "relative" and name in values:
            steps.append(({name: _relative(rng, values[name])}, {"relative": True}))
        elif chosen := {
            one: _bounds(rng, list(_pick(rng, values[one])))
            for one in name.split("+")
            if one in values
        }:
            steps.append((chosen, {}))
    return patches, steps


def range_chain(seed: int, length: int = 6):
    """A seeded spool's specs and up to `length` value ranges on it."""
    patches = rider_case(seed)
    values = _values(patches)
    rng = np.random.default_rng([seed, 9])
    steps = []
    for _ in range(length):
        names = _pick(rng, ["x", "y", "time", "x+y"]).split("+")
        chosen = {
            one: _bounds(rng, list(_pick(rng, values[one])))
            for one in names
            if one in values
        }
        if chosen:
            steps.append((chosen, {}))
    return patches, steps


def materialize(patches, root: Path) -> dict:
    """The patches' DASDAE files, indexed by dascore, a copy per library."""
    source = root / "dascore"
    source.mkdir(parents=True)
    for i, spec in enumerate(patches):
        dascore.write(build_patch(dascore, spec), source / f"p{i}.h5", "DASDAE")
    dascore.spool(source).update(progress=None)
    shutil.copytree(source, root / "dasrust")
    return {"dascore": source, "dasrust": root / "dasrust"}


def seen(spool):
    """What a spool shows: its length, contents and patches."""
    return len(spool), spool.get_contents(), list(spool)


def run_rider_chain(dc, patches, steps, paths=None):
    """
    Build the spool with dc, of `paths` where given, and select along the
    chain; every step's result.
    """
    if paths is None:
        spool = dc.spool([build_patch(dc, spec) for spec in patches])
    else:
        spool = dc.spool(paths[dc.__name__])
    out = [seen(spool)]
    for selectors, kwargs in steps:
        spool = spool.select(**selectors, **kwargs)
        out.append(seen(spool))
    return out


def plan_chain(seed: int):
    """A seeded spool's specs, up to two selections, and 1-2 plans on it."""
    patches, steps = rider_chain(seed)
    values = _values(patches)
    rng = np.random.default_rng([seed, 10])
    plans = []
    for _ in range(int(rng.integers(1, 3))):
        dim = _pick(rng, [x for x in ("x", "x", "time") if x in values])
        labels = np.sort(_pick(rng, values[dim]))
        length = (labels[1] - labels[0]) * _pick(rng, [1, 2, 3])
        window = labels[len(labels) // 3], labels[-1 - len(labels) // 4]
        plan = _pick(rng, [*PLANS, "chunk", *REPORTS])
        plans.append((plan, dim, length, window))
        if plan in REPORTS:
            break
    return patches, steps[:2], plans


# each of a spool, a dimension, a length along it and a window of it
PLANS = {
    "chunk": lambda s, dim, length, _: s.chunk(**{dim: length}, **DROP),
    "partial": lambda s, dim, length, _: s.chunk(
        **{dim: length}, keep_partial=True, **DROP
    ),
    "overlap": lambda s, dim, length, _: s.chunk(
        **{dim: 2 * length}, overlap=length, **DROP
    ),
    "merge": lambda s, dim, length, _: s.chunk(**{dim: None}, **DROP),
    "concatenate": lambda s, dim, length, _: s.concatenate(**{dim: None}),
    "cut": lambda s, dim, _, window: s.cut(**{dim: np.array([window])}),
}
REPORTS = {
    "gaps": lambda s, dim, *_: s.get_gaps(dim=dim, **DROP),
    "coverage": lambda s, dim, *_: s.get_coverage(dim=dim, **DROP),
}
DROP = {"on_missing_dim": "drop"}


def run_plan_chain(dc, patches, steps, plans, paths=None):
    """Select along the chain, then plan; what each plan gives."""
    if paths is None:
        spool = dc.spool([build_patch(dc, spec) for spec in patches])
    else:
        spool = dc.spool(paths[dc.__name__])
    for selectors, kwargs in steps:
        spool = spool.select(**selectors, **kwargs)
    out = []
    for plan, *of in plans:
        if plan in REPORTS:
            out.append(REPORTS[plan](spool, *of))
            break
        spool = PLANS[plan](spool, *of)
        out.append(seen(spool))
    return out
