"""
Seeded patches along (channel, time) whose channels, and what rides them,
are equal, or differ inside or outside of what a selection leaves; one or two
selections; and the plans made after them.
"""

import shutil

import dascore
import numpy as np

T0 = np.datetime64("2024-01-01", "ns")
MS = np.timedelta64(1_000_000, "ns")
LABELS = {
    "int": lambda k: k,
    "float": lambda k: k * 0.1,
    "single": lambda k: (k * 0.1).astype("float32"),
    "third": lambda k: 5 + k / 3,
    "falling": lambda k: (20 - k) * 0.5,
    "uneven": lambda k: k + (k % 3) * 0.25,
    "uneven single": lambda k: (k + (k % 3) * 0.1).astype("float32"),
    "times": lambda k: T0 + (k * 7 + k % 2) * 1000 * MS,
    "even times": lambda k: T0 + k * 3000 * MS,
    "text": lambda k: np.array([f"S{x + 5:02d}" for x in k]),
}
RIDERS = {
    "even": lambda x: x * 2 + 1,
    "uneven": lambda x: x**2,
    "falling": lambda x: 100 - x,
    "text": lambda x: np.array([f"r{round(3 * v):03d}" for v in x]),
}


def _pick(rng, options):
    options = list(options)
    return options[int(rng.integers(len(options)))]


def _nudged(rng, labels, by):
    """The labels with one of them, where they are numbers, moved by a little."""
    if labels.dtype.kind != "f":
        return labels
    out = labels.copy()
    out[int(rng.integers(len(out)))] += by
    return out


def _patch(rng, kind, riders, n, start):
    """One patch's coordinates: channels longer, earlier or otherwise unlike
    the others' at times.
    """
    change = _pick(rng, [None, None, "longer", "earlier", "one"])
    first = -int(rng.integers(1, 3)) if change == "earlier" else 0
    k = np.arange(first, n + int(rng.integers(1, 4)) * (change == "longer"))
    channel = LABELS[kind](k)
    if change == "one":
        channel = _nudged(rng, channel, 0.02)
    coords = {"channel": channel}
    for name, how in riders.items():
        if rng.random() < 0.9:
            values = np.round(RIDERS[how](k * 1.0), 6) if how != "text" else None
            values = RIDERS[how](k * 1.0) if values is None else values
            changed = rng.random() < 0.25
            coords[name] = _nudged(rng, values, 0.125) if changed else values
    time = T0 + (start + np.arange(int(rng.integers(6, 12)))) * 100 * MS
    return {**coords, "time": time}


def _between(rng, values):
    """Two bounds, at labels or between them, at times an open one."""
    values = np.sort(np.unique(values))
    low, high = sorted(int(x) for x in rng.integers(0, len(values), 2))
    ends = [values[low], values[high]]
    if values.dtype.kind == "f" and rng.random() < 0.5:
        ends[0] -= (values[1] - values[0]) / 2
    if rng.random() < 0.25:
        ends[int(rng.integers(2))] = None
    return tuple(ends)


def _selection(rng, coords):
    """A selection by the channels or by what rides them, or of times too."""
    names = [x for x in coords if x != "time" and coords[x].dtype.kind not in "US"]
    how = _pick(rng, ["range", "range", "range", "samples", "picked", "relative"])
    if how == "picked":
        kept = np.sort(rng.choice(6, 3, replace=False))
        return {"channel": kept, "samples": True}
    low = int(rng.integers(0, 4))
    if how == "samples" or not names:
        name = _pick(rng, [x for x in coords if x != "time"])
        return {name: (low, low + int(rng.integers(2, 6))), "samples": True}
    if how == "relative" and "channel" in names:
        step = abs(coords["channel"][1] - coords["channel"][0])
        return {"channel": (step * low, -step), "relative": True}
    out = {name: _between(rng, coords[name]) for name in [_pick(rng, names)]}
    if rng.random() < 0.3:
        out["time"] = _between(rng, coords["time"])
    return out


PLANS = {
    "merge": lambda s, _: s.chunk(time=None),
    "drop": lambda s, _: s.chunk(time=None, conflict="drop"),
    "first": lambda s, _: s.chunk(time=None, conflict="keep_first"),
    "windows": lambda s, n: s.chunk(time=n * 100 * MS),
    "partial": lambda s, n: s.chunk(time=n * 100 * MS, keep_partial=True),
    "concatenate": lambda s, _: s.concatenate(time=None),
    "stack": lambda s, _: s.concatenate(shot=None),
    "cut": lambda s, n: s.cut(time=T0 + np.array([[1, 9 + n], [9, 20 * n]]) * 100 * MS),
    "fill": lambda s, n: s.fill_gaps(time=n * 100 * MS),
    "channels": lambda s, _: s.chunk(channel=None, on_missing_dim="drop"),
    "gaps": lambda s, _: s.get_gaps(),
    "coverage": lambda s, _: s.get_coverage(),
}


def cut_chain(seed: int):
    """A seeded spool's coordinates, where it is, its selections and plans."""
    rng = np.random.default_rng([seed, 11])
    kind, n = _pick(rng, LABELS), int(rng.integers(6, 12))
    riders = {f"r{j}": _pick(rng, RIDERS) for j in range(int(rng.integers(0, 3)))}
    patches, start = [], 0
    for _ in range(int(rng.integers(2, 5))):
        patches.append(_patch(rng, kind, riders, n, start))
        start += len(patches[-1]["time"]) + _pick(rng, [0, 0, 0, 3, -2])
    steps = [_selection(rng, _pick(rng, patches)) for _ in range(rng.integers(1, 3))]
    plans = [(_pick(rng, PLANS), int(rng.integers(3, 9))) for _ in range(2)]
    # beside an output of no step dascore's others lose their grid, and it
    # loads no fill of a fill
    lost = plans[0][0] == "channels" and kind in ("float", "third", "falling")
    if lost or plans[0][0] == plans[1][0] == "fill":
        plans = plans[:1]
    return patches, ("memory", "directory", "union")[seed % 3], steps, plans


def _build(dc, coords, k):
    shape = len(coords["channel"]), len(coords["time"])
    data = np.arange(float(np.prod(shape))).reshape(shape) + 1000 * k
    held = {
        x: v if x in ("channel", "time") else ("channel", v) for x, v in coords.items()
    }
    return dc.Patch(data=data, coords=held, dims=("channel", "time"))


def cut_spool(dc, patches, where, root):
    """The patches in memory, in files, or the first in memory beside files."""
    if where == "memory":
        return dc.spool([_build(dc, x, k) for k, x in enumerate(patches)])
    pristine, folder = root / "pristine", root / "files"
    if not pristine.exists():
        pristine.mkdir()
        for k, coords in enumerate(patches):
            _build(dascore, coords, k).io.write(pristine / f"{k}.h5", "DASDAE")
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(pristine, folder)
    files = dc.spool(folder).update(progress=None)
    if where == "directory":
        return files
    return dc.spool([_build(dc, patches[0], 0)]) + files[1:]


def _contents(spool):
    """The contents, without the ends dascore keeps of a rider it dropped, whose
    units it does not state.
    """
    frame = spool.get_contents()
    held = [x[:-6] for x in frame if x.endswith("_units")]
    dropped = [x for x in frame if x[:2] in ("r0", "r1") and x[:2] not in held]
    return frame.drop(columns=dropped)


def run_cut_chain(dc, patches, where, steps, plans, root):
    """Select, then plan; what the selections and each plan leave."""
    spool = cut_spool(dc, patches, where, root)
    for step in steps:
        spool = spool.select(**step)
    out = [spool.get_contents()]
    for name, n in plans:
        spool = PLANS[name](spool, n)
        if name in ("gaps", "coverage"):
            return [*out, spool]
        patches = list(spool)
        if name == "cut" and len(out) > 1:
            # a cut of a plan's outputs derives its ids from theirs
            patches = [x.update_attrs(origin_id="", data_id="") for x in patches]
        out.append((len(spool), _contents(spool), patches))
    return out
