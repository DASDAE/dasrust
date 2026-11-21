"""
Seeded chains of coordinate operations.

A chain is a construction case and 1-5 operations, each a name and
parameters drawn from the coordinate it applies to (its labels, points
between them, values outside it, open ends, sample positions). Parameters
are drawn from dascore's coordinate, then each library runs the same
chain on its own.
"""

from dataclasses import dataclass

import dascore
import numpy as np

import daso3
from boundary import run
from core.coord_cases import build, construction


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _labels(coord):
    """The labels to draw from, flattened; empty for a blank."""
    if coord._partial:
        return np.empty(0)
    return np.asarray(coord.values).ravel()


def _time(coord):
    return np.dtype(coord.dtype).kind in "mM"


def _value(rng, coord):
    """A value to select by: a label, between two, outside, open or a Quantity."""
    labels = _labels(coord)
    choice = rng.random()
    if not len(labels) or choice < 0.1:
        return _pick(rng, [None, ..., np.nan])
    label = labels[int(rng.integers(len(labels)))]
    if choice < 0.5:
        return label
    other = labels[int(rng.integers(len(labels)))]
    if choice < 0.7 and not _time(coord) and labels.dtype.kind in "iuf":
        return (float(label) + float(other)) / 2
    if choice < 0.8 and _time(coord):
        return label + np.timedelta64(int(rng.integers(-3, 4)), "ns")
    if choice < 0.9 and labels.dtype.kind in "iuf":
        span = float(np.nanmax(labels)) - float(np.nanmin(labels))
        return float(np.nanmax(labels)) + _pick(rng, [-1, 1]) * (span + 1)
    if labels.dtype.kind in "iuf" and coord.units is not None and rng.random() < 0.5:
        return float(label) * coord.units
    return label


def _offset(rng, coord):
    """A relative offset: from the start, from the end, or a percent."""
    labels = _labels(coord)
    if rng.random() < 0.15:
        return _pick(rng, [10, 50, -25]) * dascore.get_unit("percent")
    if _time(coord):
        return _pick(
            rng, [0.5, 1, -1, np.timedelta64(3, "ns"), np.timedelta64(-2, "s")]
        )
    if not len(labels) or labels.dtype.kind not in "iuf":
        return _pick(rng, [1, -1, 0])
    span = float(np.nanmax(labels)) - float(np.nanmin(labels))
    return _pick(rng, [0, 1, -1, span / 3, -span / 4, span * 2])


def _position(rng, coord):
    n = coord.shape[0] if coord.shape else 1
    return int(rng.integers(-n - 2, n + 2))


def select_params(rng, coord):
    """Arguments of one select call."""
    choice = rng.random()
    n = coord.shape[0] if coord.shape else 0
    if choice < 0.35:
        return {"args": (_value(rng, coord), _value(rng, coord))}
    if choice < 0.5:
        return {"args": (_offset(rng, coord), _offset(rng, coord)), "relative": True}
    if choice < 0.65:
        start = _pick(rng, [None, _position(rng, coord)])
        stop = _pick(rng, [None, _position(rng, coord)])
        args = _pick(rng, [(start, stop), _position(rng, coord), slice(start, stop)])
        return {"args": args, "samples": True}
    labels = _labels(coord)
    if choice < 0.78 and len(labels):
        picks = labels[rng.integers(0, len(labels), int(rng.integers(1, 5)))]
        return {"args": picks}
    if choice < 0.88 and n:
        return {
            "args": rng.integers(-1, n + 1, int(rng.integers(1, 5))),
            "samples": True,
        }
    if n and coord.ndim == 1:
        return {"args": rng.random(n) < 0.5}
    return {"args": (None, None)}


def order_params(rng, coord):
    """Arguments of one order call."""
    labels = _labels(coord)
    n = coord.shape[0] if coord.shape else 0
    if rng.random() < 0.5 or not len(labels):
        size = int(rng.integers(1, 5))
        return {"array": rng.integers(-max(n, 1), max(n, 1) + 1, size), "samples": True}
    picks = labels[rng.integers(0, len(labels), int(rng.integers(1, 5)))]
    if rng.random() < 0.2 and labels.dtype.kind in "iuf":
        picks = np.append(picks, np.nanmax(labels) + 1)
    return {"array": picks}


def item_params(rng, coord):
    """An index for coord[item]."""
    n = coord.shape[0] if coord.shape else 0
    choice = rng.random()
    if choice < 0.3:
        return {"item": _position(rng, coord)}
    if choice < 0.7:
        start = _pick(rng, [None, _position(rng, coord), ...])
        stop = _pick(rng, [None, _position(rng, coord), ...])
        step = _pick(rng, [None, 1, 2, 3, -1, -2])
        return {"item": slice(start, stop, step)}
    if n and choice < 0.9:
        kind = _pick(rng, ["sorted", "unsorted", "repeated", "stride", "mask"])
        size = int(rng.integers(1, max(2, n)))
        picks = rng.integers(0, n, size)
        if kind == "sorted":
            picks = np.unique(picks)
        elif kind == "stride":
            picks = np.arange(0, n, int(rng.integers(1, 4)))
        elif kind == "mask":
            return {"item": rng.random(n) < 0.6}
        elif kind == "repeated":
            picks = np.repeat(picks[:2], 2)
        return {"item": picks}
    return {"item": _pick(rng, [(slice(None),), ...])}


def index_params(rng, coord):
    """Arguments of index(indexer, axis)."""
    step = _pick(rng, [None, 2, -1])
    return {"indexer": slice(None, None, step), "axis": _pick(rng, [None, 0])}


def empty_params(rng, coord):
    """Arguments of empty(axes)."""
    return {"axes": _pick(rng, [None, None, 0])}


def _not_scalar(coord):
    """empty() of a 0-d coordinate stores one uninitialized label in dascore
    (a deviation), so chains leave it out.
    """
    return coord.ndim > 0


@dataclass(frozen=True)
class Op:
    """One operation: how often it is drawn, its parameters, and the call."""

    name: str
    weight: float
    params: object
    call: object
    applies: object = None


def _getitem(coord, item):
    return coord[item]


OPS = (
    Op("select", 4, select_params, lambda c, **kw: c.select(**kw)),
    Op("order", 2, order_params, lambda c, **kw: c.order(**kw)),
    Op("getitem", 3, item_params, _getitem),
    Op("index", 1, index_params, lambda c, **kw: c.index(**kw)),
    Op("empty", 0.5, empty_params, lambda c, **kw: c.empty(**kw), _not_scalar),
)
BY_NAME = {op.name: op for op in OPS}


COORDS = (dascore.core.coords.BaseCoord, daso3.core.NumericCoord)


def _coord_of(result):
    """The coordinate an operation's result goes on with, if any."""
    out = result[0] if isinstance(result, tuple) else result
    return out if isinstance(out, COORDS) else None


def chain(seed: int, ops=OPS):
    """A construction case and the operations to run on it."""
    rng = np.random.default_rng(seed + 7_919)
    spec = construction(seed)
    made = run(build, dascore, spec)
    steps = []
    coord = made.value
    weights = np.array([op.weight for op in ops], dtype=float)
    for _ in range(int(rng.integers(1, 6))):
        if coord is None:
            break
        op = ops[int(rng.choice(len(ops), p=weights / weights.sum()))]
        if op.applies is not None and not op.applies(coord):
            continue
        params = op.params(rng, coord)
        steps.append((op.name, params))
        done = run(op.call, coord, **params)
        coord = None if done.error is not None else _coord_of(done.value)
    return spec, steps


def run_chain(dc, spec, steps):
    """Build the case with dc and run each step, keeping every result."""
    coord = build(dc, spec)
    out = [coord]
    for name, params in steps:
        result = BY_NAME[name].call(coord, **params)
        out.append(result)
        coord = _coord_of(result)
        if coord is None:
            break
    return out
