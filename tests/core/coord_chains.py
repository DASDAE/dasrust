"""
Seeded chains of coordinate operations.

A chain is a construction case and 1-5 operations, each a name and
parameters drawn from the coordinate it applies to (its labels, points
between them, values outside it, open ends, sample positions). Parameters
are drawn from dascore's coordinate, then each library runs the same
chain on its own.
"""

import copy
import re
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


def _real(rng, coord):
    """A value to move a limit to: a label, between two, or outside; never open."""
    value = _value(rng, coord)
    if hasattr(value, "units"):
        value = value.magnitude
    if value is None or value is ... or (isinstance(value, float) and value != value):
        labels = _labels(coord)
        return labels[0] if len(labels) else 0
    return value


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
    if np.dtype(coord.dtype).kind == "U" and choice < 0.5:
        patterns = ["a*", "x?", "[ab]*", "[^a]*", "*", "[z-a]", "[abc", "été", "nope"]
        if rng.random() < 0.3:
            pattern = re.compile(_pick(rng, ["^a", "b$", "x\\d+"]))
        else:
            pattern = _pick(rng, patterns)
        # dascore matches a pattern against rows of labels of several
        # dimensions, which raises TypeError (reported)
        return {"args": pattern if coord.ndim == 1 else (None, None)}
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


UNIT_CHOICES = [None, "m", "km", "ft", "s", "10 m", "degC", "K", "dimensionless", "1/s"]


def _units(rng):
    return _pick(rng, UNIT_CHOICES)


def _step_like(rng, coord):
    """A step to set: the coordinate's own kind, scaled, or odd."""
    step = coord.step
    if _time(coord):
        return _pick(rng, [np.timedelta64(2, "s"), np.timedelta64(500, "ms"), 0.25])
    if step is None or isinstance(step, tuple):
        return _pick(rng, [1, 0.5, 2.0])
    return _pick(rng, [step * 2, step / 2, step, -step, 3])


def update_params(rng, coord):
    """Keyword arguments of update."""
    choice = rng.random()
    if choice < 0.25:
        return {"min": _real(rng, coord)}
    if choice < 0.45:
        return {"max": _real(rng, coord)}
    if choice < 0.6:
        return {"step": _step_like(rng, coord)}
    if choice < 0.75:
        return {"units": _units(rng)}
    labels = _labels(coord)
    if len(labels) and coord.ndim == 1:
        return {"values": labels[::-1].copy()}
    return {"min": _real(rng, coord), "max": _real(rng, coord)}


def limits_params(rng, coord):
    """Arguments of update_limits: one, two or all three of min, max, step."""
    out = {}
    for name in ("min", "max", "step"):
        if rng.random() < 0.45:
            out[name] = _step_like(rng, coord) if name == "step" else _real(rng, coord)
    return out


def new_params(rng, coord):
    """Keyword arguments of new."""
    choice = rng.random()
    if choice < 0.2:
        return {}
    if choice < 0.4:
        return {"units": _units(rng)}
    if choice < 0.55:
        return {"step": _step_like(rng, coord)}
    if choice < 0.7:
        return {"start": _real(rng, coord)}
    if choice < 0.8:
        return {"shape": (int(rng.integers(0, 12)),)}
    if choice < 0.9:
        return {"dtype": coord.dtype}
    labels = _labels(coord)
    return {"values": labels[: max(1, len(labels) // 2)]} if len(labels) else {}


def length_params(rng, coord):
    """The length of change_length."""
    n = coord.shape[0] if coord.shape else 1
    return {"length": _pick(rng, [n, n + 3, max(n - 2, 0), 0, 1, -1])}


def units_params(rng, coord):
    """Arguments of set_units and convert_units."""
    return {"units": _units(rng)}


def snap_params(rng, coord):
    """Arguments of snap."""
    out = {}
    if rng.random() < 0.3:
        out["step"] = _step_like(rng, coord)
    if rng.random() < 0.3:
        out["max_shift"] = _pick(rng, [0.1, 0.5, 2, 10])
    if rng.random() < 0.5:
        out["warn"] = True
    if coord.ndim > 1:
        # dascore snaps labels of several dimensions onto a step's grid by
        # their offsets from the first row, which collide (reported)
        out.pop("step", None)
    return out


def sort_params(rng, coord):
    """Arguments of sort."""
    return {"reverse": bool(rng.random() < 0.5)}


def reduce_params(rng, coord):
    """The dim_reduce of reduce_coord."""
    names = ["empty", "squeeze", "mean", "median", "min", "max", "sum", "std", "first"]
    return {"dim_reduce": _pick(rng, [*names, "last", "nope"])}


def count_params(rng, coord):
    """Arguments of get_sample_count."""
    if rng.random() < 0.3:
        return {"value": _pick(rng, [0, 3, 7, 2.5]), "samples": True}
    labels = _labels(coord)
    if _time(coord):
        value = _pick(rng, [np.timedelta64(3, "s"), 1.5, np.timedelta64(10, "ms")])
    elif len(labels) and labels.dtype.kind in "iuf":
        span = float(np.nanmax(labels)) - float(np.nanmin(labels))
        value = _pick(rng, [span / 3, span, span * 2, 0.0])
        if coord.units is not None and rng.random() < 0.3:
            value = value * coord.units
    else:
        value = 1
    return {"value": value, "enforce_lt_coord": bool(rng.random() < 0.3)}


def next_params(rng, coord):
    """Arguments of get_next_index."""
    flags = {
        "allow_out_of_bounds": bool(rng.random() < 0.3),
        "relative": bool(rng.random() < 0.2),
    }
    if rng.random() < 0.3:
        positions = rng.integers(-3, (coord.shape[0] if coord.shape else 1) + 3, 3)
        return {
            "value": _pick(rng, [positions, int(positions[0])]),
            "samples": True,
            **flags,
        }
    step = coord.step
    if step is not None and len(coord) == 1 and not bool(step != step * 0):
        # dascore divides by a zero step indexing one sample by value: an
        # absolute value asks an int for an array (TypeError), a relative one
        # casts 0/0 to int64's least value (reported); by samples it answers
        return {"value": 0, "samples": True, **flags}
    if flags["relative"]:
        return {"value": _offset(rng, coord), **flags}
    value = _value(rng, coord)
    if hasattr(value, "units"):
        value = value.magnitude
    if value is ... and not _time(coord):
        # a time asked of a coordinate of numbers, which numpy refuses
        value = np.datetime64("2020-01-01")
    if isinstance(value, float) and value != value and coord.evenly_sampled:
        # dascore casts a NaN's position on a grid to int64's least value
        # (reported)
        value = None
    if value is None or value is ...:
        value = _labels(coord)[:2] if len(_labels(coord)) else 0
    return {"value": value, **flags}


def gaps_params(rng, coord):
    """Arguments of get_discontinuities."""
    kind = _pick(rng, ["all", "gaps", "gaps", "bad"])
    if _time(coord):
        tolerance = _pick(rng, [None, 0.5, np.timedelta64(1, "s")])
    else:
        tolerance = _pick(rng, [None, 0, 0.5, 2])
    return {"kind": kind, "tolerance": tolerance}


def range_params(rng, coord):
    """Arguments of coord_range."""
    return {"extend": bool(rng.random() < 0.5)}


def summary_params(rng, coord):
    """Arguments of to_summary."""
    return {"dims": _pick(rng, [(), ("time",)])}


def _summary_round_trip(coord, dims):
    summary = coord.to_summary(dims=dims)
    return summary, summary.to_coord()


def concat_params(rng, coord):
    """Cuts of the coordinate into pieces, with gaps, in some order."""
    n = coord.shape[0] if coord.shape else 0
    cuts = sorted(set(rng.integers(0, max(n, 1), int(rng.integers(1, 4))).tolist()))
    gaps = [int(rng.integers(0, 3)) for _ in cuts]
    order = rng.permutation(len(cuts) + 1).tolist()
    return {"cuts": cuts, "gaps": gaps, "order": order}


def _concat(coord, cuts, gaps, order):
    """The pieces of a coordinate between cuts, dropping gaps, concatenated."""
    pieces, start = [], 0
    for cut, gap in zip(cuts, gaps, strict=True):
        pieces.append(coord[start:cut])
        start = cut + gap
    pieces.append(coord[start:])
    module = dascore if isinstance(coord, dascore.core.coords.BaseCoord) else daso3
    return module.core.concat_coords(*[pieces[i] for i in order])


def other_params(rng, coord):
    """Another coordinate built from this one, to compare or align with."""
    n = coord.shape[0] if coord.shape else 0
    start = int(rng.integers(0, max(n, 1)))
    return {"start": start, "stop": _pick(rng, [None, start + 3, n])}


def _other(coord, start, stop):
    return coord if coord.ndim != 1 else coord[start:stop]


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
    Op("update", 2, update_params, lambda c, **kw: c.update(**kw)),
    Op("update_limits", 1.5, limits_params, lambda c, **kw: c.update_limits(**kw)),
    Op("new", 1.5, new_params, lambda c, **kw: c.new(**kw)),
    Op("change_length", 1, length_params, lambda c, **kw: c.change_length(**kw)),
    Op("set_units", 0.7, units_params, lambda c, **kw: c.set_units(**kw)),
    Op("convert_units", 1, units_params, lambda c, **kw: c.convert_units(**kw)),
    Op("simplify_units", 0.3, lambda r, c: {}, lambda c: c.simplify_units()),
    Op("snap", 1.5, snap_params, lambda c, **kw: c.snap(**kw)),
    Op("sort", 1, sort_params, lambda c, **kw: c.sort(**kw)),
    Op("reduce_coord", 1, reduce_params, lambda c, **kw: c.reduce_coord(**kw)),
    Op("sample_count", 1, count_params, lambda c, **kw: c.get_sample_count(**kw)),
    Op("next_index", 1, next_params, lambda c, **kw: c.get_next_index(**kw)),
    Op("discontinuities", 1, gaps_params, lambda c, **kw: c.get_discontinuities(**kw)),
    Op("coord_range", 0.7, range_params, lambda c, **kw: c.coord_range(**kw)),
    Op("summary", 1, summary_params, _summary_round_trip),
    Op("concat", 1.5, concat_params, _concat),
    Op("equals", 0.7, other_params, lambda c, **kw: c == _other(c, **kw)),
    Op(
        "approx_equal",
        0.5,
        other_params,
        lambda c, **kw: c.approx_equal(_other(c, **kw)),
    ),
    Op("align_to", 0.7, other_params, lambda c, **kw: c.align_to(_other(c, **kw))),
    Op("segments", 0.5, lambda r, c: {}, lambda c: c.segments),
)
BY_NAME = {op.name: op for op in OPS}


COORDS = (
    dascore.core.coords.BaseCoord,
    daso3.core.NumericCoord,
    daso3.core.CoordString,
)


def _coord_of(result):
    """The coordinate an operation's result goes on with, if any."""
    out = result
    while isinstance(out, tuple) and out:
        out = (
            out[-1]
            if isinstance(out[-1], COORDS) and not isinstance(out[0], COORDS)
            else out[0]
        )
    return out if isinstance(out, COORDS) else None


# The most samples a chain carries on with; scale belongs in the benches.
MOST_SAMPLES = 10**6


def _too_big(value) -> bool:
    """
    Whether a step's result holds a coordinate past MOST_SAMPLES, or evenly
    spaced unsigned labels past int64 (a wrapped subtraction makes them),
    which dascore puts on no grid (reported).
    """
    coord = _coord_of(value)
    if coord is None:
        return False
    if int(np.prod(coord.shape)) > MOST_SAMPLES:
        return True
    if np.dtype(coord.dtype).kind != "u" or len(labels := _labels(coord)) < 2:
        return False
    past = int(np.max(labels)) > np.iinfo(np.int64).max
    return past and len(set(np.diff(labels.astype(object)).tolist())) == 1


def chain(seed: int, ops=OPS):
    """
    A construction case and the operations to run on it. A step whose
    coordinate passes MOST_SAMPLES is left out, and ends the chain.
    """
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
        done = run(op.call, coord, **params)
        if done.error is None and _too_big(done.value):
            break
        steps.append((op.name, params))
        coord = None if done.error is not None else _coord_of(done.value)
    return spec, steps


def run_chain(dc, spec, steps):
    """
    Build the case with dc and run each step, keeping every result. Each
    step gets its own copy of its parameters, since dascore writes into
    some arrays it is given.
    """
    coord = build(dc, spec)
    out = [coord]
    for name, params in steps:
        try:
            result = BY_NAME[name].call(coord, **copy.deepcopy(params))
        except Exception as exc:
            # the results before a step that raises are compared too
            out.append(exc)
            break
        out.append(result)
        coord = _coord_of(result)
        if coord is None:
            break
    return out
