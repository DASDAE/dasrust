"""
Seeded coordinate cases: plain specs that build through both libraries.

A case is the keyword arguments of one `get_coord` call, drawn from the
axes of the D1 test plan: the construction path, the dtype family (and
big-endian copies), the shape of the labels, units, length and step.
"""

import copy
import warnings
from fractions import Fraction

import dascore
import numpy as np

INTS = ["i1", "i2", "i4", "i8", "u1", "u4", "u8"]
FLOATS = ["f4", "f8"]
TIMES = ["M8[ns]", "M8[us]", "M8[ms]", "M8[s]", "M8[D]", "m8[ns]", "m8[us]", "m8[s]"]
FAMILIES = INTS + FLOATS + TIMES
UNITS = [None, "m", "km", "cm", "ft", "10 m", "m/s", "1/s", "degC", "dimensionless"]
LENGTHS = [0, 1, 2, 3, 7, 100, 101]
SHAPES = [
    "grid",
    "grid",
    "jitter_small",
    "jitter_large",
    "fraction",
    "monotonic",
    "unordered",
    "constant",
    "gaps",
    "reversed",
    "nulls",
    "2d",
]
WORDS = ["a", "b", "ab", "abc", "ba", "z", "été", "x1", "x10", "x2", "]", "*", ""]
PATHS = [
    "text",
    "data",
    "data",
    "data",
    "data_step",
    "data_snap",
    "data_snap_false",
    "range",
    "range_shape",
    "range_stop_shape",
    "range_span_shape",
    "shape",
    "int",
    "quantity",
    "dump",
    "from_labels",
]


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _base_step(rng, family):
    """A whole step in the family's own ticks."""
    if family in INTS:
        return int(_pick(rng, [1, 2, 3, 5, 7, 10]))
    if family in FLOATS:
        return float(_pick(rng, [0.1, 0.25, 1 / 3, 1e-3, 1.0, 2.5]))
    # a span of a few decades at most, which nanoseconds still hold
    most = max(1, _ticks(rng, family, 1e7))
    return min(int(_pick(rng, [1, 2, 10, 250, 1000])), most)


def _ticks(rng, family, seconds):
    """A time given in seconds as ticks of a family's unit."""
    unit = np.datetime_data(np.dtype(family))[0]
    return int(seconds * 1e9 // np.timedelta64(1, unit).astype("m8[ns]").astype(int))


def _start(rng, family):
    if family in INTS:
        low = -20 if family.startswith("i") else 0
        return int(rng.integers(low, 20))
    if family in FLOATS:
        return float(_pick(rng, [0.0, -3.5, 1.25, 1e3, 1600000000.0]))
    return _ticks(rng, family, _pick(rng, [0, 5, 1_600_000_000, -100]))


def labels(rng, family, n, shape):
    """Labels of one family, length and shape."""
    dtype = np.dtype(family)
    step, start = _base_step(rng, family), _start(rng, family)
    if family in INTS and dtype.itemsize == 1:
        n = min(n, 40)
        step = min(step, 3)
    k = np.arange(n)
    if shape == "fraction" and family not in FLOATS:
        num, den = _pick(rng, [(1_000_000_000, 1024), (700, 3), (1000, 7)])
        coarse = family in TIMES and np.datetime_data(dtype)[0] not in ("ns", "us")
        if (family in INTS and dtype.itemsize < 8) or coarse:
            num, den = 700, 3
        raw = start + (k * num) // den
    elif shape == "monotonic":
        raw = start + np.cumsum(rng.integers(1, 4, n)) * step
    elif shape == "unordered":
        raw = start + rng.permutation(n) * step
    elif shape == "constant":
        raw = np.full(n, start)
    elif shape == "gaps":
        holes = rng.integers(1, 4, n)
        holes[rng.random(n) < 0.8] = 1
        raw = start + np.cumsum(holes) * step
    elif shape == "reversed":
        raw = start + (n - k) * step
    else:
        raw = start + k * step
    if family in FLOATS:
        values = np.asarray(raw, dtype=np.float64)
        if shape == "jitter_small":
            values = values + rng.normal(0, 1e-9 * abs(step), n)
        elif shape == "jitter_large":
            values = values + rng.normal(0, 0.01 * abs(step), n)
        out = values.astype(dtype)
    elif family in TIMES:
        unit = np.datetime_data(dtype)[0]
        out = np.asarray(raw, dtype=np.int64).astype(f"{family[0]}8[{unit}]")
        if shape in ("jitter_small", "jitter_large") and n:
            out = out + rng.integers(0, 2, n).astype(f"m8[{unit}]")
    else:
        info = np.iinfo(dtype)
        out = np.clip(np.asarray(raw), info.min, info.max).astype(dtype)
    if shape == "nulls" and n > 2 and dtype.kind in "fmM":
        out = out.copy()
        out[rng.integers(n)] = np.array(
            "NaT" if dtype.kind in "mM" else np.nan, out.dtype
        )
    if shape == "2d" and n >= 4:
        out = out[: n - n % 2].reshape(2, -1)
    if rng.random() < 0.1 and out.dtype.itemsize > 1:
        out = out.astype(out.dtype.newbyteorder(">"))
    return out


def text(rng, n, shape):
    """Text labels: unicode, bytes or object strings, in some order."""
    words = [WORDS[int(i)] for i in rng.integers(0, len(WORDS), min(n, 40))]
    if shape in ("grid", "monotonic"):
        words = sorted(words)
    elif shape == "reversed":
        words = sorted(words, reverse=True)
    kind = _pick(rng, ["U", "U", "S", "O"])
    if kind == "S":
        return np.array([w.encode() for w in words], dtype="S")
    out = np.array(words, dtype=object if kind == "O" else "U")
    if shape == "2d" and len(out) >= 4:
        out = out[: len(out) - len(out) % 2].reshape(2, -1)
    return out


def _scalar(rng, value):
    """A number as a Python or numpy scalar, chosen at random."""
    if isinstance(value, np.generic) and rng.random() < 0.5:
        if isinstance(value, np.datetime64 | np.timedelta64):
            return value
        return value.item()
    return value


def _range(rng, family, n):
    """start, stop and step of an evenly sampled range."""
    if family in FLOATS:
        step = float(_pick(rng, [0.1, 0.25, 1 / 3, 1e-9, 1e9, 2.0, -0.5]))
        start = float(_pick(rng, [0.0, 1.5, -10.0, 1e6]))
        kind = np.dtype(family).type
        start, step = (kind(start), kind(step)) if rng.random() < 0.5 else (start, step)
        return start, start + step * n, step
    if family in INTS:
        step = int(_pick(rng, [1, 2, 3, -1, 7]))
        start = int(_pick(rng, [0, 5, -20, 100]))
        kind = np.dtype(family).type
        if family.startswith("u"):
            step, start = abs(step), abs(start)
        info = np.iinfo(np.dtype(family))
        fits = info.min <= start + step * n <= info.max
        if rng.random() < 0.3 and fits:
            return kind(start), kind(start + step * n), kind(step)
        return start, start + step * n, step
    unit = np.datetime_data(np.dtype(family))[0]
    kind = np.datetime64 if family.startswith("M") else np.timedelta64
    start = kind(_ticks(rng, family, _pick(rng, [0, 1_600_000_000, 12])), unit)
    step = _pick(
        rng,
        [
            np.timedelta64(1, unit),
            np.timedelta64(5, unit),
            np.timedelta64(-2, unit),
            Fraction(1, 1024),
            (1, 3),
        ],
    )
    if not isinstance(step, np.timedelta64):
        return start, None, step
    return start, start + step * n, step


def construction(seed: int) -> dict:
    """The keyword arguments of one get_coord call."""
    rng = np.random.default_rng(seed)
    path, family = _pick(rng, PATHS), _pick(rng, FAMILIES)
    n, shape = _pick(rng, LENGTHS), _pick(rng, SHAPES)
    units = _pick(rng, UNITS) if rng.random() < 0.4 else None
    out = {"units": units} if units is not None else {}
    if path.startswith("range"):
        start, stop, step = _range(rng, family, max(n, 1))
        size = (max(n, 1),)
        if path == "range" and stop is not None:
            return {**out, "start": start, "stop": stop, "step": step}
        if path == "range_stop_shape" and stop is not None:
            return {**out, "stop": stop, "step": step, "shape": size}
        if path == "range_span_shape" and stop is not None:
            return {**out, "start": start, "stop": stop, "shape": size}
        return {**out, "start": start, "step": step, "shape": size}
    if path == "shape":
        start, stop, step = _range(rng, family, max(n, 1))
        given = {"start": start, "stop": stop, "step": step}
        kept = {k: v for k, v in given.items() if rng.random() < 0.4 and v is not None}
        return {**out, **kept, "shape": (n,) if rng.random() < 0.8 else (2, n)}
    if path == "int":
        return {**out, "data": n}
    if path == "text":
        return {"data": text(rng, n, shape)}
    values = labels(rng, family, n, shape)
    if path == "quantity" and values.dtype.kind in "iuf":
        return {"data": dascore.get_quantity(_pick(rng, ["m", "s", "ft"])) * values}
    if path == "from_labels":
        return {"from_labels": values, **out}
    if path == "dump":
        return {"dump": dict(data=values, **out)}
    out["data"] = values
    if path == "data_step" and values.size:
        step = _base_step(rng, family)
        if family in TIMES:
            unit = np.datetime_data(values.dtype)[0]
            step = _pick(rng, [np.timedelta64(step, unit), Fraction(step), (2, 1)])
        elif rng.random() < 0.3:
            step = _pick(rng, [Fraction(step).limit_denominator(1000), 0, np.inf])
        out["step"] = step
    elif path == "data_snap":
        out["snap"] = True
    elif path == "data_snap_false":
        out["snap"] = False
    return out


def build(dc, spec: dict):
    """Build a case's coordinate with dc as dascore or daso3."""
    spec = dict(spec)
    if "from_labels" in spec:
        values = spec.pop("from_labels")
        return dc.core.NumericCoord.from_labels(values, **spec)
    if "dump" in spec:
        dump = dascore.core.get_coord(**spec["dump"]).model_dump()
        return dc.core.get_coord(**dump)
    return dc.core.get_coord(**spec)


# Managers: 0-3 dimensions of the coordinates above, with riders.

DIMS = ("time", "distance", "x")


def _dimension(seed):
    """A construction case dascore builds into a 1-D coordinate of length <= 101."""
    for k in range(50):
        spec = construction(seed * 53 + k)
        try:
            coord = build(dascore, spec)
        except Exception:
            continue
        # a blank's Fraction step reads back as text in dascore (a deviation)
        fraction = coord._partial and isinstance(coord.step, Fraction)
        if coord.ndim == 1 and len(coord) <= 101 and not fraction:
            return spec, coord
    return {"data": np.arange(5)}, dascore.core.get_coord(data=np.arange(5))


def _rider_values(rng, shape):
    """Labels for a coordinate riding dimensions of this shape."""
    kind = _pick(rng, ["float", "int", "sorted", "time"])
    if kind == "int":
        return rng.integers(-50, 50, shape)
    if kind == "sorted" and len(shape) == 1:
        return np.sort(rng.random(shape)) * 10
    if kind == "time":
        start = np.datetime64("2020-01-01", "ns")
        return start + rng.integers(0, 10**9, shape).astype("m8[ns]")
    return rng.random(shape)


def _edges(rng, coord):
    """Cell edges for a dimension: start at each label, stop past it."""
    values = np.asarray(coord.values)
    if coord._partial or values.dtype.kind not in "iufmM" or not len(values):
        return None
    if values.dtype.kind in "fmM" and np.any(values != values):
        return None
    if not (coord.sorted or coord.reverse_sorted):
        return None
    if values.dtype.kind in "mM":
        width = np.timedelta64(
            int(rng.integers(1, 5)), np.datetime_data(values.dtype)[0]
        )
    else:
        width = values.dtype.type(1)
    stop = values + width
    if values.dtype.kind in "iu" and np.any(stop < values):
        return None
    units = coord.unit_str
    return {"data": values.copy(), "units": units}, {"data": stop, "units": units}


def manager_case(seed: int) -> dict:
    """The parts of one get_coord_manager call, as plain specs."""
    rng = np.random.default_rng(seed + 31_337)
    count = int(_pick(rng, [0, 1, 1, 2, 2, 2, 3]))
    dims = tuple(DIMS[i] for i in sorted(rng.permutation(3)[:count]))
    coords, lengths = {}, {}
    for i, dim in enumerate(dims):
        spec, coord = _dimension(seed * 7 + i)
        coords[dim] = (None, spec)
        lengths[dim] = len(coord)
        if rng.random() < 0.25 and (edges := _edges(rng, coord)):
            coords[f"{dim}_start"] = (dim, edges[0])
            coords[f"{dim}_stop"] = (dim, edges[1])
    for k in range(int(rng.integers(0, 4))):
        if not dims:
            break
        on = tuple(sorted(set(_pick(rng, dims) for _ in range(2))))
        shape = tuple(lengths[d] for d in on)
        name = _pick(rng, ["lat", "quality", "_private", "depth"]) + str(k)
        values = _rider_values(rng, shape)
        if rng.random() < 0.3 and values.dtype.kind in "if":
            values = {"data": values, "units": _pick(rng, ["m", "km", "s"])}
        coords[name] = (on if len(on) > 1 else on[0], values)
    if rng.random() < 0.2:
        coords["loose"] = (None if rng.random() < 0.5 else (), np.arange(3.0))
    out = {"coords": coords, "dims": dims}
    if not dims and rng.random() < 0.5:
        out["shape"] = ()
    elif dims and rng.random() < 0.15:
        out["dims"] = (*dims, "empty")
        out["shape"] = (*(lengths[d] for d in dims), int(rng.integers(0, 4)))
    return out


def build_manager(dc, case: dict):
    """A case's manager, built with dc as dascore or daso3."""
    coords = {}
    for name, (dims, value) in case["coords"].items():
        if isinstance(value, dict):
            value = build(dc, value)
        coords[name] = value if dims is None and name in case["dims"] else (dims, value)
    return dc.get_coord_manager(coords, dims=case["dims"], shape=case.get("shape"))


def _data(cm):
    """A data array the shape of a manager, each value its position."""
    shape = cm.shape
    return np.arange(int(np.prod(shape)), dtype=float).reshape(shape)


def _named(rng, cm, dims_only=False):
    names = list(cm.dims if dims_only else cm.coord_map)
    return _pick(rng, names) if names else None


def _one_d(cm):
    return [n for n, c in cm.coord_map.items() if c.ndim == 1]


def m_update(rng, cm):
    """Arguments of update: dims moved, resized, limits, drops, riders."""
    from core import coord_chains as cc  # noqa: PLC0415 (it imports this module)

    dim = _named(rng, cm, dims_only=True)
    choice = rng.random()
    if dim is None or choice < 0.1:
        name = _named(rng, cm)
        return {} if name is None else {name: None}
    coord = cm.coord_map[dim]
    values = np.asarray(coord.values)
    if choice < 0.3 and len(values) and values.dtype.kind in "iufmM":
        shift = (
            np.timedelta64(int(rng.integers(-5, 5)), "s")
            if values.dtype.kind in "mM"
            else values.dtype.type(_pick(rng, [1, 2, 3]))
        )
        return {dim: values + shift}
    if choice < 0.45:
        return {dim: values[: int(rng.integers(0, max(len(values), 1)))]}
    if choice < 0.6:
        return {f"{dim}_min": cc._real(rng, coord)}
    if choice < 0.68:
        return {f"{dim}_max": cc._real(rng, coord)}
    if choice < 0.76:
        return {f"{dim}_step": cc._step_like(rng, coord)}
    if choice < 0.88:
        shape = (len(values),)
        return {"added": (dim, _rider_values(rng, shape))}
    return {_named(rng, cm): None}


def m_query(rng, cm, how):
    """Arguments of select or order: one or two 1-D coordinates."""
    from core import coord_chains as cc  # noqa: PLC0415 (it imports this module)

    names = _one_d(cm)
    if not names:
        return {}
    picked = list(
        dict.fromkeys(_pick(rng, names) for _ in range(int(rng.integers(1, 3))))
    )
    out = {}
    for name in picked:
        params = (cc.select_params if how == "select" else cc.order_params)(
            rng, cm.coord_map[name]
        )
        out[name] = params.pop("args" if how == "select" else "array")
        out.update({k: v for k, v in params.items() if k in ("relative", "samples")})
    return out


def m_isel(rng, cm):
    """Arguments of isel: an int, slice, positions or mask on dimensions."""
    out = {}
    for dim in cm.dims:
        if rng.random() < 0.5:
            continue
        n = len(cm.coord_map[dim])
        choice = rng.random()
        if choice < 0.25:
            out[dim] = int(rng.integers(-n - 1, n + 1)) if n else 0
        elif choice < 0.55:
            start, stop = (int(x) for x in rng.integers(-n - 1, n + 2, 2))
            out[dim] = slice(start, stop, _pick(rng, [None, 1, 2, -1]))
        elif choice < 0.8:
            out[dim] = rng.integers(0, max(n, 1), int(rng.integers(0, 4)))
        else:
            out[dim] = rng.random(n) < 0.5
    return out


def m_sort(rng, cm):
    """Arguments of sort or snap: some coordinates, a direction."""
    names = [] if rng.random() < 0.5 else [_named(rng, cm)]
    out = {
        "names": [n for n in names if n is not None],
        "reverse": bool(rng.random() < 0.3),
    }
    return out


def m_snap(rng, cm):
    """Arguments of snap."""
    out = m_sort(rng, cm)
    if rng.random() < 0.2:
        out["max_shift"] = _pick(rng, [0.5, 2, 10])
    return out


def m_transpose(rng, cm):
    """A transpose: a permutation, with ... or a mistake."""
    dims = list(cm.dims)
    order = [dims[i] for i in rng.permutation(len(dims))]
    choice = rng.random()
    if choice < 0.2 and order:
        order[int(rng.integers(len(order)))] = ...
    elif choice < 0.3:
        order = order[:-1]
    elif choice < 0.35:
        order = [*order, "nope"]
    return {"dims": order}


def m_names(rng, cm):
    """Some coordinate names, maybe one that is missing."""
    names = [_named(rng, cm) for _ in range(int(rng.integers(1, 3)))]
    if rng.random() < 0.1:
        names.append("nope")
    return {"names": [n for n in names if n is not None]}


def m_rename(rng, cm):
    """A renaming: a dimension or another coordinate, to a new name."""
    name = _named(rng, cm)
    return {} if name is None else {name: _pick(rng, ["renamed", "time", "y"])}


def m_set_dims(rng, cm):
    """A dimension swapped for a coordinate riding it."""
    dim = _named(rng, cm, dims_only=True)
    if dim is None:
        return {}
    riders = [n for n in _one_d(cm) if cm.dim_map[n] == (dim,) and n != dim]
    return {dim: _pick(rng, riders) if riders else _named(rng, cm)}


def m_units(rng, cm):
    """Units for one coordinate (or a dimension and its edges)."""
    from core import coord_chains as cc  # noqa: PLC0415 (it imports this module)

    name = _named(rng, cm)
    return {} if name is None else {name: cc._units(rng)}


def m_decimate(rng, cm):
    """A decimation of one dimension."""
    dim = _named(rng, cm, dims_only=True)
    return {} if dim is None else {dim: _pick(rng, [1, 2, 3, 2.0])}


def m_broadcast(rng, cm):
    """A shape to broadcast to: this one, grown on an axis, or another."""
    shape = list(cm.shape)
    if shape and rng.random() < 0.6:
        shape[int(rng.integers(len(shape)))] = int(rng.integers(1, 8))
    if rng.random() < 0.2:
        shape = [2, *shape]
    return {"shape": tuple(shape), "drop_coords": bool(rng.random() < 0.3)}


def m_validate(rng, cm):
    """Data to validate: its own shape or another."""
    shape = tuple(cm.shape)
    if rng.random() < 0.3:
        shape = (*shape, 2)
    return {"shape": shape, "none": bool(rng.random() < 0.1)}


def m_associated(rng, cm):
    """A dimension whose riders drop, with or without a warning."""
    dim = _named(rng, cm, dims_only=True)
    return (
        {} if dim is None else {"dim": dim, "action": _pick(rng, [None, "Resampling"])}
    )


def _select(cm, array, **kw):
    flags = {k: kw.pop(k) for k in ("relative", "samples") if k in kw}
    return cm.select(array=array, **flags, **kw)


def _order(cm, array, **kw):
    flags = {k: kw.pop(k) for k in ("relative", "samples") if k in kw}
    return cm.order(array=array, **flags, **kw)


def _select_indexers(cm, array, **kw):
    flags = {k: kw.pop(k) for k in ("relative", "samples") if k in kw}
    return cm.select_indexers(**flags, **kw)


def _validate(cm, array, shape, none):
    return cm.validate_data(None if none else np.zeros(shape))


MANAGER_OPS = (
    ("update", 3, m_update, lambda cm, a, **kw: cm.update(**kw)),
    ("select", 3, lambda r, cm: m_query(r, cm, "select"), _select),
    ("order", 1, lambda r, cm: m_query(r, cm, "order"), _order),
    ("select_indexers", 1, lambda r, cm: m_query(r, cm, "select"), _select_indexers),
    ("isel", 2, m_isel, lambda cm, a, **kw: cm.isel(array=a, **kw)),
    (
        "sort",
        1,
        m_sort,
        lambda cm, a, names, reverse: cm.sort(*names, array=a, reverse=reverse),
    ),
    ("snap", 1, m_snap, lambda cm, a, names, **kw: cm.snap(*names, array=a, **kw)),
    ("transpose", 1, m_transpose, lambda cm, a, dims: cm.transpose(*dims)),
    (
        "squeeze",
        0.5,
        lambda r, cm: {"dim": _pick(r, [None, _named(r, cm, True)])},
        lambda cm, a, dim: cm.squeeze(dim),
    ),
    ("drop_coords", 1, m_names, lambda cm, a, names: cm.drop_coords(*names, array=a)),
    (
        "drop_private",
        0.5,
        lambda r, cm: {},
        lambda cm, a: cm.drop_private_coords(array=a),
    ),
    ("drop_loose", 0.3, lambda r, cm: {}, lambda cm, a: cm.drop_disassociated_coords()),
    ("disassociate", 0.7, m_names, lambda cm, a, names: cm.disassociate_coord(*names)),
    ("rename", 0.7, m_rename, lambda cm, a, **kw: cm.rename_coord(**kw)),
    ("set_dims", 0.5, m_set_dims, lambda cm, a, **kw: cm.set_dims(**kw)),
    ("set_units", 0.5, m_units, lambda cm, a, **kw: cm.set_units(**kw)),
    ("convert_units", 0.7, m_units, lambda cm, a, **kw: cm.convert_units(**kw)),
    ("simplify_units", 0.2, lambda r, cm: {}, lambda cm, a: cm.simplify_units()),
    ("decimate", 0.7, m_decimate, lambda cm, a, **kw: cm.decimate(**kw)),
    ("flip", 0.7, m_names, lambda cm, a, names: cm.flip(*names)),
    ("broadcast", 0.5, m_broadcast, lambda cm, a, **kw: cm.make_broadcastable_to(**kw)),
    ("validate", 0.3, m_validate, _validate),
    ("summary", 0.5, lambda r, cm: {}, lambda cm, a: cm.to_summary_dict()),
    ("dim_summary", 0.3, lambda r, cm: {}, lambda cm, a: cm._get_dim_summary()),
    ("equals", 0.5, lambda r, cm: {}, lambda cm, a: (cm == cm.transpose(), cm == cm)),
    ("tuple_map", 0.3, lambda r, cm: {}, lambda cm, a: cm.get_coord_tuple_map()),
    ("new", 0.3, lambda r, cm: {}, lambda cm, a: cm.new(dims=cm.dims)),
    (
        "update_grid",
        0.5,
        m_update,
        lambda cm, a, **kw: cm._update_grid(*cm.dims[:1], **kw),
    ),
    (
        "drop_associated",
        0.5,
        m_associated,
        lambda cm, a, **kw: cm.drop_associated(**kw),
    ),
    (
        "getattr",
        0.2,
        lambda r, cm: {"name": _named(r, cm) or "nope"},
        lambda cm, a, name: getattr(cm, name),
    ),
)
MANAGER_BY_NAME = {op[0]: op for op in MANAGER_OPS}


# The most samples a manager chain carries on with.
MOST_SAMPLES = 10**6


def _held(cm):
    """How many samples a manager's coordinates hold."""
    return sum(int(np.prod(c.shape)) for c in cm.coord_map.values())


def _state_of(result, array):
    """The manager (and data) an operation's result goes on with."""
    if isinstance(result, tuple) and len(result) == 2:
        first, second = result
        if _is_manager(first):
            return first, second if isinstance(second, np.ndarray) else array
    return (result, array) if _is_manager(result) else (None, array)


def _is_manager(value):
    return type(value).__name__ == "CoordManager"


def _scalar_conversion(cm, name, params) -> bool:
    """
    Whether a unit conversion changes a 0-d coordinate's units, which dascore
    cannot do (its runs come out as a number, which validation refuses;
    reported): a conversion naming one (or a dimension whose cell edges
    are), or a simplification of one holding units.
    """
    scalar = {k for k, c in cm.coord_map.items() if not c.ndim and c.units is not None}
    if name == "simplify_units":
        return bool(scalar)
    named = set(params) | {f"{x}_{e}" for x in params for e in ("start", "stop")}
    return bool(scalar & named)


def _celled(cm) -> bool:
    """Whether the manager holds a dimension's cell edges."""
    return any(f"{d}_start" in cm.coord_map for d in cm.dims)


def manager_chain(seed: int):
    """A manager case and the operations to run on it, drawn from dascore's."""
    rng = np.random.default_rng(seed + 104_729)
    case = manager_case(seed)
    try:
        cm = build_manager(dascore, case)
    except Exception:
        return case, []
    array = _data(cm) if cm.dims or cm.scalar else None
    weights = np.array([op[1] for op in MANAGER_OPS], dtype=float)
    steps, built_dims = [], cm.dims
    for _ in range(int(rng.integers(1, 6))):
        if cm is None:
            break
        op = MANAGER_OPS[int(rng.choice(len(MANAGER_OPS), p=weights / weights.sum()))]
        if op[0] in ("sort", "snap") and _celled(cm) and cm.dims != built_dims:
            # dascore reorders a transposed manager's cell edges along the
            # dims' old order, which raises IndexError (reported)
            continue
        params = op[2](rng, cm)
        if op[0] in ("convert_units", "simplify_units"):
            if _scalar_conversion(cm, op[0], params):
                continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = op[3](cm, array, **copy.deepcopy(params))
        except Exception:
            steps.append((op[0], params))
            break
        cm, array = _state_of(result, array)
        if cm is not None and _held(cm) > MOST_SAMPLES:
            break
        steps.append((op[0], params))
    return case, steps


def run_manager_chain(dc, case, steps):
    """
    Build the case with dc and run each step, keeping every result; a step
    that raises ends the chain with its exception, so the results before it
    are compared too.
    """
    cm = build_manager(dc, case)
    array = _data(cm) if cm.dims or cm.scalar else None
    out = [cm]
    for name, params in steps:
        try:
            result = MANAGER_BY_NAME[name][3](cm, array, **copy.deepcopy(params))
        except Exception as exc:
            out.append(exc)
            break
        out.append(result)
        cm, array = _state_of(result, array)
        if cm is None:
            break
    return out
