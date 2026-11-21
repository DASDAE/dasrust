"""
Seeded coordinate cases: plain specs that build through both libraries.

A case is the keyword arguments of one `get_coord` call, drawn from the
axes of the D1 test plan: the construction path, the dtype family (and
big-endian copies), the shape of the labels, units, length and step.
"""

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
