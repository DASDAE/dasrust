"""
The edge between Python values and the engine.

Units, dtypes and data arrays become engine inputs here, and engine
objects become the public coordinates.
"""

from collections.abc import Mapping
from fractions import Fraction

import dascore
import numpy as np
import pandas as pd
from dascore.constants import _AGG_FUNCS
from dascore.core.coords import get_compatible_values
from dascore.exceptions import CoordError, ParameterError
from dascore.units import (
    Quantity,
    convert_units,
    get_quantity,
    get_quantity_str,
    percent,
    units_match,
)
from dascore.utils.array import _coerce_text_array, _is_text_coercible_array
from dascore.utils.gaps import RunRecord
from dascore.utils.misc import (
    _to_slice,
    _validate_sample_values,
    all_close,
    sanitize_range_param,
)
from dascore.utils.time import dtype_time_like, to_datetime64, to_timedelta64

from daso3 import _engine


def units(value) -> str | None:
    """The unit string a units argument names, spelled as dascore spells it."""
    return get_quantity_str(get_quantity(value))


def quantity(unit_str):
    """The quantity of a unit string, or None."""
    return get_quantity(unit_str)


def dtype(value):
    """A numpy dtype, or None where none is stated."""
    return (
        None
        if value is None or (isinstance(value, str) and not value)
        else np.dtype(value)
    )


def max_index_runs() -> int:
    """How many segments removing samples or a stated step may make."""
    return dascore.get_config().max_index_runs


def wrap(engine):
    """The public coordinate holding an engine coordinate."""
    from daso3.core.coords import NumericCoord  # noqa: PLC0415 (coords imports this)

    out = object.__new__(NumericCoord)
    out._e = engine
    return out


def wrap_string(engine):
    """The public string coordinate holding an engine one."""
    from daso3.core.coords import CoordString  # noqa: PLC0415 (coords imports this)

    out = object.__new__(CoordString)
    out._e = engine
    return out


def wrap_text(values):
    """A string coordinate of text labels, as dascore normalizes them."""
    return wrap_string(_engine.StringCoord(text(values)))


def emptied(coord, axes):
    """The shape `empty(axes)` gives: all, or those axes, zeroed."""
    if axes is None:
        return (0,) * coord.ndim
    assert np.max(axes) <= (len(coord) - 1)
    shape = list(coord.shape)
    for axis in np.atleast_1d(axes):
        shape[axis] = 0
    return tuple(shape)


def public(out, coord=None):
    """
    An engine result as the public object: coord itself where it is, engine
    coordinates wrapped, anything else (labels, None) as it is.
    """
    if coord is not None and out is coord._e:
        return coord
    if isinstance(out, _engine.Coord):
        return wrap(out)
    return wrap_string(out) if isinstance(out, _engine.StringCoord) else out


class Unread:
    """An argument the edge could not convert, raised only where it is read."""

    __slots__ = ("error",)

    def __init__(self, error):
        self.error = error


def deferred(convert, *args):
    """A conversion's result, or the failure dispatch raises if it reads it."""
    try:
        return convert(*args)
    except Exception as exc:
        return Unread(exc)


def request(kwargs, coord=None):
    """get_coord's keyword arguments, or new's on coord, as the engine reads them."""
    out = {
        k: deferred(_READ.get(k, _as_given), v, kwargs, coord)
        for k, v in kwargs.items()
    }
    out["limit"] = max_index_runs()
    if coord is not None and "units" in kwargs:
        same = deferred(units_match, coord.units, kwargs["units"])
        out["same_units"] = same is True or same is np.True_
    return out


def _as_given(value, kwargs, coord):
    return value


def _segments(value, kwargs, coord):
    """get_coord's segments, in the units it sets on them (new's default its own)."""
    unit = kwargs.get("units", None if coord is None else coord.units)
    return None if value is None else [segment(x, unit) for x in value]


_READ = {
    "data": lambda v, kw, c: data_in(v, kw.get("snap")),
    "values": lambda v, kw, c: data_in(v, kw.get("snap")),
    "units": lambda v, kw, c: units(v),
    "shape": lambda v, kw, c: int(v) if isinstance(v, np.integer) else v,
    "dtype": lambda v, kw, c: dtype(v),
    "segments": _segments,
    "runs": lambda v, kw, c: None if v is None else _runs(v),
    "sources": lambda v, kw, c: dict(v or {}),
}


def _runs(given):
    from daso3.core import _view  # noqa: PLC0415 (it imports this)

    return _view.run_tuples(given)


def data_in(data, snap):
    """data= as the engine reads it: what it holds, and a quantity's units."""
    if isinstance(data, Quantity):
        return held(data.magnitude, snap), units(data.units)
    return held(data, snap), None


def held(data, snap):
    """An int, an engine coordinate, or an array of labels as get_coord reads it."""
    if data is None or isinstance(data, int):
        return data
    if isinstance(data, np.integer):
        return int(data)
    engine = coordinate(data)
    return labels(data, snap) if engine is None else engine


def coordinate(data):
    """The engine coordinate of a daso3 or dascore coordinate, else None."""
    from daso3.core import _view, coords  # noqa: PLC0415 (they import this)

    if isinstance(data, coords.NumericCoord | coords.CoordString):
        return data._e
    if isinstance(data, dascore.core.coords.CoordString):
        return _engine.StringCoord(text(data.values))
    if isinstance(data, dascore.core.coords.BaseCoord):
        return _view.from_dascore(data)._e
    return None


def labels(data, snap):
    """
    Labels as get_coord reads them: tz-aware times in UTC, at least 1-D
    (but a 0-d array read exactly), text as unicode.
    """
    if isinstance(getattr(data, "dtype", None), pd.DatetimeTZDtype):
        data = to_datetime64(pd.DatetimeIndex(data))
    if not isinstance(data, np.ndarray) or not (snap is not False or data.ndim):
        data = np.atleast_1d(data)
    return text(data) if _is_text_coercible_array(data) else data


def text(values):
    """Text labels as dascore normalizes them, unicode."""
    try:
        return _coerce_text_array(values)
    except ValueError as exc:
        raise CoordError(str(exc)) from exc


def segment(item, unit):
    """
    One concat_coords input as the engine reads it: an engine coordinate,
    numeric ones in the units given, or the repr of a type that is none.
    """
    if isinstance(item, Mapping):
        from daso3.core.coords import get_coord  # noqa: PLC0415 (coords imports this)

        item = get_coord(**item)
    engine = coordinate(item)
    if engine is None:
        return str(type(item))
    if item.degenerate or not isinstance(engine, _engine.Coord):
        return engine
    return in_units(engine, unit)


def in_units(engine, unit):
    """An engine coordinate with these units set, unless none are given."""
    return engine if unit is None else wrap(engine).set_units(unit)._e


def changed(coord, kwargs):
    """The arguments of update that differ from the coordinate (`all_close`)."""
    info = {"units": coord.unit_str, "step": coord.step, "shape": coord.shape}
    return {k: v for k, v in kwargs.items() if not all_close(v, info.get(k))}


def limits(coord, kwargs):
    """
    update_limits' arguments as the engine reads them: min, max and step in
    the coordinate's kind, unless it is a blank.
    """
    out = request(kwargs, coord)
    if coord._partial:
        return out
    for name in ("min", "max"):
        if name in kwargs:
            out[name] = deferred(compatible, coord, kwargs[name])
    if "step" in kwargs:
        out["step"] = deferred(time_step, coord, kwargs["step"])
    return out


def time_step(coord, step):
    """A step for a time coordinate as a timedelta, unless exact or absent."""
    plain = step is None or not dtype_time_like(coord.dtype)
    return step if plain or isinstance(step, Fraction | tuple) else to_timedelta64(step)


def sorting(coord, reverse):
    """
    The argsort numpy gives unordered labels, reversed if asked, and the
    labels in its order; Nones for a coordinate that orders itself.
    """
    if coord._partial or coord._e.direction:
        return None, None
    argsort = np.argsort(coord.values)[:: -1 if reverse else 1]
    return argsort, coord.values[argsort]


def argsorts(*engines):
    """The argsort numpy gives each engine coordinate's labels, None where ordered."""
    return tuple(None if x.direction else np.argsort(x.values) for x in engines)


def reduced(coord, dim_reduce):
    """
    The labels an aggregation (a name in `_AGG_FUNCS`, or a callable)
    reduces to, at least 1-D; None for "empty" and "squeeze".
    """
    if isinstance(dim_reduce, str) and dim_reduce in ("empty", "squeeze"):
        return None
    func = dim_reduce if callable(dim_reduce) else _AGG_FUNCS.get(dim_reduce)
    if func is None:
        msg = "dim_reduce must be 'empty', 'squeeze' or valid aggregator."
        raise ParameterError(msg)
    values, reduce = coord.values, dascore.core.coords._reduce_time_like
    out = reduce(func, values) if dtype_time_like(values) else func(values)
    return np.atleast_1d(out)


def summary_fields(summary):
    """What a CoordSummary states, as the engine's to_coord reads it."""
    num = summary.step_numerator
    terms = (num, summary.step_denominator, summary.origin_offset)
    return {
        "range_like": summary.is_range_like,
        "min": summary.min,
        "max": summary.max,
        "step": summary.step,
        "dtype": dtype(summary.dtype),
        "len": summary.len,
        "terms": None if num is None else terms,
        "units": units(summary.units),
    }


def bound(coord, value, relative):
    """
    A query value in the coordinate's units and kind: None for open, or
    ("%", magnitude) for a percent of its range, which the engine resolves.
    """
    if hasattr(value, "units"):
        magnitude, unit = value.magnitude, value.units
        if unit == percent:
            return "%", magnitude
        value = convert_units(magnitude, coord.units, unit)
    if not isinstance(value, np.ndarray) and (pd.isnull(value) or value is Ellipsis):
        return None
    if relative:
        return to_timedelta64(value) if dtype_time_like(coord.dtype) else value
    return get_compatible_values(value, coord.dtype)


def selection(coord, args, relative, samples):
    """
    A select argument as the engine reads it: an array (values in the
    coordinate's kind), a slice of samples, or two bounds. A blank queried
    by value is left for the engine to refuse.
    """
    blank = coord._partial and (relative or not samples)
    if isinstance(args, np.ndarray):
        plain = blank or samples or args.dtype == np.bool_
        return args if plain else bound(coord, args, relative)
    if samples and not blank:
        _validate_sample_values(args)
        return _to_slice(args)
    low, high = sanitize_range_param(args)
    read = relative and not blank
    return bound(coord, low, read), bound(coord, high, read)


def order_values(coord, array, relative, samples):
    """An order argument as the engine reads it: values in the coordinate's kind."""
    array = np.atleast_1d(array)
    if samples or coord._partial:
        return array
    return np.atleast_1d(bound(coord, array, relative))


def next_values(coord, value, samples, relative):
    """A get_next_index argument as the engine reads it (see `bound`)."""
    array = np.atleast_1d(value)
    if samples or not coord.sorted:
        return array
    return bound(coord, array, relative)


def taken(coord, out, item):
    """The result of `coord[item]`: numpy's indexing where the engine leaves it."""
    if out is not None:
        return public(out, coord)
    from daso3.core.coords import get_coord  # noqa: PLC0415 (coords imports this)

    labels = coord.values[item]
    if np.ndim(labels) == 0:
        return labels
    snap = None if coord.evenly_sampled else False
    return get_coord(data=labels, units=coord.unit_str, snap=snap)


def compatible(coord, value):
    """A value in the coordinate's kind (`get_compatible_values`), or None."""
    return None if value is None else get_compatible_values(value, coord.dtype)


def engine_of(coord):
    """The engine coordinate of a daso3 or dascore coordinate."""
    from daso3.core import _view  # noqa: PLC0415 (it imports this)

    return coord._e if hasattr(coord, "_e") else _view.from_dascore(coord)._e


def converted(piece, to, given):
    """One run's values converted as `_converted_run` converts them."""
    tag, *values = piece
    if tag == "grid":
        first, step = values
        anchor = convert_units(step * 0, to, given)  # an affine unit's offset
        return (
            tag,
            convert_units(first, to, given),
            convert_units(step, to, given) - anchor,
        )
    return tag, *(None if x is None else convert_units(x, to, given) for x in values)


def converted_step(step, to, given):
    """A step converted as a difference, so an affine offset cancels."""
    return convert_units(step, to, given) - convert_units(step * 0, to, given)


def summary(coord, dims):
    """A coordinate's CoordSummary, cast as dascore casts one."""
    from daso3.core.coords import CoordSummary  # noqa: PLC0415 (coords imports this)

    found = coord._e.summary(max_index_runs())
    fields = dict(found, dtype=coord.dtype, units=coord.units, dims=dims)
    runs = fields.pop("runs", None)
    dascore.core.coords._cast_summary_values(fields)
    fields["dims"] = tuple(fields["dims"])
    if runs is not None:
        fields["runs"] = tuple(RunRecord(*x) for x in runs)
    return CoordSummary.model_construct(**fields)


def adopt_docs(cls, source):
    """Give a class and its members the docstrings of dascore's own."""
    cls.__doc__ = source.__doc__
    for name, member in list(vars(cls).items()):
        doc = getattr(getattr(source, name, None), "__doc__", None)
        if doc is None:
            continue
        if isinstance(member, property):
            setattr(cls, name, property(member.fget, member.fset, member.fdel, doc))
        elif callable(member) and not isinstance(member, type):
            target = member.__func__ if isinstance(member, classmethod) else member
            target.__doc__ = doc
