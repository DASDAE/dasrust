"""
The edge between Python values and the engine.

Units, dtypes and data arrays become engine inputs here, and engine
objects become the public coordinates.
"""

import dascore
import numpy as np
import pandas as pd
from dascore.core.coords import get_compatible_values
from dascore.exceptions import CoordError
from dascore.units import (
    Quantity,
    convert_units,
    get_quantity,
    get_quantity_str,
    percent,
)
from dascore.utils.array import _coerce_text_array, _is_text_coercible_array
from dascore.utils.gaps import RunRecord
from dascore.utils.misc import _to_slice, _validate_sample_values, sanitize_range_param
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


def wrap_text(values):
    """A string coordinate of text labels, as dascore normalizes them."""
    from daso3.core.coords import CoordString  # noqa: PLC0415 (coords imports this)

    try:
        values = _coerce_text_array(values)
    except ValueError as exc:
        raise CoordError(str(exc)) from exc
    out = object.__new__(CoordString)
    out._e = _engine.StringCoord(values)
    return out


def emptied(coord, axes):
    """The shape `empty(axes)` gives: all, or those axes, zeroed."""
    if axes is None:
        return (0,) * coord.ndim
    assert np.max(axes) <= (len(coord) - 1)
    shape = list(coord.shape)
    for axis in np.atleast_1d(axes):
        shape[axis] = 0
    return tuple(shape)


def public(out, coord):
    """An engine result as the public object: the coordinate itself where it is."""
    if out is coord._e:
        return coord
    return wrap(out) if isinstance(out, _engine.Coord) else out


def from_data(data, start, stop, step, unit, kind, snap):
    """`get_coord(data=...)` once data is known to be given."""
    from daso3.core import _view, coords  # noqa: PLC0415 (they import this)

    if isinstance(data, Quantity):
        data, given = data.magnitude, data.units
        unit = given if unit is None else unit
    if isinstance(data, int | np.integer):
        out = _engine.coord_blank((data,), start, stop, step, units(unit), dtype(kind))
        return wrap(out)
    if isinstance(data, coords.NumericCoord | coords.CoordString):
        return data
    if isinstance(data, dascore.core.coords.CoordString):
        return wrap_text(data.values)
    if isinstance(data, dascore.core.coords.BaseCoord):
        return _view.from_dascore(data)
    if isinstance(getattr(data, "dtype", None), pd.DatetimeTZDtype):
        data = to_datetime64(pd.DatetimeIndex(data))
    if not isinstance(data, np.ndarray) or not (snap is not False or data.ndim):
        data = np.atleast_1d(data)
    if _is_text_coercible_array(data):
        if unit not in (None, ""):
            raise CoordError("String coordinates do not support unit conversion.")
        if step not in (None, "") and not pd.isnull(step):
            raise CoordError("String coordinates do not support range operations.")
        return wrap_text(data)
    out = _engine.coord_from_data(
        data, step, bool(snap), max_index_runs(), units(unit), dtype(kind)
    )
    return wrap(out)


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


def dascore_type(coord):
    """The class dascore would name for a coordinate in a message."""
    return getattr(dascore.core.coords, type(coord).__name__, type(coord))


def grid_coord(terms, kind, **spec):
    """`_grid_coord`: the range a spec states on an exact grid's terms."""
    given = {x: spec.get(x) for x in ("start", "stop", "step")}
    if (shape := spec.get("shape")) is not None:
        given["shape"] = tuple(np.atleast_1d(shape).tolist())
    return wrap(_engine.grid_coord(terms, given, units(spec.get("units")), kind))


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
