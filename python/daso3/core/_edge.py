"""
The edge between Python values and the engine.

Units, dtypes and data arrays become engine inputs here, and engine
objects become the public coordinates.
"""

import dascore
import numpy as np
import pandas as pd
from dascore.units import Quantity, get_quantity, get_quantity_str
from dascore.utils.array import _is_text_coercible_array
from dascore.utils.time import to_datetime64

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


def from_data(data, start, stop, step, unit, kind, snap):
    """`get_coord(data=...)` once data is known to be given."""
    from daso3.core import _view, coords  # noqa: PLC0415 (they import this)

    if isinstance(data, Quantity):
        data, given = data.magnitude, data.units
        unit = given if unit is None else unit
    if isinstance(data, int | np.integer):
        out = _engine.coord_blank((data,), start, stop, step, units(unit), dtype(kind))
        return wrap(out)
    if isinstance(data, coords.NumericCoord):
        return data
    if isinstance(data, dascore.core.coords.BaseCoord):
        return _view.from_dascore(data)
    if isinstance(getattr(data, "dtype", None), pd.DatetimeTZDtype):
        data = to_datetime64(pd.DatetimeIndex(data))
    if not isinstance(data, np.ndarray) or not (snap is not False or data.ndim):
        data = np.atleast_1d(data)
    if _is_text_coercible_array(data):
        raise NotImplementedError("daso3 string coordinates come in D1 layer 6.")
    out = _engine.coord_from_data(
        data, step, bool(snap), max_index_runs(), units(unit), dtype(kind)
    )
    return wrap(out)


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
