"""Normalize Python selectors before the engine builds its predicates."""

import re

from daso3 import _borrowed
from daso3._borrowed import _as_durations, stated_units
from daso3._helpers import is_collection, is_range


def _units(rows):
    """Normalize every stored unit, retaining the first for each attr kind."""
    units = {}
    for kind, unit in rows:
        units.setdefault(kind, stated_units(unit) if unit is not None else None)
    return units


def _bounds(value, kinds, units, name):
    """Normalize bounds against the first stated bound's stored unit."""
    probe = next((item for item in value if item is not None and item is not ...), None)
    target = (
        None
        if probe is None
        else units.get(_borrowed._coerce_scalar(probe, kinds).kind)
    )
    return _borrowed._range_bounds(value, kinds, target, name)


def _values(values, kinds, units, name):
    """Normalize each attr value as the engine consumes it, in input order."""
    for value in values:
        typed = _borrowed._coerce_scalar(value, kinds)
        if typed.kind in kinds:
            yield (
                typed.kind,
                _borrowed._to_target_unit(typed, units.get(typed.kind), name),
            )


def attr_selector(value, kinds, rows, name):
    """Describe a selector using normalized values and its Python form."""
    units = _units(rows)
    kinds = set(kinds)
    if isinstance(value, re.Pattern):
        return "pattern", value
    if is_range(value):
        return "range", _bounds(value, kinds, units, name)
    if is_collection(value):
        return "in", _values(value, kinds, units, name)
    return "eq", _values((value,), kinds, units, name)


def coord_bounds(value, kinds, durations):
    """Resolve coordinate bounds with the pinned coercion helpers."""
    if durations and is_range(value):
        value = _as_durations(value)
    bounds = _borrowed._range_bounds(value, set(kinds))
    return value, bounds


def resolved(known, selectors, kwargs):
    """Resolve namespaces while retaining the arguments needed after a read."""
    call = {"_attrs": selectors[0], "_coords": selectors[1], **kwargs}
    return _borrowed.resolve_query(*known, **call), call
