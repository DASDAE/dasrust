"""Parity table for typing index values and coercing query values."""

import datetime
import decimal
import enum
from types import SimpleNamespace

import dascore
import numpy as np
import pandas as pd
import pytest
from dascore.io._index.catalog import _as_durations
from dascore.io._index.ingest import TypedValue, _states_something_else, typed_value
from dascore.io._index.query import (
    _coerce_scalar,
    _dimensional_bounds,
    _range_bounds,
    _to_target_unit,
)

from boundary import both
from dasrust import _engine

q = dascore.get_quantity
NEW_YEAR = 1577836800000000000  # 2020-01-01T00:00 in nanoseconds
SECOND = 1_000_000_000


class Number(enum.IntEnum):
    """An int subclass outside the exact-type fast paths."""

    TWO = 2


class Text(str):
    """A str subclass outside the exact-type fast paths."""


class Floated(float):
    """A float subclass whose `float()` is not its own value."""

    def __float__(self):
        return 42.0


# Text no UTF-8 encodes, as a surrogate-escaped file name can be.
UNENCODABLE = b"\xff".decode("utf-8", "surrogateescape")


def _typed(value):
    return None if value is None else (value.kind, value.value, value.units)


def _coerced(value, kinds):
    typed = _coerce_scalar(value, set(kinds))
    return typed.kind, typed.value, typed.units


def _bounds(value, kinds, *target):
    kind, lo, hi, typed = _range_bounds(value, set(kinds), *target)
    return kind, lo, hi, [_typed(x) for x in typed]


# The pin's functions in the shape the table compares: typed values as tuples.
REFERENCE = {
    "typed_value": lambda value: _typed(typed_value(value)),
    "coerce_scalar": _coerced,
    "to_target_unit": lambda typed, *rest: _to_target_unit(TypedValue(*typed), *rest),
    "range_bounds": _bounds,
    "dimensional_bounds": lambda value: [x.units for x in _dimensional_bounds(value)],
    "as_durations": _as_durations,
    "states_something_else": lambda typed, path: _states_something_else(
        TypedValue(*typed), path
    ),
}
OWNED = {name: getattr(_engine, name) for name in REFERENCE}

TYPED = [
    "a",
    "",
    "2020-01-01",
    np.str_("x"),
    np.str_(""),
    Text("y"),
    Text(""),
    None,
    float("nan"),
    np.float32("nan"),
    pd.NaT,
    pd.NA,
    np.datetime64("NaT", "ns"),
    np.timedelta64("NaT", "ns"),
    True,
    np.bool_(False),
    3,
    -0.0,
    1.5,
    2**70,
    10**400,
    np.int8(3),
    np.uint64(2**64 - 1),
    np.float32(2.5),
    np.longdouble(1.5),
    Number.TWO,
    Floated(1.0),
    Floated(1.0) * dascore.get_unit("m"),
    np.complex64(1),
    1 + 2j,
    decimal.Decimal("1.5"),
    np.datetime64("2020-01-01"),
    np.datetime64("2020-01-01T00:00:00.123456789"),
    np.datetime64("3000-01-01"),
    np.timedelta64(3, "s"),
    np.timedelta64(400 * 365, "D"),
    datetime.datetime(2020, 1, 1),
    datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC),
    datetime.date(2020, 1, 1),
    datetime.time(1, 2),
    datetime.timedelta(seconds=2),
    pd.Timestamp("2020-01-01", tz="Etc/GMT+1"),
    pd.Timedelta(1, "s"),
    q("3 km"),
    q("10 percent"),
    q("1 degC"),
    np.float64(2) * dascore.get_unit("s"),
    np.array([1, 2]) * dascore.get_unit("m"),
    dascore.get_unit("m"),
    np.array(1),
    np.array([1]),
    [1],
    (1,),
    {1},
    frozenset(),
    {"a": 1},
    b"x",
    pd.Series([1.0]),
    object(),
]

COERCED = [
    ("", ["str"]),
    ("", ["time"]),
    ("", ["num"]),
    ("2020-01-01", ["time"]),
    ("2020-01-01", ["str"]),
    ("2020-01-01T00:00:00+01:00", ["time", "str"]),
    ("abc", ["time"]),
    ("1", ["time"]),
    ("nat", ["time"]),
    ("3000-01-01", ["time"]),
    ("99999-01-01", ["time"]),
    (None, ["num"]),
    ([1], ["num"]),
    (5, ["time"]),
    (True, ["bool"]),
    (q("2 km"), ["num"]),
    (np.datetime64("2020-01-01"), ["str"]),
]

CONVERTED = [
    (("num", 3000.0, "m"), "km", "distance"),
    (("num", 3000.0, "m"), None, "distance"),
    (("num", 1.0, "s"), "m", "x"),
    (("num", 1.0, "K"), "degC", "t"),
    (("num", 1.0, "K"), "bogus_unit", "t"),
    (("num", 0.05, ""), "", "x"),
    (("num", 0.05, ""), None, "x"),
    (("num", 2.0, None), "m", "x"),
    (("str", "a", None), "m", "x"),
    (("time", 5, None), None, "x"),
]

RANGES = [
    ((1, 2), ["num"]),
    ((2, 1), ["num"]),
    ((None, None), ["num"]),
    ((..., 3), ["num"]),
    ((1, "a"), ["time", "num", "str"]),
    (("x", None), ["num"]),
    (("b", "a"), ["str"]),
    ((True, False), ["bool"]),
    (("2020-01-01", "2020-01-02"), ["time"]),
    (("2020-01-02", "2020-01-01"), ["time"]),
    (("2020-01-02", "2020-01-01"), ["str"]),
    ((np.datetime64("2020-01-02"), "2020-01-01"), ["time"]),
    (("nat", None), ["time"]),
    ((q("1 km"), 2), ["num"]),
    ((q("2 s"), q("1 m")), ["num"]),
    ((q("1 km"), q("2 m")), ["num"], "m", "x"),
    ((q("1 km"), q("2 km")), ["num"], "m", "x"),
    ((q("1 km"), 2), ["num"], None, "x"),
    ((q("1 s"), 2), ["num"], "m", "x"),
    ((q("5 percent"), 1), ["num"], "", "x"),
    (("a", "b"), ["num"], "m", "x"),
    ((q("1 km"), q("2 km")), ["str"], None, "x"),
    ((2, 1), ["str"], "m", "n"),
]

DIMENSIONS = [
    (q("1 km"), None),
    (q("10 percent"), q("1 s")),
    (q("1 dimensionless"), 3),
    ("a", q("1 m")),
    (SimpleNamespace(units="m"), SimpleNamespace(units=None)),
    (None, None),
    (1, 2),
    (),
    None,
]

DURATIONS = [
    (1, 2),
    (None, 2.5),
    (None, None),
    (True, 2),
    (10**30, None),
    (q("2 s"), None),
    (q("2 m"), 1),
    (q("2 percent"), 1),
    (np.float32(1.5), q("1 ms")),
    (np.timedelta64(1, "s"), 2),
    ("1s", 3),
    ("1", None),
    (np.int32(3), "x"),
]

STATED = [
    (("num", 10.0, None), "10"),
    (("num", 10.0, None), " 1_0 "),
    (("num", 10.0, None), "10.5"),
    (("num", 10.0, None), "x"),
    (("num", 1.0, None), chr(0x661)),
    (("num", float("inf"), None), "inf"),
    (("num", float("nan"), None), "nan"),
    (("bool", True, None), " TRUE "),
    (("bool", True, None), "\x1ctrue"),
    (("bool", True, None), "1"),
    (("bool", False, None), "true"),
    (("time", NEW_YEAR, None), "2020-01-01"),
    (("time", NEW_YEAR, None), "2020-01-01T01:00:00+01:00"),
    (("time", NEW_YEAR, None), "2020-01-02"),
    (("time", 1, None), "nat"),
    (("time", 1, None), "zz"),
    (("time", 1, None), "99999-01-01"),
    (("dur", SECOND, None), "1s"),
    (("dur", SECOND, None), "1 s"),
    (("str", "a", None), "a"),
    (("str", "a", None), "b"),
    (("str", "1", None), "1.0"),
]

TABLE = [
    *[("typed_value", (x,)) for x in TYPED],
    *[("coerce_scalar", x) for x in COERCED],
    *[("to_target_unit", x) for x in CONVERTED],
    *[("range_bounds", x) for x in RANGES],
    *[("dimensional_bounds", (x,)) for x in DIMENSIONS],
    *[("as_durations", (x,)) for x in DURATIONS],
    *[("states_something_else", x) for x in STATED],
]


def _result(function, args):
    try:
        return None, function(*args)
    except Exception as error:
        return type(error), str(error)


class TestTyping:
    """Kinds, units and refusals match the pin's own functions."""

    @pytest.mark.filterwarnings("ignore")
    @pytest.mark.parametrize(("name", "args"), TABLE)
    def test_parity(self, name, args):
        """Each row types, converts or refuses as the pin does."""
        assert _result(OWNED[name], args) == _result(REFERENCE[name], args)


class TestSelected:
    """Values reach a spool's selection as the pin's do."""

    @pytest.mark.parametrize(
        "selectors",
        [
            {"gain": Floated(1.0)},
            {"gain": UNENCODABLE},
            {"gain": [UNENCODABLE, 1.0]},
            {"gain": (UNENCODABLE, None)},
            {"gain": UNENCODABLE + "*"},
            {"station": UNENCODABLE},
            {"station": ("a", UNENCODABLE)},
            {"station": UNENCODABLE + "*"},
            {"distance": (UNENCODABLE, None)},
            {"time": (UNENCODABLE, None)},
        ],
    )
    def test_select(self, selectors):
        """Each selector keeps the patches, or refuses, as the pin does."""

        def run(dc):
            patch = dc.get_example_patch().update_attrs(gain=1.0, station="abc")
            return len(dc.spool([patch]).select(**selectors))

        both(run)
