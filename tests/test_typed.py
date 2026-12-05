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

from daso3 import _borrowed

q = dascore.get_quantity
NOON = 1577836800000000000  # 2020-01-01 in nanoseconds
SECOND = 1_000_000_000


class Number(enum.IntEnum):
    """An int subclass outside the exact-type fast paths."""

    TWO = 2


class Text(str):
    """A str subclass outside the exact-type fast paths."""


def _typed(value):
    return None if value is None else (value.kind, value.value, value.units)


def _adapted(f):
    """Each function in the shape the table compares, typed values as tuples."""

    def coerce(value, kinds):
        typed = f.coerce_scalar(value, set(kinds))
        return typed.kind, typed.value, typed.units

    def bounds(value, kinds, *target):
        kind, lo, hi, typed = f.range_bounds(value, set(kinds), *target)
        return kind, lo, hi, [_typed(x) for x in typed]

    return {
        "typed_value": lambda value: _typed(f.typed_value(value)),
        "coerce_scalar": coerce,
        "to_target_unit": lambda typed, *rest: f.to_target_unit(
            TypedValue(*typed), *rest
        ),
        "range_bounds": bounds,
        "dimensional_bounds": lambda value: [
            x.units for x in f.dimensional_bounds(value)
        ],
        "as_durations": f.as_durations,
        "states_something_else": lambda typed, path: f.states_something_else(
            TypedValue(*typed), path
        ),
    }


REFERENCE = _adapted(
    SimpleNamespace(
        typed_value=typed_value,
        coerce_scalar=_coerce_scalar,
        to_target_unit=_to_target_unit,
        range_bounds=_range_bounds,
        dimensional_bounds=_dimensional_bounds,
        as_durations=_as_durations,
        states_something_else=_states_something_else,
    )
)
OWNED = _adapted(
    SimpleNamespace(
        typed_value=_borrowed.typed_value,
        coerce_scalar=_borrowed._coerce_scalar,
        to_target_unit=_borrowed._to_target_unit,
        range_bounds=_borrowed._range_bounds,
        dimensional_bounds=_borrowed._dimensional_bounds,
        as_durations=_borrowed._as_durations,
        states_something_else=_borrowed._states_something_else,
    )
)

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
    (("time", NOON, None), "2020-01-01"),
    (("time", NOON, None), "2020-01-01T01:00:00+01:00"),
    (("time", NOON, None), "2020-01-02"),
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
        expected = _result(REFERENCE[name], args)
        actual = _result(OWNED[name], args)
        assert actual[0] is expected[0]
        if expected[0] is not None:
            assert actual[1] == expected[1]
        else:
            np.testing.assert_equal(actual[1], expected[1])
