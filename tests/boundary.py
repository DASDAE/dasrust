"""
Compare what dascore and daso3 give back, through public API only.

`run` records what a call gives back: its result or exception, and the
warnings it issued. `assert_same` compares two of those and names the first
path where they differ, such as `patch.coords['time'].step`. `both` runs one
callable against each library and compares the two.

A patch made in memory gets random ids, so ids (`origin_id`, `data_id` and
`memorypatch://` source paths) compare up to a consistent renaming: each id
on one side must pair with one id on the other side throughout.
"""

import reprlib
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import dascore
import numpy as np
import pandas as pd
import pint

import daso3

ID_FIELDS = frozenset({"origin_id", "data_id"})
MEMORY_SCHEME = "memorypatch://"
# Which coordinate properties are compared, in order; the first four say
# what kind of coordinate it is.
COORD_FIELDS = (
    "evenly_sampled",
    "sorted",
    "reverse_sorted",
    "runs_count",
    "dtype",
    "units",
    "shape",
    "step",
    "step_exact",
    "degenerate",
    "values",
    "data_id",
)
# Methods whose results are compared too, called with no arguments.
COORD_CALLS = ("min", "max", "__str__")
_short = reprlib.Repr(maxstring=60, maxother=60).repr


@dataclass(frozen=True)
class Outcome:
    """What one call gave back."""

    value: Any = None
    error: Exception | None = None
    warnings: tuple[tuple[type[Warning], str], ...] = ()


def run(fn: Callable, *args, **kwargs) -> Outcome:
    """Call fn, recording its result or exception and every warning issued."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value, error = fn(*args, **kwargs), None
        except Exception as exc:
            value, error = None, exc
    issued = tuple((w.category, str(w.message)) for w in caught)
    return Outcome(value, error, issued)


def assert_same(expected: Outcome, actual: Outcome) -> None:
    """Raise AssertionError naming the first path where two outcomes differ."""
    __tracebackhide__ = True
    _Comparer().outcomes(expected, actual)


def both(fn: Callable, *args, **kwargs) -> Outcome:
    """Run fn(dc, ...) with dc as dascore and as daso3; compare the outcomes."""
    __tracebackhide__ = True
    expected = run(fn, dascore, *args, **kwargs)
    actual = run(fn, daso3, *args, **kwargs)
    assert_same(expected, actual)
    return actual


def _types(name: str) -> tuple[type, ...]:
    """The classes a dotted name gives in dascore and in daso3."""
    found = []
    for obj in (dascore, daso3):
        for part in name.split("."):
            obj = getattr(obj, part)
        found.append(obj)
    return tuple(dict.fromkeys(found))


_PATCH = _types("Patch")
_SPOOL = _types("BaseSpool")
_COORDS = _types("CoordManager")
_COORD = (
    dascore.core.coords.BaseCoord,
    daso3.core.NumericCoord,
    daso3.core.CoordString,
)
_ROOTS = (
    (_PATCH, "patch"),
    (_SPOOL, "spool"),
    (_COORDS, "coords"),
    (_COORD, "coord"),
    (pd.DataFrame, "df"),
    (np.ndarray, "array"),
)


def _fail(path: str, detail: str):
    raise AssertionError(f"{path}: {detail}")


def _at(path: str, index: tuple[int, ...]) -> str:
    return f"{path}[{', '.join(map(str, index))}]" if index else path


def _get(obj, name: str):
    """An attribute's value, or the exception getting it raised."""
    try:
        return getattr(obj, name)
    except Exception as exc:
        return exc


def _call(obj, name: str):
    """A method's result, or the exception calling it raised."""
    try:
        return getattr(obj, name)()
    except Exception as exc:
        return exc


def _run_kind(coord):
    """What kind each run is, from the dascore view; None for no runs."""
    runs = getattr(coord, "runs", None)
    if runs is None:
        return None
    return [(type(x).__name__, getattr(x, "exact", None)) for x in runs]


def _is_id(name, value) -> bool:
    """Whether a value found under name is an id, which pairs rather than matches."""
    if not isinstance(value, str) or not value:
        return False
    return name in ID_FIELDS or (
        name == "source_path" and value.startswith(MEMORY_SCHEME)
    )


def _is_null(value) -> bool:
    if isinstance(value, float | np.floating):
        return value != value
    if isinstance(value, np.datetime64 | np.timedelta64):
        return bool(np.isnat(value))
    return False


class _Comparer:
    """One comparison, holding the pairing of ids it has seen."""

    def __init__(self):
        self._ids: dict[str, str] = {}
        self._ids_back: dict[str, str] = {}

    def outcomes(self, expected: Outcome, actual: Outcome) -> None:
        if expected.error is not None or actual.error is not None:
            if expected.error is None or actual.error is None:
                given = [
                    repr(x.error) if x.error is not None else "a return"
                    for x in (expected, actual)
                ]
                _fail("raised", f"{given[0]} != {given[1]}")
            self.compare(expected.error, actual.error, "raised")
        else:
            root = next((n for t, n in _ROOTS if isinstance(expected.value, t)), None)
            self.compare(expected.value, actual.value, root or "result")
        self.compare(
            [f"{c.__name__}: {m}" for c, m in expected.warnings],
            [f"{c.__name__}: {m}" for c, m in actual.warnings],
            "warnings",
        )

    def compare(self, a, b, path: str) -> None:
        if isinstance(a, np.dtype) and isinstance(b, np.dtype):
            if a != b:
                _fail(path, f"dtype {a} != {b}")
            return
        if type(a).__name__ != type(b).__name__:
            _fail(path, f"type {type(a).__name__} != {type(b).__name__}")
        if isinstance(a, _PATCH):
            self._patch(a, b, path)
        elif isinstance(a, _SPOOL):
            self._spool(a, b, path)
        elif isinstance(a, _COORDS):
            self._coords(a, b, path)
        elif isinstance(a, _COORD):
            self._coord(a, b, path)
        elif isinstance(a, pd.DataFrame):
            self._frame(a, b, path)
        elif isinstance(a, np.ndarray):
            self._array(a, b, path)
        elif isinstance(a, pint.Quantity | pint.Unit | BaseException):
            if str(a) != str(b):
                _fail(path, f"{_short(str(a))} != {_short(str(b))}")
            if isinstance(a, pint.Quantity):
                self.compare(a.magnitude, b.magnitude, f"{path}.magnitude")
        elif isinstance(a, Mapping):
            self._mapping(a, b, path)
        elif isinstance(a, list | tuple):
            self._sequence(a, b, path)
        elif hasattr(a, "model_dump") and not isinstance(a, type):
            self.compare(a.model_dump(), b.model_dump(), path)
        else:
            self._scalar(a, b, path)

    def _patch(self, a, b, path):
        self.compare(a.dims, b.dims, f"{path}.dims")
        self.compare(a.coords, b.coords, f"{path}.coords")
        self._array(np.asarray(a.data), np.asarray(b.data), f"{path}.data")
        self.compare(a.attrs, b.attrs, f"{path}.attrs")

    def _spool(self, a, b, path):
        self.compare(len(a), len(b), f"len({path})")
        self.compare(a.get_contents(), b.get_contents(), f"{path}.get_contents()")
        self._sequence(list(a), list(b), path)

    def _coords(self, a, b, path):
        self.compare(a.dims, b.dims, f"{path}.dims")
        self.compare(tuple(a.keys()), tuple(b.keys()), f"{path}.keys()")
        self.compare(a.dim_map, b.dim_map, f"{path}.dim_map")
        for name in a.keys():
            self.compare(a.get_coord(name), b.get_coord(name), f"{path}[{name!r}]")

    def _coord(self, a, b, path):
        for name in COORD_FIELDS:
            self.compare(_get(a, name), _get(b, name), f"{path}.{name}")
        for name in COORD_CALLS:
            self.compare(_call(a, name), _call(b, name), f"{path}.{name}()")
        runs = [_run_kind(x) for x in (a, b)]
        self.compare(runs[0], runs[1], f"{path}.runs")
        if runs[0] and len(runs[0]) > 1:
            parts = [[(len(s), s.step) for s in x.segments] for x in (a, b)]
            self.compare(parts[0], parts[1], f"{path}.segments")

    def _frame(self, a, b, path):
        self.compare(list(a.columns), list(b.columns), f"{path}.columns")
        if not a.index.equals(b.index):
            self.compare(list(a.index), list(b.index), f"{path}.index")
        for i, name in enumerate(a.columns):
            col, x, y = f"{path}[{name!r}]", a.iloc[:, i], b.iloc[:, i]
            if x.dtype != y.dtype:
                _fail(f"{col}.dtype", f"{x.dtype} != {y.dtype}")
            # Extension values go as objects, since numpy's form can be lossy.
            dtype = None if isinstance(x.dtype, np.dtype) else object
            self._array(x.to_numpy(dtype), y.to_numpy(dtype), f"{col}.iloc", name)

    def _array(self, a, b, path, name=None):
        if a.shape != b.shape:
            _fail(path, f"shape {a.shape} != {b.shape}")
        if a.dtype != b.dtype:
            _fail(path, f"dtype {a.dtype} != {b.dtype}")
        if a.dtype.hasobject:
            for index in np.ndindex(a.shape):
                self._value(name, a[index], b[index], _at(path, index))
            return
        if a.dtype.kind == "c":
            self._array(a.real, b.real, f"{path}.real")
            self._array(a.imag, b.imag, f"{path}.imag")
            return
        same = a == b
        if a.dtype.kind == "f":
            same |= np.isnan(a) & np.isnan(b)
        elif a.dtype.kind in "mM":
            same |= np.isnat(a) & np.isnat(b)
        if not np.all(same):
            index = tuple(int(i) for i in np.argwhere(~np.asarray(same))[0])
            _fail(_at(path, index), f"{_short(a[index])} != {_short(b[index])}")

    def _mapping(self, a, b, path):
        if set(a) != set(b):
            only = [sorted(map(str, set(x) - set(y))) for x, y in ((a, b), (b, a))]
            _fail(path, f"keys only in expected {only[0]}, only in actual {only[1]}")
        for key in a:
            self._value(key, a[key], b[key], f"{path}[{key!r}]")

    def _sequence(self, a, b, path):
        if len(a) != len(b):
            _fail(path, f"length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            self.compare(x, y, f"{path}[{i}]")

    def _value(self, name, a, b, path):
        """Compare a value found under name; ids pair rather than match."""
        if _is_id(name, a) and _is_id(name, b):
            return self._pair(a, b, path)
        self.compare(a, b, path)

    def _pair(self, a: str, b: str, path):
        """Pair two ids, which must pair the same way throughout."""
        if self._ids.setdefault(a, b) != b:
            _fail(path, f"id {a!r} pairs with {self._ids[a]!r} elsewhere, not {b!r}")
        if self._ids_back.setdefault(b, a) != a:
            _fail(path, f"id {b!r} pairs with {self._ids_back[b]!r} elsewhere")

    def _scalar(self, a, b, path):
        if isinstance(a, np.generic) and a.dtype != b.dtype:
            _fail(path, f"dtype {a.dtype} != {b.dtype}")
        if isinstance(a, complex | np.complexfloating):
            self._scalar(a.real, b.real, f"{path}.real")
            return self._scalar(a.imag, b.imag, f"{path}.imag")
        try:
            equal = a is b or bool(a == b) or (_is_null(a) and _is_null(b))
        except Exception as exc:
            msg = f"{path}: cannot compare {type(a).__name__}"
            raise TypeError(msg) from exc
        if not equal:
            _fail(path, f"{_short(a)} != {_short(b)}")
