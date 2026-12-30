"""
Compare what dascore and dasrust give back, through public API only.

`run` records what a call gives back: its result or exception, and the
warnings it issued. `assert_same` compares two of those and names the first
path where they differ, such as `patch.coords['time'].step`. `both` runs one
callable against each library and compares the two.

Differences come in two tiers. The contract blocks: results, ids, dtypes,
the warnings dascore issues on purpose (in any order, as dascore issues
some in set order), and the class and message of dascore's own
exceptions. The incidental tier is counted in `LEDGER` and passes: the
message of an exception Python or numpy raises (an AssertionError,
TypeError, OverflowError, ZeroDivisionError or MemoryError, numpy's ufunc
refusals and allocation failures among them), which still matches by that
builtin class; numpy's RuntimeWarnings and deprecations, and the warnings
pandas issues about its own next versions, from inside dascore's frames;
the unit pandas gives a missing duration among objects; and the input a
pydantic ValidationError shows. So is an integer overflow
that dasrust refuses, beside which dascore's wrapped value says nothing.

A spool's contents and reports type a column by its kind where dascore's
infers it from the rows (docs/deviations.md): outside the base, size, time,
distance and report columns, their values compare with every null alike,
and a dtype difference is counted.

On the dasrust side every patch, patch metadata, coordinate, manager and
summary must be dasrust's own class.

Ids compare exactly, except those from a random root (a patch made in
memory, an object array's labels): an id dascore gives differently when the
call runs again pairs with dasrust's, one to one throughout.
"""

import re
import reprlib
import traceback
import warnings
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import dascore
import numpy as np
import pandas as pd
import pint
from dascore.utils.identity import _WARNED_RANDOM_IDS
from pandas.errors import PandasChangeWarning
from pydantic_core import ValidationError

import dasrust

ID_FIELDS = frozenset({"origin_id", "data_id"})
# Paths naming what a run made afresh: a live patch's instance, a plan's token.
RANDOM_SCHEMES = ("memorypatch://", "plan://")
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
)
# Methods whose results are compared too, called with no arguments.
COORD_CALLS = ("min", "max", "__str__")
# The builtin classes an exception Python or numpy raises matches by.
FAILURES = (AssertionError, TypeError, OverflowError, ZeroDivisionError, MemoryError)
# The columns of contents and report frames whose dtypes are dascore's.
DTYPED = frozenset(
    {
        "source_path",
        "source_format",
        "source_version",
        "source_patch_key",
        "dims",
        "dtype",
        "data_size",
        "gap_size",
        "span",
        "gap_total",
        "covered",
        "coverage",
        "missing",
        "group_id",
    }
    | {f"{n}{end}" for n in ("time", "distance") for end in ("_min", "_max", "_step")}
)
# Incidental differences seen by passing comparisons, by kind.
LEDGER: Counter[str] = Counter()
# The warning of planning that reads labels.
_READS = re.compile(
    r"DASCoreWarning: Planning read the '\w+'(, '\w+')* labels of \d+ file\(s\), .*"
)
_short = reprlib.Repr(maxstring=60, maxother=60).repr


@dataclass(frozen=True)
class Outcome:
    """What one call gave back."""

    value: Any = None
    error: Exception | None = None
    warnings: tuple[tuple[type[Warning], str], ...] = ()


def run(fn: Callable, *args, **kwargs) -> Outcome:
    """Call fn, recording its result or exception and every warning issued."""
    # dascore warns of a random id once a session; each call starts afresh
    _WARNED_RANDOM_IDS.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value, error = fn(*args, **kwargs), None
        except Exception as exc:
            value, error = None, exc
    issued = tuple((w.category, str(w.message)) for w in caught)
    _let_go(error)
    return Outcome(value, error, issued)


def _let_go(exc: BaseException | None):
    """Clear the locals of the frames an error and those it chains passed,
    so what they held open (a spool's index file) closes before the other
    library's run, which Windows needs before the file can be removed.
    """
    seen = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        while exc is not None and id(exc) not in seen:
            seen.add(id(exc))
            traceback.clear_frames(exc.__traceback__)
            exc = exc.__cause__ or exc.__context__


def assert_same(
    expected: Outcome,
    actual: Outcome,
    again: Callable[[], Outcome] | None = None,
    provenance: bool = True,
    reads: bool = False,
) -> None:
    """
    Raise AssertionError naming the first path where two outcomes differ.

    `again` reruns the expected call, to tell ids from random roots; without
    it every id compares exactly. `provenance` checks that the actual side's
    coordinates are dasrust's. `reads` allows the actual side one warning more,
    that planning read labels (docs/deviations.md, "Rows of a sum that do not
    identify their labels are read").
    """
    __tracebackhide__ = True
    comparer = _Comparer(provenance, again)
    comparer.reads = reads
    comparer.outcomes(expected, actual)
    LEDGER.update(comparer.incidental)


def both(fn: Callable, *args, reads: bool = False, **kwargs) -> Outcome:
    """Run fn(dc, ...) with dc as dascore and as dasrust; compare the outcomes,
    with `reads` as `assert_same` does.
    """
    __tracebackhide__ = True
    expected = run(fn, dascore, *args, **kwargs)
    actual = run(fn, dasrust, *args, **kwargs)
    again = lambda: run(fn, dascore, *args, **kwargs)  # noqa: E731
    assert_same(expected, actual, again, reads=reads)
    return actual


def _refused(obj) -> bool:
    """Whether obj is dasrust's refusal of an integer overflow, where dascore
    goes on with numpy's wrapped value (docs/deviations.md).
    """
    said = r"(add|subtract|multiply|divide) overflows \w+"
    return isinstance(obj, OverflowError) and bool(re.match(said, str(obj)))


def take_ledger() -> Counter[str]:
    """The incidental counts since the last take, clearing them."""
    out = Counter(LEDGER)
    LEDGER.clear()
    return out


def _types(name: str) -> tuple[type, ...]:
    """The classes a dotted name gives in dascore and in dasrust."""
    found = []
    for obj in (dascore, dasrust):
        for part in name.split("."):
            obj = getattr(obj, part)
        found.append(obj)
    return tuple(dict.fromkeys(found))


_PATCH = _types("Patch")
_META = _types("PatchMeta")
_SPOOL = _types("BaseSpool")
_COORDS = _types("CoordManager")
_COORD = dascore.core.coords.BaseCoord
# What dasrust must make itself rather than forward.
_PRODUCED = (
    dascore.PatchMeta,
    dascore.core.coords.BaseCoord,
    dascore.core.coords.CoordSummary,
    dascore.core.coordmanager.CoordManager,
)
_ROOTS = (
    (_PATCH, "patch"),
    (_META, "meta"),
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
    """A method's result, or the exception calling it raised; its warnings
    were compared where the call that made obj was.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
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
    """Whether a value found under name is an id."""
    if not isinstance(value, str) or not value:
        return False
    return name in ID_FIELDS or (
        name == "source_path" and value.startswith(RANDOM_SCHEMES)
    )


def _is_null(value) -> bool:
    if isinstance(value, float | np.floating):
        return value != value
    if isinstance(value, np.datetime64 | np.timedelta64):
        return bool(np.isnat(value))
    return False


def _failure(error: BaseException) -> type | None:
    """
    The builtin class an exception Python or numpy raised matches by; None
    for one raised on purpose, which matches by class and message.
    """
    if type(error).__module__.split(".")[0] not in ("builtins", "numpy"):
        return None
    return next((x for x in FAILURES if isinstance(error, x)), None)


def _lines(error: ValidationError) -> list:
    """What a ValidationError says, without the input it shows."""
    out = []
    for line in error.errors(include_url=False, include_input=False):
        inner = line.get("ctx", {}).get("error")
        said = None if line["type"] == "assertion_error" else line["msg"]
        out.append((line["type"], line["loc"], type(inner).__name__, said))
    return out


class _Comparer:
    """One comparison, holding the pairing of ids it has seen."""

    def __init__(self, provenance=False, again=None):
        self._provenance = provenance
        self._again = again
        self._random: set[str] | None = None
        self._expected = Outcome()
        self._ids: dict[str, str] = {}
        self._ids_back: dict[str, str] = {}
        self.incidental: Counter[str] = Counter()
        self.reads = False

    def outcomes(self, expected: Outcome, actual: Outcome) -> None:
        self._expected = expected
        if _refused(actual.error):
            self.incidental["integer overflow"] += 1
            return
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
        # (dascore warns of what it makes of wrapped values)
        if not self.incidental["integer overflow"]:
            self._warnings(expected.warnings, actual.warnings)

    def compare(self, a, b, path: str) -> None:
        if _refused(b):
            self.incidental["integer overflow"] += 1
            return
        if isinstance(a, BaseException) and isinstance(b, BaseException):
            return self._error(a, b, path)
        if isinstance(a, np.dtype) and isinstance(b, np.dtype):
            if a != b:
                _fail(path, f"dtype {a} != {b}")
            return
        if type(a).__name__ != type(b).__name__:
            _fail(path, f"type {type(a).__name__} != {type(b).__name__}")
        if self._provenance and isinstance(a, _PRODUCED):
            _check_made_by_dasrust(b, path)
        if isinstance(a, _PATCH):
            self._patch(a, b, path)
        elif isinstance(a, _META):
            self._meta(a, b, path)
        elif isinstance(a, _SPOOL):
            self._spool(a, b, path)
        elif isinstance(a, _COORDS):
            self._coords(a, b, path)
        elif isinstance(a, _COORD):
            self._coord(a, b, path)
        elif isinstance(a, pd.DataFrame):
            self._frame(a, b, path)
        elif isinstance(a, pd.Series):
            self._frame(a.to_frame(), b.to_frame(), path)
        elif isinstance(a, np.ndarray):
            self._array(a, b, path)
        elif isinstance(a, pint.Quantity | pint.Unit):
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

    def _error(self, a, b, path):
        failure = _failure(a)
        if failure is not None:
            if _failure(b) is not failure:
                _fail(path, f"class {type(a).__name__} != {type(b).__name__}")
            if str(a) != str(b):
                self.incidental[f"{failure.__name__} message"] += 1
            return
        if type(a).__name__ != type(b).__name__:
            _fail(path, f"class {type(a).__name__} != {type(b).__name__}")
        if isinstance(a, ValidationError):
            self.compare(a.title, b.title, f"{path}.title")
            self.compare(_lines(a), _lines(b), f"{path}.errors()")
            if str(a) != str(b):
                self.incidental["ValidationError input"] += 1
        elif str(a) != str(b):
            _fail(path, f"{_short(str(a))} != {_short(str(b))}")

    def _warnings(self, a, b):
        # in any order: dascore issues some in the order a set iterates
        said = [
            sorted(f"{c.__name__}: {m}" for c, m in x if not _incidental(c, m))
            for x in (a, b)
        ]
        more = list((Counter(said[1]) - Counter(said[0])).elements())
        if self.reads and len(more) == 1 and _READS.fullmatch(more[0]):
            said[1].remove(more[0])
            self.incidental["labels read"] += 1
        self.compare(said[0], said[1], "warnings")
        for kind in (RuntimeWarning, DeprecationWarning, PandasChangeWarning):
            seen = [
                Counter(m for c, m in x if issubclass(c, kind) and _incidental(c, m))
                for x in (a, b)
            ]
            if seen[0] != seen[1]:
                self.incidental[kind.__name__] += 1

    def _patch(self, a, b, path):
        self.compare(a.dims, b.dims, f"{path}.dims")
        self.compare(a.coords, b.coords, f"{path}.coords")
        self._array(np.asarray(a.data), np.asarray(b.data), f"{path}.data")
        # a dasrust spool's patches are on lazy[dasrust], then dasrust, where
        # dascore's are on none (docs/deviations.md)
        on = b.backend
        if a.backend is None and str(on) in ("dasrust", "lazy[dasrust]"):
            on = None
        self.compare(a.backend, on, f"{path}.backend")
        self.compare(a.attrs, b.attrs, f"{path}.attrs")

    def _meta(self, a, b, path):
        self.compare(a.dims, b.dims, f"{path}.dims")
        self.compare(a.coords, b.coords, f"{path}.coords")
        self.compare(a.dtype, b.dtype, f"{path}.dtype")
        self.compare(a.attrs, b.attrs, f"{path}.attrs")

    def _spool(self, a, b, path):
        self.compare(len(a), len(b), f"len({path})")
        self.compare(a.get_contents(), b.get_contents(), f"{path}.get_contents()")
        self._sequence(list(a), list(b), path)

    def _coords(self, a, b, path):
        self.compare(a.dims, b.dims, f"{path}.dims")
        self.compare(a.scalar, b.scalar, f"{path}.scalar")
        self.compare(a.shape, b.shape, f"{path}.shape")
        self.compare(tuple(a.keys()), tuple(b.keys()), f"{path}.keys()")
        self.compare(a.dim_map, b.dim_map, f"{path}.dim_map")
        for name in a.keys():
            self.compare(a.get_coord(name), b.get_coord(name), f"{path}[{name!r}]")

    def _coord(self, a, b, path):
        for name in COORD_FIELDS:
            self.compare(_get(a, name), _get(b, name), f"{path}.{name}")
        ids = (_get(a, "data_id"), _get(b, "data_id"))
        self._value("data_id", *ids, f"{path}.data_id")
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
        contents = "source_path" in a.columns or "group_id" in a.columns
        for i, name in enumerate(a.columns):
            col, x, y = f"{path}[{name!r}]", a.iloc[:, i], b.iloc[:, i]
            if contents and name not in DTYPED:
                if x.dtype != y.dtype:
                    self.incidental["contents dtype"] += 1
                self._array(_alike(x), _alike(y), f"{col}.iloc", name)
                continue
            if x.dtype != y.dtype:
                if {x.dtype.kind, y.dtype.kind} == {"m"} and _missing(x, y):
                    self.incidental["a missing duration's unit"] += 1
                    continue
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
        # a chain of calls ends where dasrust refuses an overflow
        a = a[: len(b)] if len(b) and _refused(b[-1]) else a
        if len(a) != len(b):
            _fail(path, f"length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            self.compare(x, y, f"{path}[{i}]")

    def _value(self, name, a, b, path):
        """Compare a value found under name; ids from random roots pair."""
        if _is_id(name, a) and _is_id(name, b):
            return self._id(a, b, path)
        self.compare(a, b, path)

    def _id(self, a: str, b: str, path):
        if a != b and a not in self._random_ids():
            _fail(path, f"id {a!r} != {b!r}")
        if self._ids.setdefault(a, b) != b:
            _fail(path, f"id {a!r} pairs with {self._ids[a]!r} elsewhere, not {b!r}")
        if self._ids_back.setdefault(b, a) != a:
            _fail(path, f"id {b!r} pairs with {self._ids_back[b]!r} elsewhere")

    def _random_ids(self) -> set[str]:
        """The expected ids a rerun of the expected call gives differently."""
        if self._random is None:
            probe = _Probe()
            if self._again is not None:
                probe.outcomes(self._expected, self._again())
            self._random = probe.random
        return self._random

    def _scalar(self, a, b, path):
        if isinstance(a, np.generic) and a.dtype != b.dtype:
            durations = isinstance(a, np.timedelta64) and isinstance(b, np.timedelta64)
            if durations and np.isnat(a) and np.isnat(b):
                self.incidental["a missing duration's unit"] += 1
                return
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


def _missing(*columns: pd.Series) -> bool:
    """Whether columns hold no value."""
    return all(x.isna().all() for x in columns)


def _alike(column: pd.Series) -> np.ndarray:
    """A column's values as objects: numbers as Python's, every null None."""
    out = np.empty(len(column), dtype=object)
    for i, value in enumerate(column.to_numpy(object)):
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            out[i] = None
        elif isinstance(value, np.integer | np.floating | np.bool_):
            out[i] = value.item()
        else:
            out[i] = value
    return out


def _incidental(category, message: str) -> bool:
    """Whether a warning is numpy's or pandas' own, not dascore's."""
    numpy = category is DeprecationWarning and "NumPy" in message
    return (
        category is RuntimeWarning or numpy or issubclass(category, PandasChangeWarning)
    )


def _check_made_by_dasrust(obj, path):
    """Fail unless dasrust made obj itself, rather than forwarding dascore's."""
    cls = type(obj)
    if cls.__module__.split(".")[0] != "dasrust":
        _fail(path, f"dasrust gave {cls.__module__}.{cls.__qualname__}")


class _Probe(_Comparer):
    """Two runs of one call, noting the ids that differ between them."""

    def __init__(self):
        super().__init__()
        self.random: set[str] = set()

    def _id(self, a: str, b: str, path):
        if a != b:
            self.random.add(a)
