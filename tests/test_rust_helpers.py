"""Parity tables for the Python values normalized by Rust bindings."""

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from dascore.compat import is_array
from dascore.core.processor import _is_dascores, _subclasses
from dascore.io._index.query import _is_collection
from dascore.utils._chunk_plan import _validate_on_missing_dim
from dascore.utils.array_api import _as_numpy_dtype
from dascore.utils.misc import (
    _matches_prefix_suffix,
    _to_slice,
    all_close,
    is_range,
    iterate,
    unbyte,
    validate_warn_level,
)
from dascore.utils.paths import (
    coerce_to_local_path,
    coerce_to_upath,
    directory_writable,
    is_local_path,
)
from upath import UPath

from dasrust import _engine

REFERENCE = {
    "is_range": is_range,
    "is_array": is_array,
    "is_collection": _is_collection,
    "iterate": iterate,
    "unbyte": unbyte,
    "matches_prefix_suffix": _matches_prefix_suffix,
    "to_slice": _to_slice,
    "all_close": all_close,
    "as_numpy_dtype": _as_numpy_dtype,
    "is_dascores": _is_dascores,
    "subclasses": _subclasses,
    "coerce_to_upath": coerce_to_upath,
    "coerce_to_local_path": coerce_to_local_path,
    "is_local_path": is_local_path,
    "directory_writable": directory_writable,
    "validate_warn_level": validate_warn_level,
    "validate_on_missing_dim": _validate_on_missing_dim,
}


def _owned(name):
    return getattr(_engine, name)


def _result(function, args, iterable=False):
    try:
        value = function(*args)
        return (None, tuple(value) if iterable else value)
    except Exception as error:
        return type(error), str(error)


def _same(name, args):
    expected = _result(REFERENCE[name], args, name in {"iterate", "subclasses"})
    actual = _result(_owned(name), args, name in {"iterate", "subclasses"})
    assert actual[0] is expected[0]
    if expected[0] is not None:
        assert actual[1] == expected[1]
    else:
        np.testing.assert_equal(actual[1], expected[1])


class LegacySequence:
    """An old-style iterable that is not an Iterable ABC instance."""

    def __getitem__(self, index):
        if index:
            raise IndexError(index)
        return 7


class NamedDtype:
    """A dtype from another array namespace, without importing that backend."""

    def __str__(self):
        return "backend.float32"


class Fspath:
    """A filesystem protocol object outside Path and UPath."""

    def __fspath__(self):
        return "."


class TestScalarHelpers:
    """Each local helper is exercised against the dependency at the pin."""

    @pytest.mark.parametrize("name", ["is_range", "is_array", "iterate"])
    @pytest.mark.parametrize(
        "value",
        [
            None,
            "abc",
            b"ab",
            4,
            (),
            (None, Ellipsis),
            (1,),
            [1, 2],
            {"a": 1},
            np.array([1, 2]),
            LegacySequence(),
        ],
    )
    def test_collection(self, name, value):
        """Ranges, arrays, and iterable coercion preserve container behavior."""
        _same(name, (value,))

    @pytest.mark.parametrize(
        "value",
        [
            None,
            "ab",
            b"ab",
            2,
            np.int64(2),
            np.array(2),
            np.arange(2),
            [],
            (),
            set(),
            frozenset(),
            {},
            range(2),
        ],
    )
    def test_is_collection(self, value):
        """Membership selectors include arrays but exclude general iterables."""
        _same("is_collection", (value,))

    @pytest.mark.parametrize(
        "factory", [lambda: iter([1, 2]), lambda: (x for x in [1, 2])]
    )
    def test_iterators(self, factory):
        """Iterator values pass through without eager consumption."""
        own, original = factory(), factory()
        assert _owned("iterate")(own) is own
        assert REFERENCE["iterate"](original) is original
        assert list(own) == list(original)

    @pytest.mark.parametrize(
        "value",
        [b"plain", "already", np.bytes_(b"utf8"), b"\xff", bytearray(b"abc"), None, 1],
    )
    def test_unbyte(self, value):
        """Only byte strings decode, with UTF-8 errors preserved."""
        _same("unbyte", (value,))

    @pytest.mark.parametrize(
        "value",
        [
            slice(1, 8, 2),
            0,
            -1,
            -3,
            True,
            np.int8(127),
            2**70,
            None,
            Ellipsis,
            (1, 5),
            (Ellipsis, None),
            [2, 8],
            "ab",
            {"a": 1, "b": 2},
            (),
            (1,),
            (1, 2, 3),
            1.5,
        ],
    )
    def test_to_slice(self, value):
        """Scalar selection preserves axes and open negative ends."""
        _same("to_slice", (value,))

    @pytest.mark.parametrize(
        "value",
        [
            np.dtype("float64"),
            np.dtype([("x", "i4")]),
            "float32",
            "backend.float64",
            NamedDtype(),
            "bad-kind",
            int,
            None,
        ],
    )
    def test_dtype(self, value):
        """Existing dtypes survive and foreign names parse or fail alike."""
        _same("as_numpy_dtype", (value,))

    @pytest.mark.parametrize(
        "name", ["dascore", "dascore.proc", "dascore_plugin", "other.dascore", "", None]
    )
    def test_root(self, name):
        """Only an exact package root qualifies."""
        _same("is_dascores", (SimpleNamespace(__module__=name),))

    @pytest.mark.parametrize(
        "policy", ["warn", "raise", "ignore", "drop", "bad", None, [], 0]
    )
    @pytest.mark.parametrize("name", ["behavior", "on_error"])
    def test_warn_policy(self, policy, name):
        """Accepted policies and refusals include the stated argument name."""
        _same("validate_warn_level", (policy, name))

    @pytest.mark.parametrize("policy", ["raise", "drop", "ignore", "bad", None, [], 0])
    def test_missing_policy(self, policy):
        """Missing dimensions accept exactly the two supported policies."""
        _same("validate_on_missing_dim", (policy,))


class TestArrayComparison:
    """Nulls, dtype fallback, and shapes preserve the comparison contract."""

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            ([1.0], [1 + 1e-8]),
            ([np.nan], [3.0]),
            ([None], [None]),
            ([1], [[1]]),
            ([], []),
            (["x"], ["x"]),
            (["x"], ["y"]),
            ([1 + 2j], [1 + 2j]),
            (
                np.array(["NaT"], dtype="datetime64[ns]"),
                np.array(["NaT"], dtype="datetime64[ns]"),
            ),
            (
                np.array(["2001"], dtype="datetime64[Y]"),
                np.array(["2001"], dtype="datetime64[Y]"),
            ),
            (np.array([1, None], dtype=object), np.array([1, None], dtype=object)),
            ([float("inf")], [float("inf")]),
            ([1, 2], [1, 3]),
        ],
    )
    def test_all_close(self, left, right):
        """Numeric nulls and nonnumeric fallback have distinct semantics."""
        _same("all_close", (left, right))


class TestPatterns:
    """Prefix and suffix patterns retain regex and cache-key behavior."""

    @pytest.mark.parametrize(
        ("value", "suffixes", "prefixes"),
        [
            ("time_min", ("min", "max"), ("time",)),
            ("time_min_extra", "min", "time"),
            ("other_min", "min", "time"),
            ("time_min", "min", None),
            ("timeX_min", "min", "time."),
            ("a_max", (), None),
            ("a_max", "max", ()),
            ("a_max", ["max"], None),
            ("a_max", "max", ["a"]),
            ("a_max", "[", None),
            (None, "max", None),
            ("a_max", 2, None),
        ],
    )
    def test_match(self, value, suffixes, prefixes):
        """Patterns remain regexes and require hashable alternatives."""
        _same("matches_prefix_suffix", (value, suffixes, prefixes))


class TestPaths:
    """Path conversions preserve URI handling and identity fast paths."""

    @pytest.mark.parametrize(
        "name", ["coerce_to_upath", "coerce_to_local_path", "is_local_path"]
    )
    @pytest.mark.parametrize(
        "value",
        [
            ".",
            "./a",
            Path("a"),
            UPath("a"),
            "file:///tmp/a",
            "local:///tmp/a",
            "memory://a",
            "http://example.test/a",
            "not-a-real-protocol://a",
            1,
            None,
            Fspath(),
        ],
    )
    def test_path(self, name, value):
        """Plain paths, URI schemes, and invalid input retain their behavior."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _same(name, (value,))

    @pytest.mark.parametrize(
        "name, factory", [("coerce_to_local_path", Path), ("coerce_to_upath", UPath)]
    )
    def test_identity(self, name, factory):
        """An already converted path is returned unchanged."""
        value = factory("a")
        assert _owned(name)(value) is value
        assert REFERENCE[name](value) is value

    @pytest.mark.parametrize(
        "kind", ["directory", "missing", "file", "readonly", "invalid"]
    )
    def test_writable(self, tmp_path, kind):
        """Probes create directories, reject files, and preserve type errors."""

        def prepare(side):
            path = tmp_path / side
            if kind == "invalid":
                return None
            if kind == "file":
                path.write_text("occupied")
            elif kind in {"directory", "readonly"}:
                path.mkdir()
                if kind == "readonly":
                    path.chmod(0o555)
            else:
                path = path / "nested"
            return path

        expected, actual = prepare("reference"), prepare("owned")
        try:
            assert _result(_owned("directory_writable"), (actual,)) == _result(
                REFERENCE["directory_writable"], (expected,)
            )
            if expected is not None:
                assert actual.is_dir() == expected.is_dir()
                assert actual.is_file() == expected.is_file()
        finally:
            if kind == "readonly":
                expected.chmod(0o755)
                actual.chmod(0o755)


class TestSubclassWalk:
    """A depth-first walk retains duplicate visits in a diamond."""

    @pytest.mark.parametrize("diamond", [False, True])
    def test_subclasses(self, diamond):
        """The traversal is depth first and visits diamond leaves twice."""

        class Root:
            pass

        class Left(Root):
            pass

        class Right(Root):
            pass

        if diamond:

            class Leaf(Left, Right):
                pass
        else:

            class Leaf(Left):
                pass

        _same("subclasses", (Root,))
        assert Leaf in tuple(_owned("subclasses")(Root))
