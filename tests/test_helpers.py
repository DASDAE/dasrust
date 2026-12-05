"""Drift checks for small helpers implemented at the Python boundary."""

import warnings

import dascore
import numpy as np
import pytest
from dascore.core._spool_inventory import _fully_open as reference_fully_open
from dascore.io._index.query import _is_collection as reference_is_collection
from dascore.utils.misc import is_range as reference_is_range
from dascore.utils.misc import suppress_warnings as reference_suppress_warnings
from dascore.utils.patch import _maybe_add_history_str as reference_history
from dascore.xarray.patch import _is_temporal as reference_is_temporal

from daso3._helpers import (
    fully_open,
    is_collection,
    is_range,
    is_temporal,
    maybe_add_history_str,
    suppress_warnings,
)


def _outcome(function, *args):
    """Compare values or the exception type and message at a helper boundary."""
    try:
        return "value", function(*args)
    except Exception as error:
        return "error", type(error), str(error)


class TestSelectors:
    """Container checks retain the pinned selector distinctions."""

    @pytest.mark.parametrize(
        "value",
        [None, ..., (), (1,), (1, 2), (1, 2, 3), [1, 2], slice(1, 2), np.arange(2)],
    )
    def test_is_range(self, value):
        """Only a tuple pair states a range."""
        assert _outcome(is_range, value) == _outcome(reference_is_range, value)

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
        assert _outcome(is_collection, value) == _outcome(
            reference_is_collection, value
        )

    @pytest.mark.parametrize(
        "value",
        [
            None,
            ...,
            (),
            (None,),
            (None, None),
            (None, ...),
            (..., None),
            (..., ...),
            (0, None),
            (None, 0),
            (None, None, None),
            [None, None],
            slice(None),
            np.array([None, None]),
        ],
    )
    def test_fully_open(self, value):
        """Each endpoint must explicitly leave its bound open."""
        assert _outcome(fully_open, value) == _outcome(reference_fully_open, value)


class TestTemporalDtypes:
    """Time dtype recognition retains numpy coercion and errors."""

    @pytest.mark.parametrize(
        "dtype",
        [
            np.dtype("datetime64[ns]"),
            np.dtype("timedelta64[D]"),
            np.datetime64,
            np.timedelta64,
            "datetime64[s]",
            "timedelta64[ms]",
            "float64",
            np.int64,
            np.dtype("O"),
            np.dtype([("time", "datetime64[ns]")]),
            None,
            "not-a-dtype",
        ],
    )
    def test_is_temporal(self, dtype):
        """Only time and duration dtypes carry their own units."""
        assert _outcome(is_temporal, dtype) == _outcome(reference_is_temporal, dtype)


def _history_outcome(function, history, text):
    """Observe attributes, identity and unchanged input history together."""
    attrs = dascore.PatchAttrs(history=history)
    try:
        result = function(attrs, text)
        return result.model_dump(), result is attrs, attrs.history
    except Exception as error:
        return type(error), str(error), attrs.history


class TestHistory:
    """History writes consult public configuration for each call."""

    @pytest.mark.parametrize("mode", ["standard", "disabled"])
    @pytest.mark.parametrize("history", [[], ["previous"]])
    @pytest.mark.parametrize("text", [None, "", 0, "next", 3, np.arange(2)])
    def test_maybe_add_history_str(self, mode, history, text):
        """Recording preserves inputs and retains attrs validation errors."""
        with dascore.config_context(patch_history=mode):
            assert _history_outcome(
                maybe_add_history_str, history, text
            ) == _history_outcome(reference_history, history, text)


def _warning_outcome(function, options, fail):
    """Observe filtering, yielded records, errors and restored outer filters."""
    result = None
    caught = None
    with warnings.catch_warnings(record=True) as outer:
        warnings.simplefilter("always")
        try:
            with function(**options) as caught:
                warnings.warn("keep this", UserWarning, stacklevel=1)
                warnings.warn("quiet this", RuntimeWarning, stacklevel=1)
                if fail:
                    raise RuntimeError("from context body")
        except Exception as error:
            result = type(error), str(error)
        warnings.warn("after context", UserWarning, stacklevel=1)
    records = None if caught is None else [(x.category, str(x.message)) for x in caught]
    return result, records, [(x.category, str(x.message)) for x in outer]


class TestWarnings:
    """Warning scopes behave like the reference for filters and errors."""

    @pytest.mark.parametrize("fail", [False, True])
    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"category": UserWarning},
            {"message": "quiet"},
            {"message": "quiet", "record": True},
            {"action": "always", "record": True},
            {"category": RuntimeWarning, "action": "error"},
            {"message": "keep", "action": "error"},
            {"message": ""},
            {"action": "not-an-action"},
            {"category": int},
            {"message": "["},
            {"message": 3},
        ],
    )
    def test_suppress_warnings(self, options, fail):
        """A filter restores outer warning behavior on success and failure."""
        assert _warning_outcome(suppress_warnings, options, fail) == _warning_outcome(
            reference_suppress_warnings, options, fail
        )
