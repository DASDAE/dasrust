"""
Lazy arrays made natively from columns: dascore's `Recipe.from_columns` at
the boundary.
"""

import pickle
from unittest import mock

import dascore
import numpy as np
import pytest
from dascore.lazy.array import LazyArray as DascoreLazyArray
from dascore.lazy.recipe import Recipe

from boundary import assert_same, run
from daso3.lazy.array import LazyArray

# past the texts a column holds as codes
COUNT = 70
TOTAL = COUNT * 30


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """The sources of DASDAE files of (distance, time) windows, 20 by 30."""
    folder = tmp_path_factory.mktemp("columns")
    patch = dascore.get_example_patch()
    out = []
    for i in range(COUNT):
        piece = patch.select(time=(i, i + 30), distance=(0, 20), samples=True)
        path = folder / f"f_{i:03d}.h5"
        dascore.write(piece.update(data=piece.data * (i + 1)), path, "DASDAE")
        out.append(dascore.read(path)[0]._source)
    return out


def _columns(sources, **given):
    """The columns of these sources, as from_columns takes them."""
    first = sources[0]
    out = {
        "path": [s.path for s in sources],
        "shape": [s.shape for s in sources],
        "format": first.format,
        "version": first.version,
        "source_dtype": first.dtype,
        "key": [s.key for s in sources],
        "origin_id": [s.origin_id for s in sources],
        "extent": [s.extent for s in sources],
        "start": [[w[0] for w in s.windows] for s in sources],
        "axis": 1,
    }
    return out | given


def _described(array):
    """What an array says of itself, and its values."""
    return (array.shape, array.dtype, array.data_id, np.asarray(array))


def _both(columns, native=True):
    """
    The array dascore and daso3 make of the same columns; daso3 making it
    without dascore's recipe where native.
    """
    columns = dict(columns)
    path, shape = columns.pop("path"), columns.pop("shape")
    expected = run(
        lambda: _described(
            DascoreLazyArray(Recipe.from_columns(path, shape, **columns))
        )
    )
    made = Recipe.from_columns
    with mock.patch.object(Recipe, "from_columns", wraps=made) as dascore_s:
        actual = run(lambda: _described(LazyArray.from_columns(path, shape, **columns)))
    assert dascore_s.called != native
    assert_same(expected, actual, provenance=False)


def _windows(sources, lengths):
    """The sources cut along time to these lengths, from their starts."""
    return [s[:, : int(n)] for s, n in zip(sources, lengths, strict=False)]


class TestFromColumns:
    """An array made from columns is dascore's, made natively."""

    @pytest.mark.parametrize(
        "given",
        [
            {},
            {"axis": 0},
            {"axis": -1, "dtype": "f4"},
            {"axis": -2},
            {"origin_id": ""},
            {"key": "", "origin_id": "", "base_uri": "/"},
        ],
    )
    def test_laid_along_an_axis(self, stored, given):
        """Members laid end to end, each column given in each form."""
        _both(_columns(stored, **given))

    def test_one_shape_every_member_shares(self, stored):
        """A flat shape is every member's."""
        _both(_columns(stored, shape=stored[0].shape, start=None, extent=None))

    def test_members_of_differing_lengths(self, stored):
        """Members of irregular lengths, read from windows of their arrays."""
        rng = np.random.default_rng(3)
        sources = _windows(stored, rng.integers(1, 31, COUNT))
        _both(_columns(sources))

    def test_one_member(self, stored):
        """A single member is the whole array."""
        _both(_columns(stored[:1]))

    def test_neighbours_reading_one_source(self, stored):
        """Members reading the same array, one after another."""
        sources = [stored[0], stored[0], stored[1], stored[1], stored[0]]
        _both(_columns(sources))

    @pytest.mark.parametrize(
        "given",
        [
            {"cast_via": "f4"},
            {"source_dtype": ["f8"] * COUNT},
            {"shape": [(20, 30)] * (COUNT - 1) + [(20, 0)]},
            {"shape": [(20, 30)] * (COUNT - 1) + [(19, 30)]},
        ],
    )
    def test_dascore_makes_what_columns_do_not_hold(self, stored, given):
        """Casts, per member dtypes, empty and uneven members: dascore's."""
        columns = _columns(stored, **given)
        if "shape" in given:
            columns.pop("start")
            columns.pop("extent")
        _both(columns, native=False)

    @pytest.mark.parametrize(
        "given",
        [
            {"path": [""] * COUNT},
            {"path": []},
            {"start": [(0, 5)] * COUNT},
            {"format": None},
            {"axis": 2},
        ],
    )
    def test_refused_as_dascore_refuses(self, stored, given):
        """Blank paths, no members, windows past their arrays, bad axes."""
        columns = _columns(stored, **given)
        if given.get("path") == []:
            columns |= {"shape": np.zeros((0, 2), int), "start": None, "extent": None}
            columns |= {"key": "", "origin_id": ""}
        path, shape = columns.pop("path"), columns.pop("shape")
        expected = run(lambda: Recipe.from_columns(path, shape, **columns))
        actual = run(lambda: LazyArray.from_columns(path, shape, **columns))
        assert_same(expected, actual, provenance=False)


class TestPickling:
    """An array made from columns pickles as the array it holds."""

    def test_round_trip(self, stored):
        """Unpickled, it holds the samples, read-only."""
        array = LazyArray.from_columns(**_columns(stored))
        back = pickle.loads(pickle.dumps(array))
        assert np.array_equal(np.asarray(back), np.asarray(array))
        assert not np.asarray(back).flags.writeable
