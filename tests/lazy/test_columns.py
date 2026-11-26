"""
Lazy arrays made natively from columns, cut into pieces when asked for,
and joined by sharing their members: the array dascore's
`Recipe.from_sources` makes of the same sources, `Recipe.rechunk` and
`concat` at the boundary.
"""

import dataclasses
import pickle
from pathlib import Path

import dascore
import numpy as np
import pytest
from dascore.exceptions import ParameterError
from dascore.lazy.array import LazyArray as DascoreLazyArray
from dascore.lazy.recipe import Recipe, concat

import daso3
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


# the columns a source states for each of its own fields
_FIELDS = ("key", "origin_id")


def _both(sources, **given):
    """The array dascore makes of these sources, and daso3 of their columns."""
    columns = _columns(sources, **given)
    stated = {k: v for k, v in given.items() if k in _FIELDS}
    sources = [dataclasses.replace(x, **stated) for x in sources]
    placed = {k: columns[k] for k in ("axis", "base_uri", "dtype") if k in columns}
    recipe = Recipe.from_sources(sources, **placed)
    expected = run(lambda: _described(DascoreLazyArray(recipe)))
    actual = run(lambda: _described(LazyArray.from_columns(**columns)))
    assert_same(expected, actual, provenance=False)


def _windows(sources, lengths):
    """The sources cut along time to these lengths, from their starts."""
    return [s[:, : int(n)] for s, n in zip(sources, lengths, strict=False)]


class TestFromColumns:
    """An array made from columns is dascore's of the same sources."""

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
        _both(stored, **given)

    def test_text_of_no_width(self, stored):
        """A text dtype of no width is held at the width numpy allocates, as
        a lazy array of dascore's recipe of the sources is.
        """
        recipe = Recipe.from_sources(stored, axis=1, dtype="S0")
        expected = run(lambda: _described(LazyArray(recipe)))
        columns = _columns(stored, dtype="S0")
        actual = run(lambda: _described(LazyArray.from_columns(**columns)))
        assert_same(expected, actual, provenance=False)

    def test_one_shape_every_member_shares(self, stored):
        """A flat shape is every member's."""
        columns = _columns(stored, shape=stored[0].shape, start=None, extent=None)
        expected = run(lambda: _described(LazyArray.from_columns(**_columns(stored))))
        actual = run(lambda: _described(LazyArray.from_columns(**columns)))
        assert_same(expected, actual, provenance=False)

    def test_members_of_differing_lengths(self, stored):
        """Members of irregular lengths, read from windows of their arrays."""
        rng = np.random.default_rng(3)
        _both(_windows(stored, rng.integers(1, 31, COUNT)))

    def test_one_member(self, stored):
        """A single member is the whole array."""
        _both(stored[:1])

    def test_neighbours_reading_one_source(self, stored):
        """Members reading the same array, one after another."""
        _both([stored[0], stored[0], stored[1], stored[1], stored[0]])

    @pytest.mark.parametrize(
        "given",
        [
            {"cast_via": "f4"},
            {"source_dtype": ["f8"] * COUNT},
            {"shape": [(20, 30)] * (COUNT - 1) + [(20, 0)]},
            {"shape": [(20, 30)] * (COUNT - 1) + [(19, 30)]},
            {"key": None},
            {"path": [""] * COUNT},
            {"path": []},
            {"start": [(0, 5)] * COUNT},
            {"format": None},
            {"axis": 2},
            {"axis": None},
        ],
    )
    def test_refused(self, stored, given):
        """
        Casts, per member dtypes, empty and uneven members, blank texts, no
        members, windows past their arrays and bad axes: what the columns
        do not hold, which dascore's `from_sources` makes from sources.
        """
        columns = _columns(stored, **given)
        if "shape" in given:
            columns |= {"start": None, "extent": None}
        if given.get("path") == []:
            columns |= {"shape": np.zeros((0, 2), int), "key": "", "origin_id": ""}
        with pytest.raises(ParameterError, match="from_columns takes"):
            LazyArray.from_columns(**columns)


def _pieces(array, cuts, axis=1):
    """Each piece a rechunk gives, described."""
    return [_described(x) for x in array.rechunk(cuts, axis=axis)]


class TestRechunk:
    """An array cut at bounds gives dascore's pieces, each made when asked."""

    @pytest.mark.parametrize(
        "cuts", [[0, TOTAL], [0, 30, 60, TOTAL], [15, 45, 300, 301, 700], [100, 101]]
    )
    def test_pieces(self, stored, cuts):
        """Each piece is dascore's: its samples and its id."""
        recipe = Recipe.from_sources(stored, axis=1)
        expected = run(
            lambda: [
                _described(DascoreLazyArray(x)) for x in recipe.rechunk(cuts, axis=1)
            ]
        )
        actual = run(lambda: _pieces(LazyArray(recipe), cuts))
        assert_same(expected, actual, provenance=False)

    def test_a_sequence(self, stored):
        """Its length, positions as int makes them, and positions past it."""
        pieces = LazyArray.from_columns(**_columns(stored)).rechunk([0, 10, 20, 30], 1)
        assert len(pieces) == 3
        assert pieces[-1].shape == pieces[2].shape == pieces[2.0].shape == (20, 10)
        assert [x.shape[1] for x in pieces] == [10, 10, 10]
        for far in (3, 2**100):
            with pytest.raises(IndexError, match="is outside a table of 3 arrays"):
                pieces[far]

    def test_pieces_of_a_read_array_are_its_views(self, stored):
        """An array already read gives views of what it holds."""
        array = LazyArray.from_columns(**_columns(stored))
        held = np.asarray(array)
        (piece,) = array.rechunk([5, 50], axis=-1)
        assert isinstance(piece, np.ndarray) and piece.base is not None
        assert np.array_equal(piece, held[:, 5:50])

    @pytest.mark.parametrize(
        ("cuts", "axis", "error"),
        [
            ([0], 1, ParameterError),
            ([0, 10, 10], 1, NotImplementedError),
            ([0, TOTAL + 1], 1, ParameterError),
            ([-1, 10], 1, ParameterError),
            ([0, 10], 2, ParameterError),
            ([0, 10], 0, NotImplementedError),
        ],
    )
    def test_refusals(self, stored, cuts, axis, error):
        """
        Too few bounds, empty pieces, bounds outside, axes outside, and an
        axis the members are not slabs along.
        """
        recipe = Recipe.from_sources(stored, axis=1)
        expected = run(lambda: recipe.rechunk(cuts, axis=axis))
        actual = run(lambda: LazyArray(recipe).rechunk(cuts, axis=axis))
        assert_same(expected, actual, provenance=False)
        with pytest.raises(error):
            LazyArray(recipe).rechunk(cuts, axis=axis)


class TestJoins:
    """Arrays joined by their members give dascore's concat."""

    def test_steady_members_beside_irregular_ones(self, stored):
        """Members of one length, then of many, then a window of the first."""
        rng = np.random.default_rng(5)
        steady = stored[:40]
        uneven = _windows(stored[40:], rng.integers(1, 31, COUNT - 40))
        made = [Recipe.from_sources(x, axis=1) for x in (steady, uneven)]
        window = made[0][:, 25:200]
        joined = concat([made[0], made[1], window], axis=1)
        ours = [LazyArray(made[0]), LazyArray(made[1]), LazyArray(made[0])[:, 25:200]]
        expected = run(lambda: _described(DascoreLazyArray(joined)))
        actual = run(lambda: _described(daso3._engine.lazy_concat(ours, 1)))
        assert_same(expected, actual, provenance=False)
        cut = joined[:, 300:1500]
        expected = run(lambda: _described(DascoreLazyArray(cut)))
        actual = run(
            lambda: _described(daso3._engine.lazy_concat(ours, 1)[:, 300:1500])
        )
        assert_same(expected, actual, provenance=False)

    def test_halves_join_back(self, stored):
        """An array's two halves joined are the array, its id too."""
        array = LazyArray.from_columns(**_columns(stored))
        halves = [array[:, :333], array[:, 333:]]
        joined = daso3._engine.lazy_concat(halves, 1)
        assert_same(run(lambda: _described(array)), run(lambda: _described(joined)))


class TestHeld:
    """An array made from columns holds a few bytes a member."""

    def test_paths_and_ids_are_most_of_it(self, stored):
        """Each member's file name, at most, after the root its path shares
        with the others, and its id's 16 bytes.
        """
        array = LazyArray.from_columns(**_columns(stored))
        each = daso3._engine.lazy_held(array) / COUNT
        assert each < len(Path(stored[0].path).name) + 16 + 32


class TestPickling:
    """An array made from columns pickles as the array it holds."""

    def test_round_trip(self, stored):
        """Unpickled, it holds the samples, read-only."""
        array = LazyArray.from_columns(**_columns(stored))
        back = pickle.loads(pickle.dumps(array))
        assert np.array_equal(np.asarray(back), np.asarray(array))
        assert not np.asarray(back).flags.writeable
