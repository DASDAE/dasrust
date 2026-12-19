"""
Lazy arrays of many sources, cut into pieces when asked for, and joined by
sharing their members: dascore's `Recipe.rechunk` and `concat` at the
boundary.
"""

import pickle

import dascore
import numpy as np
import pytest
from dascore._lazy.recipe import concat
from dascore.exceptions import ParameterError
from dascore.extensions import ArraySource, Recipe
from dascore.extensions import LazyArray as DascoreLazyArray

import dasrust
from boundary import assert_same, run
from dasrust.lazy.array import LazyArray

# past the texts a column holds as codes
COUNT = 70
TOTAL = COUNT * 30


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """The sources of DASDAE files of (distance, time) windows, 20 by 30."""
    folder = tmp_path_factory.mktemp("sources")
    patch = dascore.get_example_patch()
    out = []
    for i in range(COUNT):
        piece = patch.select(time=(i, i + 30), distance=(0, 20), samples=True)
        path = folder / f"f_{i:03d}.h5"
        dascore.write(piece.update(data=piece.data * (i + 1)), path, "DASDAE")
        out.append(dascore.read(path)[0]._source)
    return out


def _laid(sources):
    """DASRust's array of the sources, laid end to end along time."""
    return LazyArray(Recipe.from_sources(sources, axis=1))


def _described(array):
    """What an array says of itself, and its values."""
    return (array.shape, array.dtype, array.data_id, np.asarray(array))


def _windows(sources, lengths):
    """The sources cut along time to these lengths, from their starts."""
    return [s[:, : int(n)] for s, n in zip(sources, lengths, strict=False)]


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
        pieces = _laid(stored).rechunk([0, 10, 20, 30], 1)
        assert len(pieces) == 3
        assert pieces[-1].shape == pieces[2].shape == pieces[2.0].shape == (20, 10)
        assert [x.shape[1] for x in pieces] == [10, 10, 10]
        for far in (3, 2**100):
            with pytest.raises(IndexError, match="is outside a table of 3 arrays"):
                pieces[far]

    def test_pieces_of_a_read_array_are_its_views(self, stored):
        """An array already read gives views of what it holds."""
        array = _laid(stored)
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
        actual = run(lambda: _described(dasrust._engine.lazy_concat(ours, 1)))
        assert_same(expected, actual, provenance=False)
        cut = joined[:, 300:1500]
        expected = run(lambda: _described(DascoreLazyArray(cut)))
        actual = run(
            lambda: _described(dasrust._engine.lazy_concat(ours, 1)[:, 300:1500])
        )
        assert_same(expected, actual, provenance=False)

    def test_halves_join_back(self, stored):
        """An array's two halves joined are the array, its id too."""
        array = _laid(stored)
        halves = [array[:, :333], array[:, 333:]]
        joined = dasrust._engine.lazy_concat(halves, 1)
        assert_same(run(lambda: _described(array)), run(lambda: _described(joined)))


class TestHeld:
    """An array of many sources holds a few bytes a member."""

    def test_paths_and_ids_are_most_of_it(self):
        """Each member's file name, at most, after the root its path shares
        with the others, and its id's 16 bytes, where the sources state no
        layout or file stats.
        """
        box = {"windows": ((0, 20), (0, 30)), "shape": (20, 30), "extent": (20, 30)}
        sources = [
            ArraySource(
                path=f"/data/f_{i:03d}.h5",
                format="DASDAE",
                version="2",
                key="data",
                dtype=np.dtype("f4"),
                origin_id=f"{i:032x}",
                **box,
            )
            for i in range(COUNT)
        ]
        each = dasrust._engine.lazy_held(_laid(sources)) / COUNT
        assert each < len("f_000.h5") + 16 + 32


class TestPickling:
    """An array of many sources pickles as the array it holds."""

    def test_round_trip(self, stored):
        """Unpickled, it holds the samples, read-only."""
        array = _laid(stored)
        back = pickle.loads(pickle.dumps(array))
        assert np.array_equal(np.asarray(back), np.asarray(array))
        assert not np.asarray(back).flags.writeable
