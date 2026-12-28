"""Findings of the second R reviews, kept as regressions."""

import gc
import itertools
import weakref

import numpy as np
import pytest
from dascore.extensions import Labels

import dasrust
from boundary import assert_same, both, run
from dasrust.lazy.array import LazyArray

LONE = "\ud800"


def _surrogates(dc):
    """Labels holding a lone surrogate, which numpy stores as a code point."""
    return dc.get_coord(data=np.array([LONE, "a", f"b{LONE}c"]))


class TestLabels:
    """A label is its code points, a lone surrogate among them."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda c: (c.min(), c.max(), c.sorted, c.reverse_sorted),
            lambda c: c.select("b*"),
            lambda c: c.select(f"*{LONE}*"),
            lambda c: c.select(LONE),
            lambda c: c.select([LONE, "a"]),
            lambda c: c.sort(),
        ],
    )
    def test_as_python_holds_them(self, call):
        """Extremes, order, globs and membership keep the surrogate."""
        both(lambda dc: call(_surrogates(dc)))

    def test_a_spool_envelope_replaces_a_surrogate(self):
        """A memory spool's text envelope shows it as U+FFFD (a deviation)."""
        patch = dasrust.Patch(
            data=np.zeros((3, 2)),
            coords={"station": np.array([LONE, "a", "b"]), "time": np.arange(2.0)},
            dims=("station", "time"),
        )
        contents = dasrust.spool([patch]).get_contents()
        assert contents["station_max"].iloc[0] == "\ufffd"


class TestGlobs:
    """A glob matches without recursion or blowup, dasrust alone: dascore's
    regex backtracks on these.
    """

    def test_a_long_pattern(self):
        """A million tokens match within a bounded stack."""
        coord = dasrust.get_coord(data=np.array(["a" * 1_000_000, "b"]))
        out, _ = coord.select("*?" * 1_000_000)
        assert [len(x) for x in out.values] == [1_000_000]

    def test_repeated_stars(self):
        """Stars before an absent point fail fast."""
        labels = np.array(["a" * 40, "a" * 39 + "b"])
        coord = dasrust.get_coord(data=labels)
        out, _ = coord.select("*a" * 20 + "b")
        assert list(out.values) == [labels[1]]


class TestWindows:
    """A stored window's last sample is found without overflow."""

    def test_a_far_stride_is_refused(self):
        """A window reaching past its one label is dascore's refusal."""
        source = {"k": np.array([1.0])}

        def build(dc):
            run = Labels("k", 5, 0, 1 << 62)
            return dc.core.get_coord(runs=[run], sources=source)

        both(build)

    def test_a_stride_past_an_i64_is_held_at_its_limit(self):
        """A one-sample window's stride past i64 reads the same (a deviation)."""
        source = {"k": np.array([2.0])}
        coord = dasrust.core.get_coord(
            runs=[Labels("k", 1, 0, 1 << 62)], sources=source
        )
        stepped = coord[::4]
        assert stepped.runs[0].stride == np.iinfo(np.int64).max
        assert list(stepped.values) == [2.0]


class TestShapes:
    """Shapes are counted as Python counts them."""

    @pytest.mark.parametrize(
        "shape", [(1 << 32, 1 << 32), (1 << 62, 4), (3, 0, 1 << 62)]
    )
    def test_sizes_past_a_machine_word(self, shape):
        """A blank coordinate's size is its whole count."""
        both(
            lambda dc: (
                dc.get_coord(shape=shape).size,
                dc.get_coord(shape=shape).degenerate,
            )
        )

    def test_a_length_past_an_index(self):
        """A length no index holds is refused, not wrapped to zero."""
        with pytest.raises(OverflowError, match="index-sized"):
            dasrust.get_coord(shape=(1 << 64,))


class TestSplit:
    """A split's step is found as dascore finds it."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"size": float("nan")},
            {"size": float("inf")},
            {"count": float("nan")},
            {"count": float("inf")},
            {"size": 1e300},
        ],
    )
    def test_non_finite_arguments(self, kwargs):
        """NaN and infinity fail or give empty spools as dascore's do."""

        def split(dc):
            spool = dc.spool([dc.get_example_patch()])
            return [len(s) for s in itertools.islice(spool.split(**kwargs), 3)]

        both(split)


class TestLazyRuns:
    """An index array that is no run of positions is numpy's to read."""

    @pytest.mark.parametrize(
        "positions", [[np.iinfo(np.int64).max, np.iinfo(np.int64).min], [3, 2], [1]]
    )
    def test_as_numpy_indexes(self, positions):
        """Extreme or reversed positions raise or read as numpy's do."""
        data = np.arange(4.0)
        key = np.array(positions)
        expected = run(lambda: data[key])
        actual = run(lambda: np.asarray(LazyArray(data)[key]))
        assert_same(expected, actual, provenance=False)


class TestCollection:
    """A cycle through a split is collected."""

    def test_a_split_kept_on_its_spool(self):
        """The split's spool is freed once only the cycle holds it."""
        spool = dasrust.spool([dasrust.get_example_patch()])
        spool.saved = spool.split(size=1)
        held = weakref.ref(spool)
        del spool
        gc.collect()
        assert held() is None


class TestRestore:
    """A pickle whose parts do not hold its rows is refused when read."""

    def test_a_union_naming_a_missing_part(self):
        """An origin past the union's parts is a ValueError, not a panic."""
        first = dasrust.spool([dasrust.get_example_patch()])
        other = dasrust.spool([dasrust.get_example_patch().update_attrs(station="x")])
        restore, args, _ = (first + other)[0:2].__reduce__()
        tag, parts, origins, *rest = args[5]
        tampered = (tag, parts, [(9, 0), *origins[1:]], *rest)
        with pytest.raises(ValueError, match="no pickled spool"):
            restore(*args[:5], tampered, *args[6:])
