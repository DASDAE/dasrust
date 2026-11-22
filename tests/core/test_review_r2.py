"""Findings of the second R reviews, kept as regressions."""

import numpy as np
import pytest
from dascore.core.coords import Labels

import daso3
from boundary import both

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


class TestGlobs:
    """A glob matches without recursion or blowup, daso3 alone: dascore's
    regex backtracks on these.
    """

    def test_a_long_pattern(self):
        """A million tokens match within a bounded stack."""
        coord = daso3.get_coord(data=np.array(["a" * 1_000_000, "b"]))
        out, _ = coord.select("*?" * 1_000_000)
        assert [len(x) for x in out.values] == [1_000_000]

    def test_repeated_stars(self):
        """Stars before an absent point fail fast."""
        labels = np.array(["a" * 40, "a" * 39 + "b"])
        coord = daso3.get_coord(data=labels)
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
