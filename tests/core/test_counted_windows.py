"""
Windows counted in samples, and ranges of text on spools, as in dascore
(DASDAE/dascore#2056).
"""

import numpy as np
import pandas as pd
import pytest

import dasrust
from boundary import both

T0 = np.datetime64("2024-01-01", "ns")
LABELS = {
    "float": lambda k: k * 0.1,
    "single": lambda k: (k * 0.1).astype("float32"),
    "whole": lambda k: k * 3,
    "date": lambda k: T0 + (k * 10**9 // 1024).astype("m8[ns]"),
    "duration": lambda k: (k * 10**9 // 250).astype("m8[ns]"),
}


def _spool(dc, labels, falls=False, spans=((0, 13), (13, 29), (33, 40))):
    """Patches along `x`: two that meet, and one after a gap."""
    made = []
    for start, stop in spans:
        k = np.arange(start, stop)[:: -1 if falls else 1]
        made.append(dc.Patch(k, coords={"x": LABELS[labels](k)}, dims=("x",)))
    return dc.spool(made)


def _loaded(spool):
    """The spool's patches and contents."""
    return list(spool), spool.get_contents()


def _plan(plan):
    """A plan's public columns and what it was asked (docs/deviations.md)."""
    frames = (plan.outputs, plan.members)
    shown = [x[[c for c in x if not c.startswith("_")]] for x in frames]
    return shown, plan.dim, plan.value, plan.params


class TestCounted:
    """`chunk(samples=True)` and its plan."""

    @pytest.mark.parametrize("labels", LABELS)
    @pytest.mark.parametrize("falls", [False, True], ids=["rising", "falling"])
    @pytest.mark.parametrize(
        "asked",
        [{}, {"overlap": 3}, {"overlap": -2}, {"overlap": 0, "keep_partial": True}],
        ids=str,
    )
    def test_windows(self, labels, falls, asked):
        """Full windows hold as many samples each, partial ones what is left."""

        def cut(dc):
            spool = _spool(dc, labels, falls)
            asks = {"x": 5, "samples": True} | asked
            return _loaded(spool.chunk(**asks)), _plan(spool.chunk_plan(**asks))

        assert both(cut).error is None

    def test_count(self):
        """1024 Hz, where a window by its length holds one sample more or less."""
        out = _spool(dasrust, "date").chunk(x=6, overlap=2, samples=True)
        assert [p.data.tolist() for p in out] == [
            list(range(k, k + 6)) for k in (*range(0, 24, 4), 33)
        ]

    @pytest.mark.parametrize(
        "asked",
        [
            {"x": 5.0},
            {"x": np.timedelta64(5, "ns")},
            {"x": 5, "overlap": 1.0},
            {"x": 5, "overlap": 5},
            {"x": 0},
            {"x": 41},
            {"x": np.int32(5)},
            {"x": None},
            {"x": None, "overlap": 2},
            {"x": ..., "tolerance": 6},
        ],
        ids=str,
    )
    def test_lengths(self, asked):
        """What is no count, or none a stretch holds, is refused."""
        both(lambda dc: _loaded(_spool(dc, "date").chunk(samples=True, **asked)))

    @pytest.mark.parametrize("name", ["chunk", "chunk_plan"])
    @pytest.mark.parametrize("asked", [np.nan, np.datetime64("NaT"), pd.NaT, pd.NA])
    def test_missing(self, asked, name):
        """A length that is missing is no count; None alone merges."""

        def cut(dc):
            return getattr(_spool(dc, "date"), name)(x=asked, samples=True)

        assert "must be integers" in str(both(cut).error)

    @pytest.mark.parametrize("length", [2, None])
    def test_uneven(self, length):
        """Labels without a grid have no positions to count along."""

        def cut(dc):
            coords = {"x": np.array([0.0, 1.0, 5.0, 6.0])}
            patch = dc.Patch(np.arange(4), coords=coords, dims=("x",))
            return _loaded(dc.spool([patch]).chunk(x=length, samples=True))

        error = both(cut).error
        assert (error is None) == (length is None)

    @pytest.mark.parametrize("asked", [{"x": 4}, {"x": 4, "overlap": 1}], ids=str)
    def test_of_a_fill(self, asked):
        """Filled samples count too."""

        def cut(dc):
            filled = _spool(dc, "float").fill_gaps(x=6, fill_value=-1)
            return _loaded(filled.chunk(samples=True, **asked))

        assert both(cut).error is None


class TestTextRange:
    """A range of text, which text coordinates do not support."""

    @pytest.mark.parametrize("bounds", [("a", "c"), (None, "c"), ("a", 1)], ids=str)
    def test_refused_at_select(self, bounds):
        """Where each patch holds text, as its own select refuses it."""

        def asked(dc):
            patch = dc.Patch(np.arange(3), coords={"s": list("abc")}, dims=("s",))
            return dc.spool([patch]).select(s=bounds)

        assert both(asked).error is not None

    def test_of_another_kind(self):
        """A patch of numbers beside it refuses the range as it loads."""

        def asked(dc):
            labels = (list("abc"), [1, 2, 3])
            made = [
                dc.Patch(np.arange(3), coords={"s": x}, dims=("s",)) for x in labels
            ]
            spool = dc.spool(made).select(s=("a", "c"))
            with pytest.raises(dc.exceptions.CoordError):
                list(spool)

        assert both(asked).error is None
