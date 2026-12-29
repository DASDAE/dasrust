"""
Whole-number labels rounded from a fractional step keep their samples in the
plans that follow a window, a range or a pickle, as times do.
"""

import pickle

import dascore
import numpy as np
import pytest

import dasrust

WINDOW = 3_906_250  # four samples
ROUNDED = {
    "nearest": lambda n: np.round(n * 1e9 / 1024).astype(np.int64),
    "down": lambda n: n * 10**9 // 1024,
}
CHAINS = {
    "windows": lambda s, a, b: s.chunk(x=WINDOW, keep_partial=True),
    "windows of windows": lambda s, a, b: s.chunk(x=WINDOW, keep_partial=True).chunk(
        x=WINDOW // 2, keep_partial=True
    ),
    "windows, range": lambda s, a, b: s.chunk(x=WINDOW, keep_partial=True).select(
        x=(a, b)
    ),
    "windows, pickle": lambda s, a, b: pickle.loads(
        pickle.dumps(s.chunk(x=WINDOW, keep_partial=True))
    ),
    "windows, range, pickle": lambda s, a, b: pickle.loads(
        pickle.dumps(s.chunk(x=WINDOW, keep_partial=True).select(x=(a, b)))
    ),
    "windows, joined": lambda s, a, b: s.chunk(x=WINDOW, keep_partial=True).concatenate(
        x=None
    ),
}


def _spool(dc, numbers, labels):
    """One patch, whose data are the numbers of its samples."""
    return dc.spool([dc.Patch(numbers * 1.0, {"x": labels}, ("x",))])


def _held(spool):
    """Each patch's data and labels."""
    return [(p.data.tolist(), p.get_array("x").tolist()) for p in spool]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rounded", ROUNDED)
class TestWholeNumberGrids:
    """Labels a fractional step apart, cut down or rounded to whole numbers."""

    @pytest.mark.parametrize("chain", CHAINS)
    def test_a_fill_adds_nothing(self, rounded, reverse, chain):
        """There is no gap, so a fill holds each sample and no NaN."""
        numbers = np.arange(12)[:: -1 if reverse else 1]
        labels = ROUNDED[rounded](numbers)
        ends = int(labels.min() + 2 * 10**6), int(labels.max() - 10**6)
        found = []
        for dc in (dascore, dasrust):
            windows = CHAINS[chain](_spool(dc, numbers, labels), *ends)
            found.append(_held(windows.fill_gaps(x=None)))
        assert found[0] == found[1]
        ((data, _),) = found[1]
        inside = (labels >= ends[0]) & (labels <= ends[1])
        whole = "range" not in chain
        assert data == numbers[inside | whole].tolist()

    def test_one_sample_of_a_range(self, rounded, reverse):
        """A range of one label holds its sample, filled and merged."""
        numbers = np.arange(12)[:: -1 if reverse else 1]
        labels = ROUNDED[rounded](numbers)
        for dc in (dascore, dasrust):
            spool = _spool(dc, numbers, labels)
            for label, number in zip(labels.tolist(), numbers, strict=True):
                one = spool.select(x=(label, label))
                assert _held(one.fill_gaps(x=None)) == [([number], [label])]
                assert _held(one.chunk(x=None)) == [([number], [label])]

    def test_past_what_a_double_holds(self, rounded, reverse):
        """Past 2**53 a range of one label holds its sample still."""
        numbers = np.arange(12)[:: -1 if reverse else 1]
        labels = ROUNDED[rounded](numbers) + 2**53 + 1
        spool = _spool(dasrust, numbers, labels)
        for label, number in zip(labels.tolist(), numbers, strict=True):
            one = spool.select(x=(label, label))
            assert _held(one.fill_gaps(x=None)) == [([number], [label])]
            assert _held(one.chunk(x=None)) == [([number], [label])]
