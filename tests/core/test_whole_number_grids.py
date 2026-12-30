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
FAR = [(2**53, 128), (2**60, 10000)]  # first label and step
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


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rounded", ROUNDED)
@pytest.mark.parametrize("window", [None, WINDOW])
def test_a_cut_keeps_the_labels(rounded, reverse, window):
    """A cut's labels are its samples', and those a cut of times has."""
    numbers = np.arange(16)[:: -1 if reverse else 1]
    labels = ROUNDED[rounded](numbers)
    ends = int(np.sort(labels)[1]), int(np.sort(labels)[13])
    found = []
    for kind in ("int64", "datetime64[ns]"):
        spool = _spool(dasrust, numbers, labels.astype(kind))
        if window is not None:
            length = np.timedelta64(window, "ns") if kind != "int64" else window
            spool = spool.chunk(x=length, keep_partial=True)
        ((data, x),) = _held(spool.cut(x=[tuple(np.array(ends).astype(kind))]))
        found.append((data, x))
        inside = labels[(labels >= ends[0]) & (labels <= ends[1])]
        # windows of labels rounded to the nearest start up to half a tick off
        exact = window is None or rounded == "down"
        assert np.abs(np.array(x) - inside).max() <= (0 if exact else 2)
    assert found[0] == found[1]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rounded", ROUNDED)
@pytest.mark.parametrize("patches", [1, 2])
@pytest.mark.parametrize("plan", ["concatenate", "chunk"])
@pytest.mark.parametrize("ends", [(None, -1), (1, None)])
@pytest.mark.parametrize("kept", [(0, -1), (1, None)])
def test_positions_after_a_range_of_a_plan(rounded, reverse, patches, plan, ends, kept):
    """Positions count the samples that the range left, in the next plan too."""
    numbers = np.arange(8)[:: -1 if reverse else 1]
    labels = ROUNDED[rounded](numbers)
    parts = np.split(np.arange(8), patches)
    spool = dasrust.spool(
        [dasrust.Patch(numbers[p] * 1.0, {"x": labels[p]}, ("x",)) for p in parts]
    )
    ranged = getattr(spool, plan)(x=None).select(x=ends, relative=True)
    left = np.delete(
        numbers, np.argmax(labels) if ends[0] is None else np.argmin(labels)
    )
    want = left[slice(*kept)].tolist()
    for out in (ranged, ranged.chunk(x=None)):
        assert [data for data, _ in _held(out)] == [left.tolist()]
        assert [data for data, _ in _held(out.select(x=kept, samples=True))] == [want]
        if rounded == "down":  # contents of other labels may state the range's bound
            assert out.get_contents()["x_max"].tolist() == [
                labels[numbers == left.max()][0]
            ]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("kept", [(1, None), (0, -1)])
def test_positions_of_joined_patches_off_one_grid(sign, kept):
    """
    Two patches whose fractions of a nanosecond begin at other places lie on no
    common grid: no one step leads through the joined labels, so the row states none.
    """
    numbers = np.arange(13, 23)[::sign]
    labels = numbers * 10**9 // 4096
    spool = dasrust.spool(
        [
            dasrust.Patch(numbers[p] * 1.0, {"x": labels[p]}, ("x",))
            for p in np.split(np.arange(10), 2)
        ]
    )
    joined = spool.concatenate(x=None)
    trimmed = joined.select(x=kept, samples=True).chunk(x=None)
    again = trimmed.select(x=kept, samples=True)
    assert _held(joined) == [(numbers.tolist(), labels.tolist())]
    want = numbers[slice(*kept)][slice(*kept)]
    assert [data for data, _ in _held(again)] == [want.tolist()]


def test_a_trim_after_a_range_of_a_chunk_off_the_grid():
    """
    A chunk of joined patches states a step only where it leads from its first
    label to its last, so a range of it ends on labels.
    """
    parts = [np.arange(13, 6, -1), np.arange(32, 22, -1)]
    spool = dasrust.spool(
        [
            dasrust.Patch(n * 1.0, {"x": np.round(n * 1e9 / 4096).astype(int)}, ("x",))
            for n in parts
        ]
    )
    inner = spool.select(x=(732_422, -732_422), relative=True)
    ranged = (
        inner.concatenate(x=None)
        .chunk(x=None)
        .select(x=(None, -488_281), relative=True)
        .chunk(x=1_708_984, keep_partial=True)
    )
    assert _held(ranged) == [([27, 26], [6591797, 6347656])]
    row = ranged.get_contents().iloc[0]
    assert (row["x_min"], row["x_max"]) == (6347656, 6591797)
    assert _held(ranged.select(x=(0, -1), samples=True)) == [([27], [6591797])]


def test_two_trims_of_windows_off_the_grid():
    """Windows of joined patches count the samples left through two plans."""
    parts = [np.arange(2, -1, -1), np.array([51])]
    spool = dasrust.spool(
        [dasrust.Patch(n * 1.0, {"x": n * 10**9 // 1024}, ("x",)) for n in parts]
    )
    windows = (
        spool.concatenate(x=None)
        .select(x=(None, -976_562), relative=True)
        .chunk(x=7_812_500, keep_partial=True)
    )
    once = windows.select(x=(1, None), samples=True).chunk(x=None)
    assert _held(once) == [([1, 0], [976562, 0])]
    assert _held(once.select(x=(1, None), samples=True)) == [([0], [0])]


@pytest.mark.parametrize("dtype", ["int64", "datetime64[ns]"])
class TestJoinedOffOneGrid:
    """Whole numbers that no one step leads through, planned as times are."""

    @staticmethod
    def _spool(dtype, *parts):
        """Patches of labels a rounded step apart."""
        parts = [np.array(x) for x in parts]
        return dasrust.spool(
            [dasrust.Patch(x * 1.0, {"x": x.astype(dtype)}, ("x",)) for x in parts]
        )

    @staticmethod
    def _labels(spool):
        """The labels each patch's samples were given, and those it holds."""
        return [(p.data.tolist(), p.get_array("x").astype(int).tolist()) for p in spool]

    def test_a_fill_after_a_trim(self, dtype):
        """There is no gap, so each sample stays, under its own label."""
        spool = self._spool(dtype, [0, 10000], [20000, 30000, 39999])
        trimmed = spool.concatenate(x=None).select(x=(3, None), samples=True)
        filled = trimmed.fill_gaps(x=None)
        assert self._labels(filled) == [([30000, 39999], [30000, 39999])]

    def test_a_range_of_windows(self, dtype):
        """Each window states its own first label, from which a range counts."""
        spool = self._spool(dtype, [0, 22675, 45351, 68027, 90702], [136054, 158730])
        unit = 1 if dtype == "int64" else np.timedelta64(1, "ns")
        joined = spool.select(x=(None, -unit), relative=True).concatenate(x=None)
        windows = joined.chunk(x=45351 * unit, keep_partial=True)
        ranged = windows.select(x=(None, -22676 * unit), relative=True)
        assert [x for x in self._labels(ranged) if x[0]] == [([45351], [45351])]

    def test_labels_no_float_holds(self, dtype):
        """Past 2**53 a trim's plans hold every sample too."""
        near, far = (base + np.arange(4) * step for base, step in FAR)
        joined = self._spool(dtype, near[:2], near[2:]).concatenate(x=None)
        filled = joined.select(x=(1, None), samples=True).fill_gaps(x=None)
        assert [x[1] for x in self._labels(filled)] == [near[1:].tolist()]
        joined = self._spool(dtype, far[:2], far[2:]).concatenate(x=None)
        trimmed = joined.select(x=(1, None), samples=True)
        length = 20000 if dtype == "int64" else np.timedelta64(20000, "ns")
        windows = self._labels(trimmed.chunk(x=length, keep_partial=True))
        assert [x[1] for x in windows] == [far[1:3].tolist(), far[3:].tolist()]
