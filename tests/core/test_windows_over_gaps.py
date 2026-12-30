"""Windows over labels without a step, as those with a gap, share the samples."""

from itertools import pairwise

import dascore
import numpy as np
import pytest
from dascore.exceptions import ParameterError

import dasrust

OFFSETS = [0.0, 1234.5]


def _windows(numbers, step, size, overlap=0, first=0.0, dtype="float64"):
    """The numbers of the samples in each window of so many steps."""
    labels = (first + numbers * step).astype(dtype)
    spool = dasrust.spool(dasrust.Patch(numbers, {"x": labels}, ("x",)))
    over = overlap * step if overlap else None
    windows = spool.chunk(x=size * step, overlap=over, keep_partial=True)
    return [sorted(patch.data.tolist()) for patch in windows]


def _expected(numbers, size, overlap=0):
    """Those counted in whole numbers from the first, to the last sample."""
    out, start = [], numbers.min()
    while not out or start + overlap <= numbers.max():
        out.append(sorted(x for x in numbers.tolist() if start <= x < start + size))
        start += size - overlap
    return [held for held in out if held]


@pytest.mark.parametrize("way", [1, -1])
@pytest.mark.parametrize("step", [0.1, 10.2])
class TestWindowsOverGaps:
    """A label that misses a window's edge by rounding alone is on it."""

    @pytest.mark.parametrize("first", OFFSETS)
    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    def test_each_sample_in_one_window(self, step, way, first, dtype):
        """No sample is lost or given twice, wherever the gap lies."""
        for start, count, size in np.ndindex(4, 9, 4):
            held = np.r_[start : start + count + 2, start + count + 4 : start + 24]
            found = _windows(held[::way], step, size + 2, first=first, dtype=dtype)
            assert found == _expected(held, size + 2)

    @pytest.mark.parametrize("first", OFFSETS)
    def test_with_overlap(self, step, way, first):
        """Windows that overlap share the samples of the overlap alone."""
        for start, count, overlap in np.ndindex(4, 9, 3):
            held = np.r_[start : start + count + 2, start + count + 4 : start + 24]
            found = _windows(held[::way], step, 5, overlap + 1, first)
            assert found == _expected(held, 5, overlap + 1)


def test_a_window_after_one_that_ends_on_the_last_label():
    """The window before it ends beside the last label, by rounding alone."""
    patch = dasrust.Patch(np.arange(3), {"x": np.array([-1.7, -1.6, 1.9])}, ("x",))
    spool = dasrust.spool(patch)
    for keep in (True, False):
        windows = spool.chunk(x=1.1, overlap=0.6, keep_partial=keep)
        assert [patch.data.tolist() for patch in windows] == [[0, 1], [2]]


@pytest.mark.parametrize("dtype", ["int64", "float64"])
def test_whole_windows_of_a_fractional_length(dtype):
    """25 windows of 4.44 are 111, the length of 111 whole numbers."""
    held = np.arange(111)
    spool = dasrust.spool(dasrust.Patch(held, {"x": held.astype(dtype)}, ("x",)))
    windows = [patch.data.tolist() for patch in spool.chunk(x=4.44)]
    edges = [-(-444 * k // 100) for k in range(26)]
    assert windows == [list(range(a, b)) for a, b in pairwise(edges)]


def test_whole_numbers_a_float_rounds():
    """Windows of nanoseconds since 1970 as int64 share the overlap alone."""
    held = np.array([0, 4, 5])
    labels = held * 10**7 + 1_700_000_000 * 10**9
    spool = dasrust.spool(dasrust.Patch(held, {"x": labels}, ("x",)))
    windows = spool.chunk(x=2 * 10**7, overlap=10**7, keep_partial=True)
    assert [patch.data.tolist() for patch in windows] == [[0], [4], [4, 5]]


@pytest.mark.parametrize("way", ["selected", "file"])
@pytest.mark.parametrize("step", [10**7, 2000, 200])
def test_an_even_part_of_whole_numbers_a_float_rounds(tmp_path, way, step):
    """A window whose own labels are even holds its first and last."""
    held = np.r_[0:4, 7:13]
    labels = held * step + 1_700_000_000 * 10**9
    patch = dasrust.Patch(held, {"x": labels}, ("x",))
    if way == "file":
        patch.io.write(tmp_path / "gap.h5", "dasdae")
        spool = dasrust.spool(tmp_path).update()
    else:
        spool = dasrust.spool(patch).select(x=(1, None), samples=True)
        held, labels = held[1:], labels[1:]
    size = max(3 * step, 1200)
    windows = list(spool.chunk(x=size, keep_partial=True))
    found = [patch.data.tolist() for patch in windows]
    if step > 200:  # a window's edges are known to 1024
        place = [(label - int(labels[0])) // size for label in labels.tolist()]
        members = [held[np.equal(place, k)].tolist() for k in range(max(place) + 1)]
        assert found == [samples for samples in members if samples]
    assert np.array_equal(np.concatenate([p.data for p in windows]), held)
    assert np.array_equal(np.concatenate([p.get_array("x") for p in windows]), labels)


@pytest.mark.parametrize("way", ["memory", "selected", "file"])
@pytest.mark.parametrize("held", [np.arange(-1, 6), np.r_[-1:3, 5:8]])
def test_windows_on_two_axes_of_whole_numbers_a_float_rounds(tmp_path, way, held):
    """The window beside the plan's axis holds its first and last sample."""
    start, step = 1_700_000_000 * 10**9 + 7, 10**6
    held = held if way == "selected" else held[1:]
    data = np.arange(3)[:, None] * 100 + held
    patch = dasrust.Patch(data, {"x": range(3), "y": start + held * step}, ("x", "y"))
    if way == "file":
        patch.io.write(tmp_path / "axes.h5", "dasdae")
        spool = dasrust.spool(tmp_path).update()
    else:
        spool = dasrust.spool(patch)
    if way == "selected":
        spool, held = spool.select(y=(1, None), samples=True), held[1:]
    for first, last in ((0, 2), (1, 3), (2, 5), (0, 5)):
        window = [start + int(held[first]) * step, start + int(held[last]) * step]
        inner = held[first : last + 1]
        ranged = spool.select(y=tuple(window)).chunk(x=None)
        assert [out.data.tolist() for out in ranged] == [
            (np.arange(3)[:, None] * 100 + inner).tolist()
        ]
        for verb in (spool.cut, spool.select):
            (out,) = verb(x=[[1, 2]], y=[window])
            assert out.data.tolist() == [(k * 100 + inner).tolist() for k in (1, 2)]
            assert out.get_array("y").tolist() == (start + inner * step).tolist()


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize(
    ("size", "overlap", "what"),
    [
        (1e-7, None, "window length, 1e-7"),
        (0.2, 1e-8, "overlap of the windows, 1e-8"),
        (0.2, -1e-8, "overlap of the windows, 1e-8"),
    ],
)
def test_windows_finer_than_the_labels(size, overlap, what, keep):
    """One patch whose labels are known less finely refuses the whole call."""
    held = np.arange(3)
    labels = np.array([0, 0.1, 0.5])
    near = dasrust.Patch(held, {"x": labels * 1e-6}, ("x",))
    far = near.update_coords(x=labels + 1.7e9)
    for patches in ([far], [near, far]):
        with pytest.raises(ParameterError, match=f"along 'x': the {what}.*9.5367"):
            dasrust.spool(patches).chunk(x=size, overlap=overlap, keep_partial=keep)


def test_a_lone_label_known_to_64():
    """A window of microseconds after 1e9 as float32 counts no empty ones."""
    labels = np.array([1e9], dtype="float32")
    spool = dasrust.spool(dasrust.Patch(np.arange(1), {"x": labels}, ("x",)))
    with pytest.raises(ParameterError, match=r"window length, 1e-6.* 256\.0"):
        spool.chunk(x=1e-6)


def test_dascore_loses_a_sample():
    """Sample 5 is in no window of dascore's, and 7 in two."""
    held, found = np.array([1, 2, 3, 4, 5, 7]), {}
    for dc in (dascore, dasrust):
        spool = dc.spool(dc.Patch(held, {"x": held * 0.1}, ("x",)))
        windows = spool.chunk(x=0.2, keep_partial=True)
        found[dc] = [patch.data.tolist() for patch in windows]
    assert found[dasrust] == [[1, 2], [3, 4], [5], [7]]
    assert found[dascore] == [[1, 2], [3, 4], [7], [7]]
