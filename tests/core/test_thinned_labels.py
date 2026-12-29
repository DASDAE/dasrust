"""
Labels a flag thinned stay the ones of their samples in the plans that follow
a range of a merged spool.
"""

import pickle

import dascore
import numpy as np
import pytest

import dasrust

LAST = {
    "chunk": lambda s, step: s.chunk(x=None),
    "windows": lambda s, step: s.chunk(x=6 * step, keep_partial=True),
    "concatenate": lambda s, step: s.concatenate(x=None),
    "fill_gaps": lambda s, step: s.fill_gaps(x=None),
    "cut": lambda s, step: s.cut(x=[(1.5 * step, 6.5 * step), (6.5 * step, 9 * step)]),
    "pickle": lambda s, step: pickle.loads(pickle.dumps(s)).chunk(x=None),
}
# from and to sample: on kept samples, on dropped ones, between, and past the ends
RANGES = ((2, 8), (3, 9), (1.75, 6.25), (0.5, 7.5), (0.1, 11.9), (2.1, 7.9), (-1, 20))


def _patch(dc, numbers, step, every=2, dtype="float64"):
    """A patch whose data are the numbers of its samples."""
    x = (numbers * step).astype(dtype)
    return dc.Patch(numbers, {"x": x, "flag": ("x", numbers % every)}, ("x",))


def _held(spool):
    """Each patch's data."""
    return [p.data.tolist() for p in spool]


def _assert_labels(spool, step):
    """Each patch and row states the labels of the samples it holds."""
    frame = spool.get_contents()
    for patch, low, high in zip(spool, frame["x_min"], frame["x_max"], strict=True):
        x = patch.get_array("x")
        labels = (patch.data * step).astype(x.dtype)
        rounding = 4 * np.finfo(x.dtype).eps * 13 * step
        assert np.allclose(x, labels, rtol=1e-14, atol=rounding)
        assert (low, high) == (x.min(), x.max())


@pytest.mark.parametrize("last", LAST)
@pytest.mark.parametrize("step", [0.1, 0.7, 1.25])
@pytest.mark.parametrize("every", [2, 3])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_range_of_thinned_labels(last, step, every, reverse, dtype):
    """The last plan holds what the range's patches hold, by their labels."""
    numbers = np.arange(13)[:: -1 if reverse else 1]
    patch = _patch(dasrust, numbers, step, every, dtype)
    joined = dasrust.spool([patch]).select(flag=(0, 0)).chunk(x=None)
    for first, stop in RANGES:
        part = joined.select(x=(first * step, stop * step))
        out = LAST[last](part, step)
        assert _held(out) == _held(LAST[last](dasrust.spool(list(part)), step))
        _assert_labels(out, step)


def test_two_ranges():
    """A second range counts by the labels left, not by those of the source."""
    for dc in (dascore, dasrust):
        thinned = dc.spool([_patch(dc, np.arange(13), 0.1)]).select(flag=(0, 0))
        part = thinned.chunk(x=None).select(x=(0.2, 1.0))
        part = part.chunk(x=None).select(x=(0.36, 0.88))
        out = part.chunk(x=0.4, keep_partial=True)
        assert _held(out) == [[4, 6], [8]]
        _assert_labels(out, 0.1)


def test_several_segments():
    """Each of the patches a join holds keeps its own labels."""
    numbers = (np.arange(13), np.arange(13, 24), np.arange(30, 41))
    spool = dasrust.spool([_patch(dasrust, x, 0.1) for x in numbers])
    joined = spool.select(flag=(0, 0)).concatenate(x=None)
    out = joined.select(x=(0.31, 3.45)).concatenate(x=None)
    assert _held(out) == [[*range(4, 23, 2), 30, 32, 34]]
    _assert_labels(out, 0.1)


@pytest.mark.parametrize("ends", [(0.175, 0.625), (0.3, 0.9), (0.2, 0.8)])
def test_beside_durations(ends):
    """Numbers keep their labels where the spool holds durations too."""
    patch = _patch(dasrust, np.arange(13), 0.1)
    x = np.arange(9) * np.timedelta64(100, "ms")
    other = dasrust.Patch(np.arange(9), {"x": x, "flag": ("x", x.astype(int) * 0)}, "x")
    joined = dasrust.spool([patch, other]).select(flag=(0, 0)).chunk(x=None)
    part = joined.select(x=ends)
    want = [p.data.tolist() for p in part if p.get_array("x").dtype == "float64"]
    out = [p for p in part.chunk(x=None) if p.get_array("x").dtype == "float64"]
    assert [p.data.tolist() for p in out] == want
    assert np.allclose(out[0].get_array("x"), out[0].data * 0.1, rtol=1e-14)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("splits", [[], [6], [5, 12]])
@pytest.mark.parametrize("last", LAST)
def test_a_relative_range_of_joined_labels(last, splits, reverse, dtype):
    """Patches concatenated keep their labels under a range from their ends."""
    order = -1 if reverse else 1
    parts = [x[::order] for x in np.split(np.arange(19), splits)]
    spool = dasrust.spool([_patch(dasrust, x, 0.1, 2, dtype) for x in parts])
    joined = spool.select(flag=(0, 0)).concatenate(x=None)
    for ends in ((0.1, None), (None, -0.1), (0.25, -0.31)):
        part = joined.select(x=ends, relative=True)
        out = LAST[last](part, 0.1)
        assert _held(out) == _held(LAST[last](dasrust.spool(list(part)), 0.1))
        for patch in out:
            assert np.allclose(patch.get_array("x"), patch.data * 0.1, atol=2e-6)
        if not splits:
            _assert_labels(part, 0.1)


@pytest.mark.parametrize("ends", [(1, None), (0, -1)])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_fill_keeps_every_sample_of_windows_cut_by_position(dtype, ends):
    """The labels read for a row are known to the width they are stored in."""
    parts = np.split(np.arange(61), [15])
    joined = dasrust.spool(
        [_patch(dasrust, x, 1e-5, 2, dtype) for x in parts]
    ).concatenate(x=None)
    part = joined.select(x=(1, None), samples=True)
    part = part.chunk(x=4e-5, keep_partial=True).select(x=ends, samples=True)
    want = [x for p in part for x in p.data.tolist()]
    data = np.concatenate([p.data for p in part.fill_gaps(x=None, fill_value=-1)])
    assert data[data >= 0].tolist() == want
