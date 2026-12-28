"""
Fills of filled spools, uneven times of two kinds joined after a range and
windows of whole-number labels keep their samples, as in dascore
(DASDAE/dascore#2070, #2072, #2073).
"""

import numpy as np
import pytest

from boundary import both


def _runs(dc, *starts, labels=lambda k: k * 0.5):
    """Patches of four samples whose data counts the labels from zero."""
    grids = [np.arange(k, k + 4) for k in starts]
    return dc.spool([dc.Patch(k, {"x": labels(k)}, ("x",)) for k in grids])


@pytest.mark.parametrize("where", ["memory", "folder"])
@pytest.mark.parametrize("last", [{"x": None}, {"x": 5.0}])
def test_fill_of_a_fill(last, where, tmp_path):
    """The second fill joins what the first left apart, and loads."""

    def filled(dc):
        spool = _runs(dc, 0, 5, 12, labels=lambda k: k * 1.0)
        if where == "folder":
            path = tmp_path / dc.__name__
            dc.write(spool, path, "dasdae")
            spool = dc.spool(path).update(progress=None)
        spool = spool.fill_gaps(x=2, fill_value=-1).fill_gaps(**last, fill_value=-1)
        return [(p.data.tolist(), p.get_array("x").tolist()) for p in spool]

    ((data, labels),) = both(filled).value
    assert labels == list(range(16))
    assert [x for x in data if x >= 0] == [*range(4), *range(5, 9), *range(12, 16)]


@pytest.mark.parametrize("bounds", [(), (2.0,), (3.8,)])
def test_uneven_times_of_two_kinds(bounds):
    """Numbers and durations are joined apart, whether a range cuts them or not."""

    def joined(dc):
        numbers = np.array([1.0, 1.5, 2.5])
        times = [numbers, (numbers * 1000).astype("m8[ms]")]
        spool = dc.spool([dc.Patch(np.arange(3), {"t": x}, ("t",)) for x in times])
        for x in bounds:
            spool = spool.select(t=(None, x))
        return [p.data.tolist() for p in spool.concatenate(t=None)]

    assert both(joined).value == [[0, 1] if bounds == (2.0,) else [0, 1, 2]] * 2


@pytest.mark.parametrize("dtype", ["int64", "int16", "uint8", "uint64"])
def test_whole_labels(dtype):
    """Windows, fills and a single label keep every sample they should."""

    def held(dc):
        spool = _runs(dc, 0, 4, 9, labels=lambda k: (3 * k).astype(dtype))
        views = {
            "windows": spool.chunk(x=7.5, keep_partial=True),
            "fill": spool.fill_gaps(x=None, fill_value=-1),
            "one": spool.chunk(x=None).select(x=(15, 15)),
        }
        return {k: [p.data.tolist() for p in v] for k, v in views.items()}

    value = both(held).value
    samples = [k for window in value["windows"] for k in window]
    assert samples == [*range(8), *range(9, 13)]
    assert value["fill"] == [[*range(8), -1, *range(9, 13)]]
    assert value["one"] == [[5]]


@pytest.mark.parametrize("conflict", ["raise", "keep_first"])
@pytest.mark.parametrize(
    "bounds", [(None, None), (1.5, 6.0), (None, 2.5), (None, 0.0), (2.6, 2.7)]
)
def test_range_of_a_fill_on_no_grid(bounds, conflict):
    """A fill that keeps uneven labels is cut by them, whole or in windows."""

    def held(dc):
        labels = np.array([0.0, 1.0, 2.5, 2.75, 5.0, 7.0])
        patch = dc.Patch(np.arange(6), {"x": labels}, ("x",))
        filled = dc.spool(patch).fill_gaps(x=1, samples=True, conflict=conflict)
        view = filled.select(x=bounds)
        found = [view, view.chunk(x=2.0, keep_partial=True)]
        return [
            [(p.data.tolist(), p.get_array("x").tolist()) for p in v] for v in found
        ]

    whole, windows = both(held).value
    low = -np.inf if bounds[0] is None else bounds[0]
    high = np.inf if bounds[1] is None else bounds[1]
    labels = [0.0, 1.0, 2.5, 2.75, 5.0, 7.0]
    want = [k for k, x in enumerate(labels) if low <= x <= high]
    assert [k for data, _ in whole for k in data] == want
    assert [k for data, _ in windows for k in data] == want
