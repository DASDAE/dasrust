"""Labels are held once, in their own width, and shared rather than copied."""

import numpy as np
import pytest

import dasrust
from dasrust import _engine


def _irregular(n, dtype, seed=0):
    """Strictly rising labels, n of them unevenly spaced, as dtype."""
    steps = np.random.default_rng(seed).uniform(2, 3, n)
    return np.cumsum(steps).astype(dtype)


class TestSharedLabels:
    """Wrappers over one coordinate read the same labels."""

    @pytest.mark.parametrize(
        "coord",
        [
            dasrust.core.get_coord(start=0.0, stop=10.0, step=0.5),
            dasrust.core.get_coord(
                start=np.datetime64("2020-01-01"),
                step=np.timedelta64(1, "s"),
                shape=(9,),
            ),
            dasrust.core.get_coord(data=_irregular(50, "f4")),
            dasrust.core.get_coord(shape=(4,)),
        ],
    )
    def test_two_wrappers_share_memory(self, coord):
        """A one-run coordinate's segment is another wrapper over it."""
        (segment,) = coord.segments
        assert segment is not coord
        assert np.shares_memory(segment.values, coord.values)

    def test_engine_labels_are_read_only(self):
        """Computed labels cannot be written through numpy."""
        values = dasrust.core.get_coord(start=0, stop=10, step=1).values
        with pytest.raises(ValueError, match="read-only"):
            values[0] = 5


class TestNativeWidth:
    """Labels keep their dtype's width, with no wider copy beside them."""

    def test_million_float32_labels(self):
        """10^6 float32 labels stay float32 and the engine copies none."""
        labels = _irregular(10**6, "f4")
        before = _engine.owned_bytes()
        coord = dasrust.core.get_coord(data=labels)
        assert coord.values.dtype == np.float32
        coord.min(), coord.max(), coord.sorted, coord.get_next_index(labels[500])
        coord.select((labels[10], labels[1000]))
        assert _engine.owned_bytes() - before < labels.size

    @pytest.mark.parametrize("dtype", ["i1", "i2", "u2", "i4", "f4"])
    def test_narrow_labels(self, dtype):
        """Descending and strided narrow labels are searched in place."""
        labels = np.arange(120, 0, -1).astype(dtype)
        labels[50:] -= 1  # a hole, so they are stored
        before = _engine.owned_bytes()
        coord = dasrust.core.get_coord(data=labels)[::2]
        out, _ = coord.select((labels[80], labels[20]))
        assert out.values.dtype == np.dtype(dtype)
        assert np.shares_memory(out.values, coord.values)
        assert _engine.owned_bytes() == before


class TestAlignGrids:
    """Exact grids on one lattice align from their terms, not their labels."""

    def test_no_labels_are_made(self):
        """Two 10^7-sample grids align without filling their labels."""
        one = dasrust.core.get_coord(start=0, stop=10**7, step=1)
        two = dasrust.core.get_coord(start=5 * 10**6, stop=2 * 10**7, step=1)
        before = _engine.owned_bytes()
        first, second, at, other_at = one.align_to(two)
        assert (at, other_at) == (slice(5 * 10**6, 10**7), slice(0, 5 * 10**6))
        assert first.evenly_sampled and second.evenly_sampled
        assert _engine.owned_bytes() - before < 10**6
