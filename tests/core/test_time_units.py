"""Times compared across units, where numpy refuses a conversion past int64."""

import numpy as np
import pytest

from boundary import both

NS = np.datetime64("2000-01-01T00:00:00.000000001")
SECONDS = np.array([0, 2**62], "M8[s]")
DAYS = np.array(["1000-01-01", "3000-01-01", "4000-01-01"], "M8[D]")
UNORDERED = DAYS[[0, 2, 1]]

CALLS = {
    "sorted_from": (SECONDS, lambda c: c.select((np.datetime64(5, "ns"), None))),
    "sorted_to": (SECONDS, lambda c: c.select((None, np.datetime64(5, "ns")))),
    "days": (DAYS, lambda c: c.select((NS, None))),
    "unordered": (UNORDERED, lambda c: c.select((NS, None))),
    "descending": (DAYS[::-1], lambda c: c.select((NS, None))),
    "relative": (
        SECONDS,
        lambda c: c.select((np.timedelta64(5, "ns"), None), relative=True),
    ),
    "values": (UNORDERED, lambda c: c.select(np.array([NS]))),
    "order": (DAYS, lambda c: c.order(np.array([NS]))),
    "next_index": (DAYS, lambda c: c.get_next_index(NS)),
    "descending_open": (DAYS[::-1], lambda c: c.select((None, None))),
    "within_range": (
        np.array(["2000-01-01", "2001-01-01"], "M8[D]"),
        lambda c: c.select((NS, None)),
    ),
}


class TestOverflow:
    """A label past int64 in the query's unit raises as numpy does."""

    @pytest.mark.parametrize("name", CALLS)
    def test_select(self, name):
        """Each selection path refuses, or answers where every label fits."""
        data, call = CALLS[name]
        out = both(lambda dc: call(dc.core.get_coord(data=data)))
        assert (out.error is None) == (name == "within_range")

    def test_align_to(self):
        """Aligning labels of two units converts both."""

        def align(dc):
            days = dc.core.get_coord(data=DAYS)
            return days.align_to(dc.core.get_coord(data=np.array([NS])))

        assert isinstance(both(align).error, OverflowError)

    def test_spool_envelope(self):
        """A spool of times nanoseconds cannot hold refuses them, as dascore does."""

        def spooled(dc):
            time = np.array(["3000-01-01", "3000-01-02"], "M8[D]")
            coords = {"time": time, "distance": [0, 1]}
            data = np.zeros((2, 2))
            patch = dc.Patch(data=data, coords=coords, dims=("time", "distance"))
            return dc.spool([patch]).get_contents()

        assert both(spooled).error is not None

    def test_labels_cast_to_a_finer_unit(self):
        """Stored labels read in a finer unit refuse what it cannot hold."""

        def cast(dc):
            coord = dc.core.get_coord(data=SECONDS[[0, 1, 0]], snap=False)
            ns = np.dtype("M8[ns]")
            return dc.core.get_coord(runs=coord.runs, sources=coord.sources, dtype=ns)

        assert isinstance(both(lambda dc: cast(dc).values).error, OverflowError)
