"""
What a range on a spool counts, and what a spool cannot be selected by, as in
dascore (DASDAE/dascore#2025).
"""

import dascore
import numpy as np
import pytest
from dascore.exceptions import InvalidSpoolQueryError, ParameterError

import dasrust
from boundary import both


def _along(dc, start, units=None, step=1.0):
    """Ten samples along `x`."""
    coord = dc.get_coord(start=start, step=step, shape=(10,), units=units)
    return dc.Patch(np.arange(10), coords={"x": coord}, dims=("x",))


def _counted(spool):
    """How many patches a spool counts before it is read, and what it holds."""
    count = len(spool)
    return count, [p.data.tolist() for p in spool], spool.get_contents()


class TestRangesInUnits:
    """A row that states no unit compares with a bound's value in base units."""

    @pytest.mark.parametrize(
        "bounds",
        [
            ("3 m", "6 m"),
            ("6 m", 3),
            ("1 km", "3 km"),
            (2000, "1 m"),
            ("1 km", 3),
            (None, "6 m"),
            ("6 m", None),
        ],
        ids=str,
    )
    @pytest.mark.parametrize("units", [(None,), (None, "m", "ft", "km")])
    def test_candidates(self, bounds, units):
        """Counts, positions and samples, whichever units the rows state."""

        def kept(dc):
            starts = (0.0, 500.0, 1995.0)
            made = [_along(dc, x, unit) for unit in units for x in starts]
            ends = [dc.get_quantity(x) if isinstance(x, str) else x for x in bounds]
            fresh = lambda: dc.spool(made).select(x=tuple(ends))  # noqa: E731
            slices = [[p.data.tolist() for p in fresh()[k : k + 1]] for k in range(3)]
            return _counted(fresh()), slices

        assert both(kept).error is None

    def test_reversed_quantities(self):
        """Two in units are refused where they are reversed."""

        def picked(dc):
            ends = tuple(map(dc.get_quantity, ("6 m", "3 m")))
            return len(dc.spool([_along(dc, 0.0)]).select(x=ends))

        assert isinstance(both(picked).error, InvalidSpoolQueryError)

    def test_from_a_directory(self, tmp_path):
        """The index of a directory compares them too."""

        def kept(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            for k in range(3):
                dc.write(_along(dc, 20.0 * k), folder / f"{k}.h5", "DASDAE")
            unit = dc.get_quantity("m")
            spool = dc.spool(folder).update(progress=None)
            return len(spool.select(x=(20 * unit, 29 * unit)))

        assert both(kept).value == 1


class TestDurations:
    """Ranges of durations are ordered, and an empty result takes selections."""

    @pytest.mark.parametrize("bounds", [(6, 20), (20, 6), (60, 50), (200, None)])
    @pytest.mark.parametrize(
        "then",
        [
            lambda x: x,
            lambda x: x.select(time=(0, 2), samples=True),
            lambda x: x.chunk(time=2),
            lambda x: x.sort("time"),
        ],
        ids=["as it is", "samples", "windows", "sorted"],
    )
    def test_reversed_or_empty(self, bounds, then):
        """The ends of no times are blank, not dates."""
        ends = tuple(x if x is None else np.timedelta64(x, "s") for x in bounds)

        def kept(dc):
            step = np.timedelta64(1, "s")
            made = [
                dc.Patch(np.arange(10), {"time": (np.arange(10) + k) * step}, ("time",))
                for k in (0, 100)
            ]
            return _counted(then(dc.spool(made).select(time=ends)))

        assert both(kept).error is None


@pytest.mark.parametrize("dtype", ["M8[s]", "int64", "float64"])
def test_a_span_on_uneven_labels(dtype):
    """A span on dates or numbers of no step is refused as it is counted."""

    def count(dc):
        time = np.array([0, 2, 5, 9]).astype(dtype)
        spool = dc.spool([dc.Patch(np.zeros(4), {"time": time}, ("time",))])
        return len(spool.select(time=(np.timedelta64(2, "s"), None)))

    assert isinstance(both(count).error, ParameterError)


class TestFlags:
    """Coordinates of whole numbers and of booleans that ride a dimension."""

    @staticmethod
    def _spool(dc):
        flags = {
            "flag": ("time", [1, 1, 2, 2, 3, 3]),
            "good": ("time", [True, False] * 3),
        }
        coords = {"time": np.arange(6.0)} | flags
        return dc.spool([dc.Patch(np.arange(6), coords=coords, dims=("time",))])

    def test_ranges_with_no_label_between(self):
        """Two that meet where no sample lies leave a patch of none."""

        def left(dc):
            time = np.array([0.0, 2.0, 5.0, 9.0])
            spool = dc.spool([dc.Patch(np.arange(4), {"time": time}, ("time",))])
            return _counted(spool.select(time=(3, None)).select(time=(None, 4)))

        assert both(left).value[:2] == (1, [[]])

    def test_ranges_that_do_not_meet(self):
        """They leave nothing, though the labels state no step."""

        def count(dc):
            spool = self._spool(dc).select(flag=(1, 1))
            return len(spool.select(flag=(2, 2))), len(spool.select(flag=(1, 2)))

        assert both(count).value == (0, 1)

    @pytest.mark.parametrize(
        "query",
        [
            {"good": True},
            {"good": (1, 1)},
            {"good": (1, 1), "flag": (1, 1)},
            {"_coords": {"good": (1, 1)}},
        ],
    )
    def test_booleans_are_named(self, query):
        """The error tells a coordinate of booleans from a misspelt name."""
        for dc in (dascore, dasrust):
            with pytest.raises(InvalidSpoolQueryError, match="labels are booleans"):
                self._spool(dc).select(**query)

    def test_misspelt(self):
        """A name that is no coordinate is still said to be none."""
        error = both(lambda dc: self._spool(dc).select(goood=(1, 1))).error
        assert "neither an attribute" in str(error)
