"""
Labels of two coordinates matched to one another, against dascore: which
coordinates are nearly equal, what two of them share, and what operators on
two patches make of it.
"""

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both

# Labels, and others of them.
PAIRS = {
    "seconds, 10 later": (1.7e9 + np.arange(20) * 0.5, 10),
    "seconds, a jitter": (1.7e9 + np.arange(20) * 0.1, np.arange(20) % 2 * 2e-7),
    "no step": (1.7e9 + np.array([0.0, 1.0, 3.5]), 10),
    "no step, a jitter": (25_000 + np.cumsum([1.1, 2.3, 0.7] * 5), 1e-10),
    "a step off": (25_000 + np.arange(20) * 0.25, 0.25),
    "half a step off": (100.0 + np.arange(20), 0.5),
    "nearly half a step off": (100_000.0 + np.arange(20), 0.49),
    "whole numbers, 1 off": (np.array([100_000, 100_010]), 1),
    "one label": (np.array([1.7e9]), 10),
    "one label, a jitter": (np.array([5_000.1]), 1e-12),
    "near zero": (np.arange(5) * 1e-9, 1e-9),
    "a label missing": (np.array([25_000, np.nan, 25_002]), 1),
}


def _pair(name, dtypes=(None, None)):
    """The two arrays of a case, each as a dtype."""
    labels, moved = PAIRS[name]
    return [np.asarray(x, dtype=t) for x, t in zip((labels, labels + moved), dtypes)]


def _patch(dc, labels, units=None):
    """A patch of a sample per label along `d`."""
    patch = dc.Patch(np.arange(float(len(labels))), {"d": labels}, ("d",))
    return patch.update_attrs(tag="a").set_units(d=units) if units else patch


class TestApproxEqual:
    """Labels are nearly equal by the step they are apart, not by their size."""

    @pytest.mark.parametrize("dtypes", [(None, None), ("f4", None), ("f4", "f4")])
    @pytest.mark.parametrize("name", PAIRS)
    def test_moved_labels(self, name, dtypes):
        """Either way round, and each one beside itself."""
        one, two = _pair(name, dtypes)

        def run(dc):
            a, b = dc.get_coord(data=one), dc.get_coord(data=two)
            copy = dc.get_coord(data=one.copy())
            managers = [
                dc.core.get_coord_manager({"d": x}, dims=("d",)) for x in (a, b, copy)
            ]
            nearly = a.approx_equal(b), b.approx_equal(a), a.approx_equal(copy)
            return nearly, [managers[0] == x for x in managers[1:]]

        assert both(run).error is None

    def test_a_later_window(self):
        """Windows of one length, 10 s apart in epoch seconds, are not equal."""
        a, b = (dasrust.get_coord(data=x) for x in _pair("seconds, 10 later"))
        assert a.approx_equal(b) is False

    @pytest.mark.parametrize(
        "kinds",
        [("m8[ns]", "i8"), ("M8[ns]", "i8"), ("m8[ns]", "u8"), ("m8[ns]", "u4")],
    )
    def test_times_and_whole_numbers(self, kinds):
        """A whole number is a duration of as many ticks, but no date, and no
        uint64 is one.
        """

        def run(dc):
            labels = np.array([0, 1, 5])
            one, two = (dc.get_coord(data=labels.astype(x)) for x in kinds)
            return one.approx_equal(two), two.approx_equal(one)

        assert both(run).error is None


class TestAlign:
    """Two coordinates share the labels that differ by rounding alone."""

    @pytest.mark.parametrize("dtypes", [(None, None), (None, "f4"), ("f4", None)])
    @pytest.mark.parametrize("name", PAIRS)
    @pytest.mark.parametrize("turned", [False, True])
    def test_moved_labels(self, name, dtypes, turned):
        """Overlapping parts of the labels, rising and falling."""
        one, two = _pair(name, dtypes)
        if len(one) > 2:
            one, two = one[:-1], two[1:]
        if turned:
            two = two[::-1]

        def run(dc):
            a, b = dc.get_coord(data=one), dc.get_coord(data=two)
            return a.align_to(b), b.align_to(a)

        assert both(run).error is None

    @pytest.mark.parametrize(
        "one, two, shared",
        [
            # in single precision, 25,000.01 and .02 are five of its digits apart
            (np.array([25_000, 25_000.01, 25_000.02], "f4"), [25_000.01], 1),
            ([0, 1, 2, 2.999999, 3, 5], [0, 1 + 1e-15, 2 - 1e-15, 3 + 1e-15], 4),
            ([3, 1, 1.5, 2], [3 + 1e-15, 1.5 - 1e-15], 2),
            ([5, 3, 3, 1], [1 - 1e-15, 3 + 1e-15, 4], 3),
        ],
    )
    def test_close_labels(self, one, two, shared):
        """Each label goes with the nearest, which it equals but for rounding."""
        assert len(np.intersect1d(one, two)) < shared

        def run(dc):
            a, b = dc.get_coord(data=np.array(one)), dc.get_coord(data=np.array(two))
            return a.align_to(b), b.align_to(a)

        one_way, _ = both(run).value
        assert len(one_way[0]) == shared

    @pytest.mark.parametrize("kind", ["f8", "f4", "i8", "m8[ns]"])
    @pytest.mark.parametrize("bools", [[False, True], [True], [True, False, True]])
    def test_bools(self, bools, kind):
        """False and True are the labels 0 and 1 of any other kind."""

        def run(dc):
            a = dc.get_coord(data=np.array(bools))
            b = dc.get_coord(data=np.arange(3).astype(kind))
            return a.align_to(b), b.align_to(a)

        assert both(run).error is None

    @pytest.mark.parametrize("kind", ["M8[ns]", "m8[ns]"])
    def test_times_and_floats(self, kind):
        """Floats share nothing with times, which is refused."""

        def run(dc):
            times = dc.get_coord(data=np.arange(3).astype(kind))
            return times.align_to(dc.get_coord(data=np.arange(3.0)))

        assert isinstance(both(run).error, TypeError)

    @pytest.mark.parametrize("kind", ["i8", "m8[ns]", "bool"])
    @pytest.mark.parametrize("count", [2, 1000])
    def test_dates_and_whole_numbers(self, kind, count):
        """Dates are refused beside any other kind, whatever the length."""
        dates = dasrust.get_coord(data=np.arange(count).astype("M8[ns]"))
        other = dasrust.get_coord(data=np.arange(2).astype(kind))
        for one, two in ((dates, other), (other, dates)):
            with pytest.raises(TypeError, match="could not be promoted"):
                one.align_to(two)

    def test_durations_and_uint64(self):
        """No uint64 is a duration, though a smaller whole number is one."""
        labels = np.array([0, 2, 3])
        spans, big, small = (
            dasrust.get_coord(data=labels.astype(x)) for x in ("m8[ns]", "u8", "u4")
        )
        for one, two in ((spans, big), (big, spans)):
            with pytest.raises(TypeError, match="could not be promoted"):
                one.align_to(two)
        assert len(spans.align_to(small)[0]) == 3


class TestSelect:
    """Labels chosen by an array of values."""

    @pytest.mark.parametrize("verb", ["select", "order"])
    @pytest.mark.parametrize(
        "kinds", [("u8", "m8[ns]"), ("m8[ns]", "u8"), ("i8", "m8[ns]")]
    )
    def test_durations_and_whole_numbers(self, verb, kinds):
        """A duration is a whole number of as many ticks, but no uint64."""

        def run(dc):
            patch = _patch(dc, np.array([0, 2, 3], kinds[0]))
            return getattr(patch, verb)(d=np.array([0, 2], kinds[1])).data

        both(run)


class TestPatches:
    """Operators on two patches go by the labels both have."""

    @pytest.mark.parametrize("part", [slice(5, 25), slice(20, 40), slice(24, 4, -1)])
    def test_windows_in_epoch_seconds(self, part):
        """A later window shares the times both hold, or none."""
        times = 1_700_000_000.0 + np.arange(40) * 0.1

        def run(dc):
            return _patch(dc, times[:20]) - _patch(dc, times[part])

        both(run)

    @pytest.mark.parametrize("other", ["ft", "s", None])
    def test_units(self, other):
        """The second's labels are read in the units of the first."""

        def run(dc):
            one = _patch(dc, np.arange(5.0), "m")
            feet = one.convert_units(d="ft")
            return one + (feet if other == "ft" else one.set_units(d=other))

        both(run)

    @pytest.mark.parametrize("kinds", [("M8[ns]", "i8"), ("M8[ns]", "m8[ns]")])
    def test_equal_grids(self, kinds):
        """Grids of the same terms are nearly equal, whatever their kinds."""

        def run(dc):
            one, two = (_patch(dc, np.arange(2).astype(x)) for x in kinds)
            return (one + two).data

        assert both(run).error is None

    @pytest.mark.parametrize("kind", ["m8[ps]", "M8[ps]"])
    def test_finer_than_nanoseconds(self, kind):
        """Labels less than a nanosecond apart stay apart, as not in dascore."""

        def added(dc):
            one, two = (np.array(x).astype(kind) for x in ([0, 2, 5], [0, 2]))
            out = _patch(dc, one) + _patch(dc, two)
            return out.data.tolist(), out.get_array("d").astype("i8").tolist()

        assert added(dasrust) == ([0.0, 2.0], [0, 2])
        assert added(dascore) == ([0.0, 0.0], [0, 0])

    def test_riders(self):
        """Riders half a step apart are other coordinates."""
        rider = 25_000 + np.arange(5) * 0.2

        def run(dc, off):
            coords = {"d": np.arange(5.0), "r": ("d", rider)}
            one = dc.Patch(np.arange(5.0), coords, ("d",))
            return one + one.update_coords(r=("d", rider + off))

        assert both(run, 0.2).error is not None
        assert both(run, 1e-11).error is None
