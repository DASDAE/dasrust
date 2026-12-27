"""
Windows, cuts and plans where a row of the index says less of its labels than
its patch holds: steps rounded to a tick, samples a second coordinate's
selection cut, pieces in other units. Each compared with dascore.
"""

from fractions import Fraction

import numpy as np
import pytest

from boundary import both

T0 = np.datetime64("2024-01-01", "ns")
SEC = np.timedelta64(1, "s")


def _seen(spool):
    """A spool's length, contents and patches."""
    return len(spool), spool.get_contents(), list(spool)


def _third(k):
    """A second coordinate, of which each value marks every third sample."""
    return k % 3


def _clock(dc, first, count, rate, rider=None):
    """`count` samples of a clock of `rate` Hz, each numbered by its tick."""
    k = np.arange(first, first + count)
    whole = dc.get_coord(start=T0, step=Fraction(1, rate), shape=(first + count,))
    beside = {} if rider is None else {"r": ("x", rider(k))}
    return dc.Patch(k, {"x": whole[slice(first, None)], **beside}, ("x",))


def _ticks(rate, *pairs):
    """Windows from one of a clock's samples to another."""
    ends = np.array(pairs) * 1_000_000_000 // rate
    return T0 + ends.astype("timedelta64[ns]")


def _numbers(dc, labels, units=None, rider=None, dtype="int64"):
    """A patch of these labels, numbered from the first one's place in metres."""
    x = np.asarray(labels, dtype)
    k = np.arange(len(x)) + (x[0] // 100 if units == "cm" else x[0])
    beside = {} if rider is None else {"r": ("x", rider(k))}
    return dc.Patch(k, {"x": dc.get_coord(data=x, units=units), **beside}, ("x",))


class TestRoundedSteps:
    """A joined row states its step to the nanosecond."""

    @pytest.mark.parametrize("rate", [3, 1024, 3000, 44_100])
    @pytest.mark.parametrize("parts", [1, 2])
    @pytest.mark.parametrize("verb", ["select", "cut"])
    def test_windows_of_a_concatenation(self, rate, parts, verb):
        """Windows at whole seconds hold their first and last samples."""

        def run(dc):
            size = 8 // parts * rate
            patches = [_clock(dc, k * size, size, rate) for k in range(parts)]
            joined = dc.spool(patches).concatenate(x=None)
            return _seen(
                getattr(joined, verb)(x=T0 + np.array([[1, 1], [1, 2], [3, 5]]) * SEC)
            )

        both(run)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_windows_of_a_chunked_cut(self, dtype):
        """A plan states a window's ends a little past its labels."""

        def run(dc):
            spool = dc.spool(_numbers(dc, np.arange(26) * 0.25, dtype=dtype))
            pieces = spool.cut(x=[[4, 6.5]]).chunk(x=1.0, keep_partial=True)
            return _seen(pieces.select(x=[[3.5, 8], [3.5, 5.5], [5.5, 5.5]]))

        both(run)


class TestSamplesARiderLeft:
    """A selection by a second coordinate leaves holes no row states."""

    @pytest.mark.parametrize("spool", ["selected", "union", "merged", "cut"])
    def test_windows(self, spool):
        """A window in a hole holds nothing, and states nothing."""

        def run(dc):
            left = dc.spool(_numbers(dc, np.arange(10), rider=_third)).select(r=(1, 1))
            more = dc.spool(_numbers(dc, np.arange(10, 20), rider=_third))
            views = {
                "selected": lambda: left,
                "union": lambda: left + more,
                "merged": lambda: (left + more).chunk(x=None),
                "cut": lambda: left.cut(x=[[0, 8]]),
            }
            return _seen(views[spool]().select(x=[[2, 3], [4, 4], [3, 9], [11, 13]]))

        both(run)

    def test_the_step_of_a_merge(self):
        """Merged again after a range, they are a step of their own apart."""

        def run(dc):
            parts = [_clock(dc, 15 * k, 15, 1000, _third) for k in range(3)]
            left = dc.spool(parts).chunk(x=0.011, keep_partial=True).select(r=(0, 0))
            within = tuple(_ticks(1000, (8, 40))[0])
            return _seen(left.chunk(x=None).select(x=within).chunk(x=None))

        both(run)


class TestOtherUnits:
    """Pieces in metres and in centimetres, labelled by whole numbers."""

    @pytest.mark.parametrize("verb", ["select", "cut"])
    def test_windows_of_a_merge(self, verb):
        """A window finds the samples of the pieces it converted."""

        def run(dc):
            parts = [
                _numbers(dc, [-3, -2, -1], "m"),
                _numbers(dc, [0, 100, 200, 300], "cm"),
            ]
            merged = dc.spool(parts).chunk(x=None)
            return _seen(getattr(merged, verb)(x=[[1, 1], [-2, 2]]))

        both(run)
