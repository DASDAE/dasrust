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


def _held(spool):
    """The samples and labels of a spool's patches."""
    return [(p.data.tolist(), p.get_array("x")) for p in spool]


def _third(k):
    """A second coordinate, of which each value marks every third sample."""
    return k % 3


def _flagged(k):
    """A second coordinate that marks 36 samples of each 40."""
    return (k % 40 > 3) * 1


def _falling(k):
    """A second coordinate that falls as the first rises."""
    return 100.0 - k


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

    @pytest.mark.parametrize("rate", [60, 300, 3000])
    @pytest.mark.parametrize("merged", [False, True])
    def test_a_cut_of_what_a_flag_kept(self, rate, merged):
        """A stretch that two files hold keeps its labels to the last sample."""

        def run(dc):
            parts = [_clock(dc, 30 * k, 30, rate, _flagged) for k in range(2)]
            kept = dc.spool(parts).select(r=(1, 1))
            kept = kept.chunk(x=None) if merged else kept
            return _seen(kept.cut(x=_ticks(rate, (6, 40))))

        both(run)

    @pytest.mark.parametrize("rate", [1000, 1024, 44_100])
    @pytest.mark.parametrize("then", ["cut", "merge", "windows"])
    def test_plans_of_every_third_sample(self, rate, then):
        """Pieces of what a rider left meet where its samples do."""

        def run(dc):
            parts = [_clock(dc, 15 * k, 15, rate, _third) for k in range(2)]
            cut = dc.spool(parts).select(r=(0, 0)).cut(x=_ticks(rate, (6, 24)))
            again = _ticks(rate, (9, 21))
            return _held(
                {
                    "cut": lambda: cut.cut(x=again),
                    "merge": lambda: cut.chunk(x=None),
                    "windows": lambda: cut.select(x=again),
                }[then]()
            )

        both(run)

    @pytest.mark.parametrize("rate", [3, 300, 1000, 44_100])
    def test_a_merge_of_windows(self, rate):
        """So do windows of them, one plan upon another."""

        def run(dc):
            left = dc.spool(_clock(dc, 0, 30, rate, _third)).select(r=(0, 0))
            return _held(left.chunk(x=10 / rate, keep_partial=True).chunk(x=None))

        both(run)

    @pytest.mark.parametrize("first", [T0, np.timedelta64(0, "ns")])
    @pytest.mark.parametrize("kw", [{"x": None}, {"x": np.timedelta64(250, "ns")}])
    def test_a_lone_sample_beside_two_steps(self, first, kw):
        """It is planned at the step between theirs, in whole nanoseconds."""

        def run(dc):
            parts = [[0, 100, 200], [5000, 5101, 5202], [5303], [9000]]
            ticks = [first + np.array(x, "m8[ns]") for x in parts]
            spool = dc.spool(
                [dc.Patch(np.arange(len(x)), {"x": x}, ("x",)) for x in ticks]
            )
            return _seen(spool.chunk(**kw))

        both(run)

    def test_windows_of_windows(self):
        """Windows whose steps round up and down, the last of one sample."""

        def run(dc):
            ticks = np.round(np.arange(79, 125) * 1e9 / 1024) + 97_656
            patch = dc.Patch(np.arange(46), {"x": T0 + ticks.astype("m8[ns]")}, ("x",))
            windows = dc.spool(patch).chunk(x=0.004882812, keep_partial=True)
            return _seen(windows.chunk(x=0.055664062, keep_partial=True))

        both(run)

    @pytest.mark.parametrize("rate", [300, 1024, 2048, 44_100])
    @pytest.mark.parametrize("overlap", [None, 4])
    def test_equal_windows_of_windows(self, rate, overlap):
        """Windows, overlapping or not, cut again at their own length."""

        def run(dc):
            ticks = np.round(np.arange(26) * 1e9 / rate).astype("m8[ns]")
            spool = dc.spool(dc.Patch(np.arange(26), {"x": T0 + ticks}, ("x",)))
            shared = overlap and overlap / rate
            return _seen(spool.chunk(x=5 / rate, overlap=shared).chunk(x=5 / rate))

        both(run)

    @pytest.mark.parametrize("rate", [300, 44_100, 48_000])
    def test_windows_of_windows_of_a_range(self, rate):
        """Windows of windows, after a range and a rider, hold every sample."""

        def run(dc):
            spool = dc.spool(_clock(dc, 41, 84, rate, _third)).select(r=(0, 2))
            ranged = spool.select(x=(_ticks(rate, (43, 43))[0][0], None))
            return _held(ranged.chunk(x=38.6 / rate).chunk(x=16 / rate))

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

    @pytest.mark.parametrize("rider", [_third, _falling])
    @pytest.mark.parametrize("verb", ["select", "cut"])
    def test_after_windows_of_it(self, rider, verb):
        """Windows of it do, also where a range cut the dimension before."""

        def run(dc):
            spool = dc.spool(_numbers(dc, np.arange(12), rider=rider))
            left = spool.select(x=(0, 10)).select(r=[[1, 1], [95, 96]])
            return _held(getattr(left, verb)(x=[[2, 3], [4, 9]]))

        both(run)

    def test_the_step_of_a_merge(self):
        """Merged again after a range, they are a step of their own apart."""

        def run(dc):
            parts = [_clock(dc, 15 * k, 15, 1000, _third) for k in range(3)]
            left = dc.spool(parts).chunk(x=0.011, keep_partial=True).select(r=(0, 0))
            within = tuple(_ticks(1000, (8, 40))[0])
            return _seen(left.chunk(x=None).select(x=within).chunk(x=None))

        both(run)

    @pytest.mark.parametrize("rate", [3, 300, 1024, 44_100])
    def test_chunks_as_long_as_its_runs(self, rate):
        """Two of three samples left, which a chunk of two samples holds."""

        def run(dc):
            left = dc.spool(_clock(dc, 25, 36, rate, _third)).select(r=(1, 2))
            within = left.chunk(x=None).select(x=_ticks(rate, (31, 42)))
            return _held(within.chunk(x=2 / rate))

        both(run)

    @pytest.mark.parametrize(
        ("rate", "every", "size", "kept"),
        [(1024, 2, 77, 0), (44_100, 4, 20, 1), (48_000, 3, 77, 0)],
    )
    def test_plans_of_two_files(self, rate, every, size, kept, tmp_path):
        """What a rider left of two files of a clock meets as in memory."""

        def parts(dc):
            for k in np.arange(size), np.arange(size, size + 42):
                x = T0 + np.round(k * 1e9 / rate).astype("m8[ns]")
                yield dc.Patch(k, {"x": x, "r": ("x", k % every)}, ("x",))

        def planned(spool):
            left = spool.select(r=(kept, kept))
            plans = [
                left.chunk(x=None),
                left.chunk(x=9 * every / rate),
                left.fill_gaps(x=None),
                left.concatenate(x=None),
            ]
            ends = ["x_min", "x_max", "x_step"]
            return [(_held(x), x.get_contents()[ends]) for x in plans]

        def files(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            for k, part in enumerate(parts(dc)):
                dc.write(part, folder / f"{k}.h5", "DASDAE")
            return planned(dc.spool(folder).update())

        both(files)
        both(lambda dc: planned(dc.spool(list(parts(dc)))))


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

    @pytest.mark.parametrize(
        ("metres", "centimetres"),
        [
            ([0, 1, 3], [400, 500, 700]),
            ([0, 1, 2], [400, 500, 700]),
            ([0, 1, 3], [400, 500, 600]),
        ],
    )
    @pytest.mark.parametrize("dtype", ["int32", "int64"])
    def test_a_plan_over_a_concatenation(self, metres, centimetres, dtype):
        """Joined end to end and chunked, uneven ones keep their samples."""

        def run(dc):
            parts = [
                _numbers(dc, metres, "m", dtype=dtype),
                _numbers(dc, centimetres, "cm", dtype=dtype),
            ]
            joined = dc.spool(parts).concatenate(x=None)
            return _seen(joined.chunk(x=2, keep_partial=True))

        both(run)

    @pytest.mark.parametrize("dtype", ["int32", "uint16", "float32"])
    def test_cuts_of_a_concatenation(self, dtype, tmp_path):
        """Labels between two whole metres are not cut off."""

        def run(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            parts = [
                _numbers(dc, [0, 1, 2], "m", dtype=dtype),
                _numbers(dc, [350, 450, 550], "cm", dtype=dtype),
            ]
            for k, part in enumerate(parts):
                dc.write(part, folder / f"{k}.h5", "DASDAE")
            views = dc.spool(parts), dc.spool(folder).update()
            return [_held(x.concatenate(x=None).cut(x=[[1, 4]])) for x in views]

        both(run)

    @pytest.mark.parametrize("units", ["m", "cm"])
    def test_riders_of_windows(self, units):
        """What a window leaves of a second coordinate is told or unknown."""

        def run(dc):
            scale = {"m": 1, "cm": 100}[units]
            parts = [
                _numbers(dc, np.arange(9), "m", _third),
                _numbers(dc, np.arange(9, 23) * scale, units, _third),
            ]
            left = dc.spool(parts).select(r=(1, 2))
            return _seen(left.chunk(x=5, keep_partial=True))

        both(run)

    def test_a_cut_beside_a_patch_it_leaves_out(self):
        """Riders are compared where patches overlap, not beside a window."""

        def run(dc):
            joined = dc.spool(
                [
                    _numbers(dc, np.arange(0, 2100, 100), "cm", _falling),
                    _numbers(dc, np.arange(2100, 2500, 100), "cm", _falling),
                ]
            ).chunk(x=None)
            others = [
                _numbers(dc, np.arange(a, b), "m", _falling)
                for a, b in ((25, 64), (64, 90))
            ]
            return _seen((joined + dc.spool(others)).cut(x=[[39, 42], [60, 70]]))

        both(run)


@pytest.mark.parametrize("rider", [_third, _falling])
def test_a_cut_across_a_joined_gap(rider):
    """A cut refuses to join riders whose rows state unlike steps."""

    def run(dc):
        spool = dc.spool(
            [
                _numbers(dc, np.arange(a, b), rider=rider)
                for a, b in ((0, 3), (4, 7), (7, 12))
            ]
        )
        cut = (spool[:2].concatenate(x=None) + spool[2:]).cut(x=[[2, 9]])
        # labels given anew, as dascore states the first ones' step as a float
        patches = [p.update_coords(x=p.get_array("x")) for p in cut]
        return len(cut), cut.get_contents(), patches

    both(run)
