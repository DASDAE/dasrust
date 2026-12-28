"""
Boundary tests for the last two verbs of the MVP slice (MV2): `fill_gaps`
and `select` with explicit windows, each compared with dascore at the pin.
"""

import itertools
import pickle
import shutil
import warnings

import dascore
import numpy as np
import pytest
from dascore.exceptions import CoordError, InvalidSpoolQueryError

import dasrust
from boundary import both

DIMS = ("distance", "time")


def _seen(spool):
    """A spool's length, contents and patches, each read now."""
    if isinstance(spool, dascore.Patch):
        return spool
    return len(spool), spool.get_contents(), list(spool)


def _gappy(dc, where, root, **kwargs):
    """Four example patches a second apart, in memory or in a directory."""
    if where == "memory":
        return dc.get_example_spool("random_das", time_gap=1, length=4, **kwargs)
    pristine, work = root / f"gappy{sorted(kwargs.items())}", root / "gappy_work"
    if not pristine.exists():
        spool = dascore.get_example_spool("random_das", time_gap=1, length=4, **kwargs)
        dascore.examples.spool_to_directory(spool, pristine)
        (pristine / ".dascore_index.sqlite3").unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(pristine, work)
    return dc.spool(work).update(progress=None)


def _small(dc, starts, dtypes=None, steps=None):
    """One-channel patches of three samples each, starting where given."""
    dtypes = dtypes or [np.float64] * len(starts)
    steps = steps or [1.0] * len(starts)
    patches = [
        dc.Patch(
            data=np.arange(3, dtype=dtype)[None],
            coords={
                "distance": [0],
                "time": dc.get_coord(start=start, step=step, shape=(3,)),
            },
            dims=DIMS,
        )
        for start, dtype, step in zip(starts, dtypes, steps, strict=True)
    ]
    return dc.spool(patches)


FILLS = {
    "two_seconds": lambda s: s.fill_gaps(time=2),
    "too_narrow": lambda s: s.fill_gaps(time=0.5),
    "every_gap": lambda s: s.fill_gaps("time"),
    "samples": lambda s: s.fill_gaps(time=300, samples=True),
    "few_samples": lambda s: s.fill_gaps(time=3, samples=True),
    "zeros": lambda s: s.fill_gaps(time=2, fill_value=0),
    "none_value": lambda s: s.fill_gaps(time=2, fill_value=None),
    "chunked": lambda s: s.fill_gaps("time").chunk(time=4),
    "chunked_overlap": lambda s: s.fill_gaps("time").chunk(time=4, overlap=1),
    "chunked_partial": lambda s: s.fill_gaps("time").chunk(time=7, keep_partial=True),
    "merged": lambda s: s.fill_gaps("time").chunk(time=None),
    "own_tolerance": lambda s: s.fill_gaps(time=0.5).chunk(time=None, tolerance=2),
    "distance_chunk": lambda s: s.fill_gaps("time").chunk(distance=100),
    "selected_after": lambda s: s.fill_gaps("time").select(
        time=(
            np.datetime64("2020-01-03T00:00:09"),
            np.datetime64("2020-01-03T00:00:13"),
        )
    ),
    "selected_first": lambda s: s.select(distance=(10, 100)).fill_gaps("time"),
    "selected_chunked": lambda s: (
        s.select(time=(None, "2020-01-03T00:00:20")).fill_gaps("time").chunk(time=3)
    ),
    "emptied": lambda s: s.select(time=(None, "2019-01-01")).fill_gaps("time"),
    "emptied_chunked": lambda s: (
        s.select(time=(None, "2019-01-01")).fill_gaps("time").chunk(time=1)
    ),
    "indexed": lambda s: s.fill_gaps("time")[0],
    "sliced": lambda s: s.fill_gaps(time=0.5)[1:3],
    "sorted": lambda s: s.fill_gaps(time=0.5).sort("time"),
    "distance": lambda s: s.fill_gaps("distance"),
    "unknown": lambda s: s.fill_gaps("nothing"),
    "no_dim": lambda s: s.fill_gaps(),
    "two_dims": lambda s: s.fill_gaps(time=1, distance=2),
    "bad_samples": lambda s: s.fill_gaps(time=1.5, samples=True),
    "negative_samples": lambda s: s.fill_gaps(time=-1, samples=True),
    "bad_conflict": lambda s: s.fill_gaps("time", conflict="nope"),
    "fill_value_chunk": lambda s: s.chunk(time=4, fill_value=0),
}


class TestFillGaps:
    """Gaps up to a size filled lazily; chunks of the fill load its files."""

    @pytest.mark.parametrize("name", sorted(FILLS))
    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_fill(self, tmp_path, where, name):
        """The filled spool's contents and patches."""
        both(lambda dc: _seen(FILLS[name](_gappy(dc, where, tmp_path))))

    @pytest.mark.parametrize("conflict", ["keep_first", "drop"])
    def test_conflict(self, conflict):
        """Windows of a fill carry the attrs the fill settled."""

        def run(dc):
            spool = _gappy(dc, "memory", None)
            spool = dc.spool([x.update_attrs(gain=i) for i, x in enumerate(spool)])
            filled = spool.fill_gaps("time", conflict=conflict)
            return _seen(filled), _seen(filled.chunk(time=4))

        both(run)

    def test_one_sample_windows_inside_a_gap(self):
        """A one-sample window inside a gap holds the fill alone."""
        both(lambda dc: _seen(_small(dc, [0.0, 5.0]).fill_gaps("time").chunk(time=1)))

    def test_fill_only_windows(self):
        """A window only of fill takes the stretch's dtype."""
        spool = lambda dc: _small(dc, [0.0, 10.0], [np.float64, np.int32])  # noqa

        def windows(dc):
            chunked = spool(dc).fill_gaps("time").chunk(time=3)
            # the int32 rows' own windows cannot hold the NaN they fill
            return chunked.get_contents(), chunked[1], chunked[2]

        both(windows)
        both(lambda dc: _seen(spool(dc).fill_gaps("time")))

    def test_integers_cannot_hold_nan(self):
        """A fill value the data cannot hold raises as the patch loads."""
        ints = lambda dc: _small(dc, [0.0, 5.0], [np.int32] * 2)  # noqa
        both(lambda dc: _seen(ints(dc).fill_gaps("time")))
        both(lambda dc: _seen(ints(dc).fill_gaps("time", fill_value=-1)))

    def test_steps_that_do_not_fit(self):
        """A stretch whose steps differ by more than its grid allows raises."""
        # raised as the fill is first asked for
        both(
            lambda dc: (
                _small(dc, [0, 5.0], steps=[1.0, 1.5]).fill_gaps("time") is not None
            )
        )
        both(
            lambda dc: _seen(_small(dc, [0.0, 5.0], steps=[1.0, 1.5]).fill_gaps("time"))
        )

    def test_steps_a_little_apart(self):
        """Steps parts per million apart fill on the first one's grid."""
        steps = [1.0, 1.0 + 1e-7]
        both(lambda dc: _seen(_small(dc, [0.0, 5.0], steps=steps).fill_gaps("time")))

    def test_overlap_and_seam(self):
        """Overlapping and touching patches join as well as filling."""
        spool = lambda dc: _small(dc, [0.0, 2.0, 3.0, 9.0])  # noqa
        both(lambda dc: _seen(spool(dc).fill_gaps(time=4)))
        both(lambda dc: _seen(spool(dc).fill_gaps(time=4).chunk(time=2)))

    @pytest.mark.parametrize("dtype", [float, "datetime64[ns]", int])
    def test_riders(self, dtype):
        """A coordinate riding the filled dimension fills, or is left out."""

        def run(dc):
            spool = _gappy(dc, "memory", None)
            ride = lambda p: p.get_array("time").astype("int64").astype(dtype)  # noqa
            spool = dc.spool([p.update_coords(t2=("time", ride(p))) for p in spool])
            filled = spool.fill_gaps("time")
            return _seen(filled), _seen(filled.chunk(time=4))

        both(run)

    def test_equality_and_pickle(self, tmp_path):
        """Fills of other values differ; a pickled fill loads the same."""

        def run(dc):
            spool = _gappy(dc, "directory", tmp_path)
            nan, zero = spool.fill_gaps("time"), spool.fill_gaps("time", fill_value=0)
            again = pickle.loads(pickle.dumps(nan))
            return nan == zero, nan == again, _seen(again), _seen(again.chunk(time=4))

        both(run)

    def test_class(self):
        """The method is dasrust's."""
        assert "fill_gaps" in vars(dasrust.Spool)


class TestReviewMv2:
    """The counterpart review's findings on the fill."""

    def test_snap_then_chunk_trims_after_the_snap(self, tmp_path):
        """A chunk of a snap trims each patch once it is snapped."""
        path = tmp_path / "uneven.h5"
        time = dascore.get_coord(data=np.array([0, 1.4, 2.1, 3.0]))
        patch = dascore.Patch(
            data=np.arange(4.0)[None],
            coords={"distance": [0], "time": time},
            dims=DIMS,
        )
        patch.io.write(path, "dasdae")
        both(
            lambda dc: _seen(
                dc.spool(path, snap=False).snap_coords("time").chunk(time=2)
            )
        )

    def test_pickled_view_of_a_fill(self):
        """A pickled slice of a fill chunks only what it holds."""

        def run(dc):
            filled = _gappy(dc, "memory", None).fill_gaps(time=0.5)[1:2]
            return _seen(pickle.loads(pickle.dumps(filled)).chunk(time=None))

        both(run)

    def test_failed_fill_chunks_with_its_own_conflict(self):
        """A fill whose attrs conflict still chunks under another policy."""

        def run(dc):
            spool = _small(dc, [0.0, 5.0])
            spool = dc.spool([p.update_attrs(gain=i) for i, p in enumerate(spool)])
            return _seen(spool.fill_gaps("time").chunk(time=3, conflict="drop"))

        both(run)

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize("selected", [False, True])
    @pytest.mark.parametrize("pickled", [False, True])
    @pytest.mark.parametrize("size", [None, 3, 7.5])
    def test_a_chunk_reads_what_the_fill_read(
        self, size, pickled, selected, where, tmp_path
    ):
        """Labels of no step are read once, with one warning, as a fill of
        them is chunked.
        """
        uneven = np.array([0, 1.2, 2.4, 3, 4.2, 5.4, 6, 7.2, 8.4, 9])

        def patches(dc):
            return [
                dc.Patch(
                    data=np.arange(10.0)[None] + start,
                    coords={"distance": [0], "time": start + uneven},
                    dims=DIMS,
                )
                for start in (0, 13)
            ]

        if where == "directory":
            for num, patch in enumerate(patches(dascore)):
                patch.io.write(tmp_path / f"{num}.h5", "DASDAE")

        def run(dc):
            files = where == "directory"
            spool = dc.spool(tmp_path if files else patches(dc))
            spool = spool.update(progress=None) if files else spool
            if selected:
                spool = spool.select(time=(3.5, 19))
            filled = spool.fill_gaps(time=4)
            filled = pickle.loads(pickle.dumps(filled)) if pickled else filled
            return _seen(filled.chunk(time=size, keep_partial=size is not None))

        both(run)

    def test_integers_past_a_double(self):
        """Integer labels past 2**53 fill."""

        def run(dc):
            x = dc.get_coord(start=2**53, step=4, shape=(3,))
            patch = dc.Patch(data=np.arange(3.0), coords={"x": x}, dims=("x",))
            return _seen(dc.spool([patch]).fill_gaps("x"))

        both(run)

    def test_fill_windows_take_hidden_rows_dtype(self):
        """An all-fill window's dtype counts rows inside others too."""

        def run(dc):
            dtypes = [np.float32, np.float64, np.float32]
            chunked = (
                _small(dc, [0.0, 0.0, 10.0], dtypes).fill_gaps("time").chunk(time=3)
            )
            return chunked.get_contents(), chunked[1], chunked[2]

        both(run)

    def test_rider_of_nanoseconds(self):
        """A rider over a few nanoseconds of a modern time stays."""

        def run(dc):
            time = np.datetime64("2020-01-01") + np.arange(3).astype("m8[ns]")
            patch = dc.Patch(
                data=np.arange(3.0),
                coords={"time": time, "t2": ("time", np.arange(3))},
                dims=("time",),
            )
            return _seen(dc.spool([patch]).fill_gaps("time"))

        both(run)


START = np.datetime64("2024-01-01", "ns")


def _line(dc, x, **on_x):
    """A patch along x, its data counting its samples."""
    coords = {"x": np.asarray(x)} | {k: ("x", np.asarray(v)) for k, v in on_x.items()}
    return dc.Patch(np.arange(float(len(x))), coords=coords, dims=("x",))


def _held(dc, patches, where, root):
    """A spool of the patches, in memory or of their files."""
    if where == "memory":
        return dc.spool(patches)
    folder = root / dc.__name__
    folder.mkdir()
    for k, patch in enumerate(patches):
        dc.write(patch, folder / f"{k}.h5", "DASDAE")
    return dc.spool(folder).update(progress=None)


def _data(spool):
    """The samples of each patch that holds some."""
    return [p.data.tolist() for p in spool if p.size]


@pytest.mark.parametrize("where", ["memory", "files"])
class TestSelectionBesideAFill:
    """A selection by a coordinate along the filled dimension keeps the samples
    it keeps of the loaded patches (DASDAE/dascore#2035).
    """

    def _check(self, spools, root, where, asked, fill=None):
        """The samples a selection of the filled spool keeps, in both."""

        def run(dc):
            filled = _held(dc, spools(dc), where, root).fill_gaps(x=fill)
            found = filled.select(**asked)
            assert _data(found) == _data(dc.spool(list(filled)).select(**asked))
            return _data(found)

        return both(run).value

    @pytest.mark.parametrize("kind", [int, float])
    @pytest.mark.parametrize("fall", [False, True])
    def test_times_rounded_to_nanoseconds(self, where, kind, fall, tmp_path):
        """The times of 1024 Hz, uneven once rounded, lose no sample."""
        k = np.arange(16)
        x = START + np.round(k * 1e9 / 1024).astype("m8[ns]")
        x = x[::-1] if fall else x
        make = lambda dc: [_line(dc, x, good=k.astype(kind))]  # noqa
        assert self._check(make, tmp_path, where, {"good": (3, 9)}) == [
            [3, 4, 5, 6, 7, 8, 9]
        ]

    @pytest.mark.parametrize("kind", [int, float])
    def test_a_patch_with_a_hole(self, where, kind, tmp_path):
        """A patch whose labels state no step has nothing filled."""
        x = np.r_[0:5, 8:12].astype(float)
        make = lambda dc: [_line(dc, x, good=(x % 2).astype(kind))]  # noqa
        assert self._check(make, tmp_path, where, {"good": (1, 1)}) == [[1, 3, 6, 8]]

    @pytest.mark.parametrize("flag", [3, 3.0, "a"])
    def test_a_single_sample(self, where, flag, tmp_path):
        """A patch of one sample is found by its flag."""
        make = lambda dc: [_line(dc, [4.0], good=[flag])]  # noqa
        asked = {"good": flag if flag == "a" else (3, 3)}
        assert self._check(make, tmp_path, where, asked) == [[0]]

    @pytest.mark.parametrize("first", [0, 20])
    def test_a_range_to_a_single_time(self, where, first, tmp_path):
        """A range of times keeps a patch of one sample, which has no step."""

        def make(dc):
            second = np.timedelta64(1, "s")
            return [_line(dc, START + k * second) for k in (np.arange(8), np.r_[23])]

        asked = {"x": (START + np.timedelta64(first, "s"), None)}
        found = self._check(make, tmp_path, where, asked, fill=4)
        assert found == ([[0, 1, 2, 3, 4, 5, 6, 7]] if first == 0 else []) + [[0]]

    def test_over_a_filled_gap(self, where, tmp_path):
        """A range over a filled gap keeps what was recorded, not the fill."""

        def make(dc):
            parts = np.arange(3.0), np.arange(5.0, 8.0)
            return [_line(dc, x, depth=2 * x) for x in parts]

        assert self._check(make, tmp_path, where, {"depth": (2, 12)}) == [[1, 2, 0, 1]]

    def test_whole_numbers_beside_floats(self, where, tmp_path):
        """A flag of whole numbers that joins to floats outlives a fill."""

        def make(dc):
            flags = np.array([1, 0, 1]), np.array([1.0, 0.0, 1.0])
            return [
                _line(dc, x + np.arange(3.0), good=g) for x, g in zip((0, 5), flags)
            ]

        assert self._check(make, tmp_path, where, {"good": (1, 1)}) == [[0, 2, 0, 2]]

    def test_whole_numbers_over_a_gap(self, where, tmp_path):
        """A flag of whole numbers holds no NaN, so a filled gap drops it."""

        def run(dc):
            parts = np.arange(3.0), np.arange(5.0, 8.0)
            patches = [_line(dc, x, good=np.ones(3, int)) for x in parts]
            filled = _held(dc, patches, where, tmp_path).fill_gaps(x=None)
            assert "good" not in filled[0].coords.coord_map
            return filled.select(good=(1, 1))

        assert isinstance(both(run).error, InvalidSpoolQueryError)

    def test_a_fractional_rate(self, where, tmp_path):
        """Every sample of 44100 Hz counts, though its step is rounded."""

        def make(dc):
            x = dc.get_coord(start=START, step=(1, 44100), shape=(4410,))
            coords = {"x": x, "good": ("x", np.arange(4410))}
            return [dc.Patch(np.arange(4410.0), coords=coords, dims=("x",))]

        found = self._check(make, tmp_path, where, {"good": (4000, 4002)})
        assert found == [[4000, 4001, 4002]]


CELLED = {
    "joined": lambda s: s.chunk(x=None),
    "filled": lambda s: s.fill_gaps(x=None),
    "windows": lambda s: s.chunk(x=2),
    "one_each": lambda s: s.fill_gaps(x=None).chunk(x=1),
    "again": lambda s: s.chunk(x=None).select(x=(0, 2)).chunk(x=None),
}


class TestCellBounds:
    """The contents state `x_start` and `x_stop`, the bounds of cells, where
    the patches hold them (DASDAE/dascore#2041).
    """

    @staticmethod
    def _cells(dc, start, kind=float):
        """A patch of three cells, each a half either way of its label."""
        x = np.arange(start, start + 3).astype(kind)
        return _line(dc, x, x_start=x - 0.5, x_stop=x + 0.5)

    @staticmethod
    def _stated(spool):
        """Whether each patch holds the bounds, as its contents state."""
        held = ["x_start" in p.coords.coord_map for p in spool]
        contents = spool.get_contents()
        for name in ("x_start_min", "x_stop_max"):
            column = contents[name].notna().tolist() if name in contents else None
            assert (column or [False] * len(held)) == held
        return held

    @pytest.mark.parametrize("where", ["memory", "files"])
    @pytest.mark.parametrize("kind", [int, float])
    @pytest.mark.parametrize("starts", [(0, 3), (0, 5), (0, 3, 9), (0,)])
    @pytest.mark.parametrize("make", CELLED)
    def test_stated_where_held(self, make, starts, kind, where, tmp_path):
        """A selection by them finds the loaded patches' samples or is refused."""

        def run(dc):
            patches = [self._cells(dc, x, kind) for x in starts]
            spool = CELLED[make](_held(dc, patches, where, tmp_path))
            held = self._stated(spool)
            if any(held):
                found = _data(spool.select(x_start=(0, 4)))
                assert found == _data(dc.spool(list(spool)).select(x_start=(0, 4)))
                return held, found
            with pytest.raises(InvalidSpoolQueryError, match="x_start"):
                spool.select(x_start=(0, 4))
            return held

        assert both(run).error is None

    def test_labels_kept_by_a_tolerance(self):
        """Uneven patches a tolerance joins keep their labels and cells."""

        def run(dc):
            patches = [
                _line(dc, x, x_start=x - 0.5, x_stop=x + 0.5)
                for x in (np.array([0, 1.2, 2.1, 3.4]), np.array([5.0, 6.3, 7.1]))
            ]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                joined = dc.spool(patches).chunk(x=None, tolerance=3)
            return joined.get_contents(), "x_start" in joined[0].coords.coord_map

        assert both(run).error is None


class TestSingleSamples:
    """A range on windows of a fill of patches of one sample each, which state
    no step, gives the samples it gives of the loaded windows.
    """

    @staticmethod
    def _asked(spool, labels):
        """How many ranges between two labels give the loaded windows' samples,
        and how many are refused; none gives others.
        """
        whole, right, refused = dasrust.spool(list(spool)), 0, 0
        for asked in itertools.combinations_with_replacement(np.sort(labels), 2):
            try:
                found = _data(spool.select(x=asked))
            except CoordError:
                refused += 1
                continue
            np.testing.assert_equal(found, _data(whole.select(x=asked)))
            right += 1
        return right, refused

    def test_of_falling_numbers(self):
        """Where dascore gives NaN for recorded samples; windows whose numbers
        leave no grid are refused.
        """
        x = np.array([22, *range(19, 7, -1), 5, 4, 3, 2, 0]) / 300
        singles = dasrust.spool([_line(dasrust, x)]).chunk(x=1 / 300, keep_partial=True)
        spool = singles.fill_gaps(x=50 / 300).chunk(x=3 / 300, keep_partial=True)
        assert self._asked(spool, x) == (157, 14)

    def test_of_rounded_times(self):
        """1024 Hz, uneven once rounded to nanoseconds: the windows cut where
        that leaves no grid are refused.
        """
        x = (START + np.round(np.arange(33) * 1e9 / 1024).astype("m8[ns]"))[::-1]
        one = np.timedelta64(976562, "ns")
        parts = [_line(dasrust, x[-2:]), _line(dasrust, x[:-2])]
        singles = dasrust.spool(parts).chunk(x=one, keep_partial=True)
        spool = singles.fill_gaps(x=None).chunk(x=5.5 / 1024, keep_partial=True)
        labels = np.unique(np.concatenate([p.get_array("x") for p in spool]))
        assert self._asked(spool, labels) == (471, 90)

    def test_past_a_label(self):
        """Ranges that end between labels, on windows with gaps."""
        parts = [_line(dasrust, x) for x in ([0.0, 1, 2], [5.0, 6, 20, 21, 22])]
        singles = dasrust.spool(parts).chunk(x=1.0, keep_partial=True)
        spool = singles.fill_gaps(x=50.0).chunk(x=3.0, keep_partial=True)
        ends = np.arange(-1, 24, 0.5)
        assert self._asked(spool, ends) == (len(ends) * (len(ends) + 1) // 2, 0)
