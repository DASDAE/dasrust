"""
Boundary tests for the last two verbs of the MVP slice (MV2): `fill_gaps`
and `select` with explicit windows, each compared with dascore at the pin.
"""

import pickle
import shutil

import dascore
import numpy as np
import pytest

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
