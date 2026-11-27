"""
Boundary tests for `Spool.cut` (IN-a, IN-b): windows joined across the
patches they reach, each compared with dascore at the pin, on the
inventory example's patch whole, split at an epoch, split between its two
zones, and as a directory of those pieces.
"""

import pickle
import shutil

import dascore
import numpy as np
import pandas as pd
import pytest

from boundary import both

SEC = np.timedelta64(1, "s")
DIMS = ("distance", "time")


def _patch(dc):
    """The inventory example's patch, through dc."""
    return dc.examples.inventory_patch_pair()[0]


def _start(patch):
    return patch.get_coord("time").min()


def _pieces(dc, kind):
    """The patch whole, split at an epoch in time, or between its zones."""
    patch = _patch(dc)
    time = patch.get_coord("time")
    if kind == "pair":
        return [patch]
    if kind == "epochs":
        middle = time.values[len(time) // 2]
        return [
            patch.select(time=(None, middle - time.step)),
            patch.select(time=(middle, None)),
        ]
    # the zones meet at acquisition distance 100
    return [patch.select(distance=(None, 99)), patch.select(distance=(100, None))]


def _spool(dc, kind, root=None):
    """A spool of the pieces, in memory or (`root` given) a directory."""
    if root is None:
        return dc.spool(_pieces(dc, kind))
    folder = root / kind
    if not folder.exists():
        folder.mkdir(parents=True)
        for num, piece in enumerate(_pieces(dascore, kind)):
            piece.io.write(folder / f"{num}.h5", "DASDAE")
    copy = root / f"{kind}_{dc.__name__}"
    if not copy.exists():
        shutil.copytree(folder, copy)
    return dc.spool(copy).update(progress=None)


def _seen(spool):
    """A spool's length, contents and patches, each read now."""
    return len(spool), spool.get_contents(), list(spool)


def _times(start, *pairs):
    """An (n, 2) array of instants, pairs of seconds after start."""
    ms = np.timedelta64(1, "ms")
    return np.array([[start + round(x * 1000) * ms for x in pair] for pair in pairs])


WINDOWS = {
    "across_epochs": lambda s, t: s.cut(time=_times(t, (2, 6), (0.5, 1))),
    "across_zones": lambda s, t: s.cut(distance=np.array([[50, 150], [0, 10]])),
    "boxes": lambda s, t: s.cut(
        time=_times(t, (1, 6), (2, 3)),
        distance=np.array([[90, 110], [None, None]], dtype=object),
    ),
    "open_end": lambda s, t: s.cut(distance=[[None, 120]]),
    "outside": lambda s, t: s.cut(distance=[[1000, 2000]]),
    "between_samples": lambda s, t: s.cut(distance=[[10.2, 10.8]]),
    "tolerance": lambda s, t: s.cut(time=_times(t, (2, 6)), tolerance=2),
    "max_shift": lambda s, t: s.cut(time=_times(t, (2, 6)), max_shift=0.1),
    "keep_first": lambda s, t: s.cut(time=_times(t, (2, 6)), conflict="keep_first"),
    "cut_of_cut": lambda s, t: s.cut(time=_times(t, (1, 7))).cut(
        time=_times(t, (2, 3), (4, 6))
    ),
    "chunked": lambda s, t: s.cut(time=_times(t, (1, 7))).chunk(time=2),
    "rejoined": lambda s, t: s.cut(time=_times(t, (1, 3), (3.004, 7))).chunk(
        time=None, conflict="drop"
    ),
    "selected": lambda s, t: s.cut(distance=np.array([[50, 150]])).select(
        time=(None, t + 3 * SEC)
    ),
    "indexed": lambda s, t: s.cut(time=_times(t, (2, 6), (0, 1)))[1],
    "union": lambda s, t: s.cut(time=_times(t, (2, 3))) + s.cut(time=_times(t, (2, 3))),
    "pickled": lambda s, t: pickle.loads(pickle.dumps(s.cut(time=_times(t, (2, 6))))),
    "pickled_slice": lambda s, t: pickle.loads(
        pickle.dumps(s.cut(time=_times(t, (0, 1), (2, 6)))[1:])
    ),
    "no_windows": lambda s, t: s.cut(),
    "not_windows": lambda s, t: s.cut(time=4),
    "not_a_dimension": lambda s, t: s.cut(depth=[[0, 1]]),
    "positional": lambda s, t: s.cut([[1, 2]]),
}


class TestCutWindows:
    """Cuts by (n, 2) windows."""

    @pytest.mark.parametrize("name", sorted(WINDOWS))
    @pytest.mark.parametrize("kind", ["pair", "epochs", "zones"])
    def test_memory(self, kind, name):
        """Patches in memory."""

        def run(dc):
            spool = _spool(dc, kind)
            out = WINDOWS[name](spool, _start(spool[0]))
            return out if isinstance(out, dascore.Patch) else _seen(out)

        both(run)

    @pytest.mark.parametrize("name", sorted(WINDOWS))
    @pytest.mark.parametrize("kind", ["epochs", "zones"])
    def test_directory(self, kind, name, tmp_path_factory):
        """DASDAE files indexed by each library."""
        root = tmp_path_factory.getbasetemp() / "cut_directory"

        def run(dc):
            spool = _spool(dc, kind, root)
            out = WINDOWS[name](spool, _start(spool[0]))
            return out if isinstance(out, dascore.Patch) else _seen(out)

        both(run)

    def test_mixed_dims(self):
        """A patch lacking a dimension is cut on its own."""

        def run(dc):
            patch = _patch(dc)
            flat = patch.select(time=0, samples=True).squeeze("time")
            spool = dc.spool([patch, flat])
            return _seen(spool.cut(distance=np.array([[10, 50]])))

        both(run)

    def test_earlier_source_owns_overlap(self):
        """Where two patches overlap, the earlier one's samples are its own."""

        def run(dc):
            patch = _patch(dc)
            time = patch.get_coord("time")
            late = patch.update_coords(time_min=time.min() + 10 * time.step) + 1
            spool = dc.spool([late, patch])
            return _seen(spool.cut(time=_times(time.min(), (0.5, 3))))

        both(run)

    def test_frame_types(self):
        """An empty cut still states its window column, a nullable integer."""

        def run(dc):
            spool = _spool(dc, "epochs")
            contents = spool.cut(distance=[[1000, 2000]]).get_contents()
            return list(contents.columns), contents["window"].dtype

        both(run)


def _ranges(start, *pairs):
    """An annotation set of lone time ranges, seconds after start."""
    ends = _times(start, *pairs)
    frame = pd.DataFrame({"time_min": ends[:, 0], "time_max": ends[:, 1]})
    return dascore.AnnotationSet(frame, dims=DIMS)


def _features(start):
    """A lone range, and a box over the zones' seam."""
    box = dict(time=list(_times(start, (1, 7))[0]), distance=[80.0, 120.0])
    return _ranges(start, (2, 6)).add_path("box", **box)


def _group(start):
    """Two picks of one event."""
    picks = pd.DataFrame({"time": _times(start, (3, 5))[0], "feature_id": ["ev"] * 2})
    return dascore.AnnotationSet(picks, dims=DIMS)


# dascore's annotation cut of files loads with one data id read alone and
# another read as the member of a plan over it, which then states the
# latter's; daso3's states the one id (reported to the lead, IN-ab)
DATA_ID = "a plan over an annotation cut of files: dascore's member data id"

ANNOTATIONS = {
    "ranges": lambda s, t: s.cut(_ranges(t, (2, 6), (0.5, 1))),
    "features": lambda s, t: s.cut(_features(t)),
    "padded": lambda s, t: s.cut(_features(t), time=("-1s", "1s")),
    "padded_seconds": lambda s, t: s.cut(_features(t), time=(-1, 2)),
    "group": lambda s, t: s.cut(_group(t)),
    "group_padded": lambda s, t: s.cut(_group(t), time=("-1s", "1s")),
    "padded_distance": lambda s, t: s.cut(
        dascore.AnnotationSet(pd.DataFrame({"distance": [100.0]}), dims=DIMS),
        distance=(-5, 5),
    ),
    "tolerance": lambda s, t: s.cut(_ranges(t, (2, 6)), tolerance=2),
    "then_windows": lambda s, t: s.cut(_ranges(t, (1, 7))).cut(time=_times(t, (2, 3))),
    "after_windows": lambda s, t: s.cut(time=_times(t, (0, 7), (2, 3))).cut(
        _ranges(t, (2.5, 6))
    ),
    "chunked": lambda s, t: s.cut(_features(t), time=("-1s", "1s")).chunk(time=None),
    "union": lambda s, t: s.cut(_ranges(t, (2, 3))) + s.cut(_ranges(t, (2, 3))),
    "nothing": lambda s, t: s.cut(_ranges(t, (100, 200))),
    "empty_range": lambda s, t: s.cut(_ranges(t, (2, 2)), time=("-1s", "1s")),
    "single_value": lambda s, t: s.cut(
        dascore.AnnotationSet(pd.DataFrame({"time": [t + 2 * SEC]}), dims=DIMS)
    ),
    "lacking": lambda s, t: s.cut(
        dascore.AnnotationSet(
            pd.DataFrame({"depth": [1.0]}), dims=("depth", "distance", "time")
        )
    ),
    "bad_pad": lambda s, t: s.cut(_ranges(t, (2, 3)), time=("1s", "-1s")),
    "pad_off_the_set": lambda s, t: s.cut(_ranges(t, (2, 3)), depth=(0, 1)),
    "windows_as_pad": lambda s, t: s.cut(_ranges(t, (2, 3)), time=_times(t, (2, 3))),
}


class TestCutAnnotations:
    """Cuts by an annotation set's features."""

    @pytest.mark.parametrize("name", sorted(ANNOTATIONS))
    @pytest.mark.parametrize("kind", ["pair", "epochs", "zones"])
    def test_memory(self, kind, name):
        """Patches in memory."""

        def run(dc):
            spool = _spool(dc, kind)
            return _seen(ANNOTATIONS[name](spool, _start(spool[0])))

        both(run)

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param(x, marks=pytest.mark.xfail(strict=True, reason=DATA_ID))
            if x in ("chunked", "then_windows")
            else x
            for x in sorted(ANNOTATIONS)
        ],
    )
    @pytest.mark.parametrize("kind", ["epochs", "zones"])
    def test_directory(self, kind, name, tmp_path_factory):
        """DASDAE files indexed by each library."""
        root = tmp_path_factory.getbasetemp() / "cut_directory"

        def run(dc):
            spool = _spool(dc, kind, root)
            return _seen(ANNOTATIONS[name](spool, _start(spool[0])))

        both(run)

    def test_reads_no_file(self, tmp_path_factory):
        """Cutting a directory and reading its contents open no file."""
        root = tmp_path_factory.getbasetemp() / "cut_unread"

        def run(dc):
            spool = _spool(dc, "epochs", root)
            start = _start(spool[0])
            files = sorted(spool.get_contents()["source_path"])
            folder = root / f"epochs_{dc.__name__}"
            for path in files:
                (folder / path).rename(folder / f"{path}.aside")
            try:
                cut = spool.cut(_features(start), time=("-1s", "1s"))
                windows = spool.cut(time=_times(start, (2, 6)))
                return cut.get_contents(), windows.get_contents()
            finally:
                for path in files:
                    (folder / f"{path}.aside").rename(folder / path)

        both(run)
