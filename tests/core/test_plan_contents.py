"""What a spool's contents state after a snap, a merge, a fill or a cut."""

import tempfile
from pathlib import Path

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both


def _line(dc, x, **along):
    """A patch along x, with other coordinates along it."""
    x = np.asarray(x)
    coords = {"x": x} | {name: ("x", np.asarray(y)) for name, y in along.items()}
    return dc.Patch(np.arange(len(x)) * 1.0, coords=coords, dims=("x",))


def _seen(spool):
    """A spool's contents and its patches."""
    return spool.get_contents(), list(spool)


@pytest.fixture(params=["memory", "directory"])
def spool_of(request, tmp_path):
    """Make a library's spool of patches, held in memory or in files."""

    def spool(dc, patches):
        if request.param == "memory":
            return dc.spool([x.new() for x in patches])
        root = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))
        for k, patch in enumerate(patches):
            dascore.write(patch, root / f"{k}.h5", "DASDAE")
        return dc.spool(root).update(progress=None)

    return spool


RIDERS = {
    "even": np.arange(6) * 2.0,
    "uneven": np.array([0.0, 1, 5, 6, 9, 11]),
    "time": np.datetime64("2024-01-01", "ns") + np.arange(6) * 10**9,
    "word": np.array(list("abcdef")),
}


class TestSnappedRiders:
    """A snap that turns a dimension round turns what lies along it."""

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "x",
        [np.arange(6.0), np.arange(6.0)[::-1], np.array([9, 7.5, 7, 6, 5, 4])],
        ids=["up", "down", "uneven down"],
    )
    def test_contents(self, spool_of, x, reverse):
        """The rows state the riders as the patches hold them."""

        def snapped(dc):
            spool = spool_of(dc, [_line(dascore, x, **RIDERS)])
            views = [spool, spool.select(x=(1, 5), samples=True)]
            views += [spool.select(uneven=(1, 7))]
            return [_seen(v.snap_coords("x", reverse=reverse)) for v in views]

        rows, (patch,) = both(snapped).value[0]
        row = rows.iloc[0]
        for name in ("even", "uneven", "time"):
            coord = patch.get_coord(name)
            assert (row[f"{name}_min"], row[f"{name}_max"]) == (
                coord.min(),
                coord.max(),
            )
        step = 2.0 if (x[0] < x[-1]) != reverse else -2.0
        assert row["even_step"] == step

    def test_selected_afterwards(self, spool_of):
        """A range on a turned rider finds its samples."""

        def selected(dc):
            spool = spool_of(dc, [_line(dascore, np.arange(6.0)[::-1], **RIDERS)])
            return _seen(spool.snap_coords("x").select(even=(2, 7)))

        both(selected)


class TestSnappedIntegers:
    """Whole numbers that a snap puts on a fractional step."""

    def test_selected_afterwards(self, spool_of):
        """The rows state the fractions the patches hold."""

        def selected(dc):
            x = np.array([90, 91, 92, 93, 97, 98, 99, 100], dtype="int8")
            snapped = spool_of(dc, [_line(dascore, x)]).snap_coords("x")
            return _seen(snapped.select(x=(2, None), samples=True))

        rows, (patch,) = both(selected).value
        assert rows["x_min"].tolist() == [patch.get_coord("x").min()]


class TestMergedContents:
    """The contents of merged patches state their coordinates and attrs."""

    @pytest.mark.parametrize("depths", [((0, 1, 2), (5, 6, 7)), ((0, 1, 4), (0, 2, 4))])
    def test_a_dropped_rider(self, spool_of, depths):
        """A rider that differs and is dropped leaves no column."""

        def merged(dc):
            patches = [
                dascore.Patch(
                    np.zeros((2, 3)),
                    coords={
                        "x": np.arange(2.0) + 2 * k,
                        "y": np.arange(3.0),
                        "depth": ("y", np.array(depth, dtype=float)),
                    },
                    dims=("x", "y"),
                )
                for k, depth in enumerate(depths)
            ]
            return spool_of(dc, patches).chunk(x=None, conflict="drop").get_contents()

        assert not [x for x in both(merged).value if x.startswith("depth")]

    def test_a_duration_attr(self, spool_of):
        """A duration that the patches share is stated, and selects."""
        span = np.timedelta64(1500, "ms")

        def merged(dc):
            patches = [
                _line(dascore, np.arange(3.0) + 3 * k).update_attrs(span=span)
                for k in range(2)
            ]
            out = spool_of(dc, patches).chunk(x=None)
            return *_seen(out), len(out.select(span=span))

        rows, _, found = both(merged).value
        assert rows["span"].tolist() == [span] and found == 1

    @pytest.mark.parametrize("plan", ["chunk", "concatenate"])
    @pytest.mark.parametrize("turned", [False, True])
    def test_a_merge_of_a_selected_merge(self, spool_of, plan, turned):
        """A rider that a selection cut is stated after a second merge."""

        def merged(dc):
            x = np.arange(12.0)[::-1] if turned else np.arange(12.0)
            patches = [_line(dascore, q, r=q * 2 - 14) for q in (x[:7], x[7:])]
            spool = getattr(spool_of(dc, patches), plan)(x=None)
            return _seen(spool.select(x=(4, 9)).chunk(x=None))

        rows, _ = both(merged).value
        assert rows[["r_min", "r_max"]].to_numpy().tolist() == [[-6, 4]]


class TestAfterAFill:
    """Coordinates cut after a fill are read where it filled nothing."""

    @pytest.mark.parametrize("gap", [0, 2])
    @pytest.mark.parametrize(
        "cut",
        [
            lambda x: x.cut(x=[[1, 6]]),
            lambda x: x.chunk(x=4),
            lambda x: x.select(x=(1, 6)),
        ],
        ids=["cut", "chunk", "select"],
    )
    def test_load_coords(self, spool_of, cut, gap):
        """A rider is known once read, but where samples were filled."""

        def loaded(dc):
            patches = [
                _line(dascore, np.arange(5.0), depth=[0, 1, 1.5, 3, 4]),
                _line(dascore, np.arange(5.0, 9) + gap, depth=[5, 6, 6.5, 8]),
            ]
            out = cut(spool_of(dc, patches).fill_gaps(x=None)).load_coords()
            return out.unresolved_coords, out.get_contents(), list(out)

        assert both(loaded).value[0] == (("depth",) if gap else ())

    @pytest.mark.parametrize("unit", ["ms", "us", "ns"])
    def test_turned_times(self, spool_of, unit):
        """A snap turns a rider along times that a fill left as they were."""

        def turned(dc):
            x = np.datetime64("2024-01-01", unit) + np.arange(4)
            spool = spool_of(dc, [_line(dascore, x, depth=[7.0, 9, 11, 13])])
            return _seen(spool.fill_gaps(x=None).snap_coords("x", reverse=True))

        rows, (patch,) = both(turned).value
        assert rows["depth_step"].tolist() == [patch.get_coord("depth").step] == [-2]

    @pytest.mark.parametrize("gap", [0, 2])
    @pytest.mark.parametrize("riders", [float, str])
    def test_a_patch_of_one_sample(self, spool_of, riders, gap):
        """One sample counts as held, so the rows state riders as loaded."""

        def filled(dc):
            patches = [
                _line(dascore, np.arange(1.0), depth=np.array([3]).astype(riders)),
                _line(
                    dascore,
                    np.arange(1.0, 5) + gap,
                    depth=np.array([4, 5, 7, 8]).astype(riders),
                ),
            ]
            return _seen(spool_of(dc, patches).fill_gaps(x=None))

        if riders is str and not gap:
            # dascore's rows leave out the text that the patch holds
            rows, (patch,) = filled(dasrust)
        else:
            rows, (patch,) = both(filled).value
        held = "depth" in patch.coords.coord_map
        assert held == ("depth_min" in rows) == (riders is float or not gap)
        if held:
            ends = rows[["depth_min", "depth_max"]].iloc[0].tolist()
            assert ends == [riders(3), riders(8)]


class TestCuts:
    """A cut states and holds the samples in its windows."""

    @pytest.mark.parametrize("window", [(0, 2), (-1, 20)])
    def test_beside_a_hole(self, spool_of, window):
        """Channels before a hole load without those behind it."""
        labels = np.array([0.0, 1, 2, 10, 11, 12])
        # two runs of a step, which plain labels are not
        channel = dascore.get_coord(values=labels, step=1.0)
        assert len(channel.runs) == 2

        def cut(dc):
            patches = [
                dascore.Patch(
                    np.arange(24.0).reshape(6, 4) + 100 * k,
                    coords={"channel": channel, "time": np.arange(4.0) + 4 * k},
                    dims=("channel", "time"),
                )
                for k in range(2)
            ]
            return _seen(spool_of(dc, patches).cut(channel=[window]))

        whole = window[1] > 2
        shapes = [patch.shape for patch in both(cut).value[1]]
        assert shapes == [(3, 8)] * (2 if whole else 1)

    @pytest.mark.parametrize("patches", [1, 2])
    def test_thinned_samples(self, spool_of, patches):
        """A cut of every third sample ends at the samples it holds."""

        def cut(dc):
            parts = [
                _line(dascore, x, flag=x % 3)
                for x in np.split(np.arange(30.0), patches)
            ]
            merged = spool_of(dc, parts).select(flag=(0, 0)).chunk(x=None)
            return _seen(merged.cut(x=[[5, 19]]))

        rows, (patch,) = both(cut).value
        assert patch.get_array("x").tolist() == [6, 9, 12, 15, 18]
        assert rows[["x_min", "x_max"]].values.tolist() == [[6, 18]]


class TestOneSamplePastAnOverlap:
    """The one sample a patch adds past an overlap is kept (float labels)."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("step", [0.35, 3.3, 0.1])
    @pytest.mark.parametrize("start", [3, 3.4])
    def test_kept(self, spool_of, step, dtype, start):
        """The label of the last sample may round to past the recorded one."""

        def merged(dc):
            sets = [
                (offset + np.arange(n)) * step
                for offset, n in ((0, 6), (start, 4 if start == 3 else 3))
            ]
            patches = [_line(dascore, x.astype(dtype)) for x in sets]
            return _seen(spool_of(dc, patches).chunk(x=None))

        assert sum(p.shape[0] for p in both(merged).value[1]) == 7

    def test_copies(self):
        """Copies of labels too coarse for their step are kept once."""
        labels = (1e6 + 0.25 * np.arange(6)).astype("float32")

        def merged(dc):
            first, second = _line(dc, labels), _line(dc, labels)
            spool = dc.spool([first, second.new(data=second.data + 10)])
            assert len(spool) == 2
            return _seen(spool.chunk(x=None))

        (patch,) = both(merged).value[1]
        assert patch.data.tolist() == [0, 1, 2, 3, 4, 5]


class TestIntegersAtTheirLimits:
    """Ranges of labels that end where their integer type does."""

    @pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16"])
    @pytest.mark.parametrize("turned", [1, -1], ids=["up", "down"])
    @pytest.mark.parametrize("top", [True, False])
    def test_selected(self, spool_of, dtype, turned, top):
        """The rows and patches hold the labels of the range."""
        limits = np.iinfo(dtype)
        first = limits.max - 9 if top else limits.min
        labels = np.arange(first, first + 10, dtype=dtype)[::turned]

        def selected(dc):
            spool = spool_of(dc, [_line(dascore, labels)])
            low, high = int(labels.min()), int(labels.max())
            chunked = spool.chunk(x=None)
            return [
                _seen(view)
                for view in (
                    spool.select(x=(low + 3, None)),
                    spool.select(x=(None, high - 2)),
                    chunked.select(x=(0, 4), samples=True),
                    chunked.select(x=(low + 3, None)),
                    chunked.cut(x=[(low + 2, high)]),
                )
            ]

        assert both(selected).value[0][1][0].shape == (7,)

    @pytest.mark.parametrize("shape", [1, 2, 3])
    @pytest.mark.parametrize(
        "start, step",
        [
            (np.uint8(19), -1),
            (np.uint8(255), -5),
            (np.uint8(255), 1),
            (np.int8(-100), 200),
            (np.int64(2**63 - 1), 1),
            (np.uint8(3), np.int64(-1)),
        ],
    )
    def test_a_step_its_type_does_not_hold(self, start, step, shape):
        """Labels keep the type of their start; a grid past it is refused."""

        def got(dc):
            try:
                coord = dc.get_coord(start=start, step=step, shape=(shape,))
            except Exception as error:
                return type(error).__name__
            return coord.dtype, coord.values.tolist(), coord.data_id

        assert got(dasrust) == got(dascore)
