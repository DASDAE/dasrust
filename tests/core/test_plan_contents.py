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
