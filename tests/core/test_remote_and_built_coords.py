"""
Boundary tests for the bugs dascore's own suite found with dasrust in its
place (H1b): each compares dasrust with dascore at the pin.
"""

import pickle
from fractions import Fraction

import numpy as np
import pytest
from dascore.extensions import Blank, Grid, Labels
from upath import UPath

import dasrust
from boundary import both


class TestOneElementArrays:
    """A one-element array given for a start, stop or step is its one value."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"shape": 601, "start": np.array([0]), "step": 1},
            {"start": np.array([0.0]), "stop": 10.0, "step": 2.0},
            {"start": 0.0, "stop": np.array([[10.0]]), "step": 2.0},
            {"start": 0.0, "stop": 10.0, "step": np.array([2.0])},
            {"start": np.array([np.float32(0)]), "stop": 10.0, "step": 2.0},
            {"start": np.array([0.0], dtype=object), "stop": 10.0, "step": 2.0},
            {
                "start": np.datetime64("2020-01-01", "ns"),
                "shape": 3,
                "step": np.array([Fraction(1, 10)], dtype=object),
            },
        ],
    )
    def test_unboxed(self, kwargs):
        """Each builds what its value builds, without crashing."""
        both(lambda dc: dc.get_coord(**kwargs))


class TestZarrAppend:
    """dascore's zarr writer extends a stored patch with a dasrust patch."""

    def test_extended_along_time(self, tmp_path):
        """The two halves read back as the one patch, from either library."""

        def extend(dc):
            patch = dc.get_example_patch()
            path = tmp_path / f"{dc.__name__}.zarr"
            dc.write(patch.select(time=(None, 1000), samples=True), path, "zarr")
            dc.write(
                patch.select(time=(1000, None), samples=True),
                path,
                "zarr",
                append="time",
            )
            return dc.read(path)

        assert len(both(extend).value) == 1


class TestPickles:
    """A pickle gives back what was pickled."""

    def test_scalar_patch(self):
        """A patch indexed to a scalar keeps its 0-d coordinates."""

        def round_trip(dc):
            data = np.arange(6.0).reshape(2, 3)
            coords = {"distance": [0, 1], "time": [0.0, 1.0, 2.0]}
            patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
            out = patch.isel(distance=1, time=2)
            return pickle.loads(pickle.dumps(out)).coords

        both(round_trip)


class TestNumericCoordBuilt:
    """`NumericCoord(runs=...)` builds as dascore's model does."""

    LABELS = np.array([1.0, 2.0, 4.5])

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"runs": (LABELS,), "units": "m"},
            {"runs": (LABELS, np.array([7.0, 8.0])), "shape": (9,), "extra": 1},
            {
                "runs": [Grid(origin=0, step_num=1, step_den=1, count=3)],
                "dtype": "int64",
            },
            {
                "runs": (Labels(id="a", count=2, offset=1, stride=1),),
                "sources": {"a": LABELS},
            },
            {"runs": (Blank((2,)),), "step": 0.5},
            {"runs": (LABELS,), "step": 7.0, "dtype": ""},
            {"runs": ()},
            {"runs": np.array([[0, 1], [2, 3]])},
            {"runs": Grid(origin=0, step_num=1, step_den=1, count=3), "dtype": "int64"},
            {"runs": ("not a run",), "dtype": np.float64},
            {"runs": (Grid(origin=0, step_num=1, step_den=1, count=3),)},
            {"runs": (Labels(id="a", count=2, offset=0, stride=1),)},
            {},
        ],
    )
    def test_built(self, kwargs):
        """Each builds, or is refused, as in dascore."""
        both(lambda dc: dc.core.NumericCoord(**kwargs))


class TestRemoteFile:
    """A remote single file is a spool read through dascore."""

    @pytest.fixture
    def remote(self):
        """A DASDAE file and a folder of text on fsspec's memory filesystem."""
        path = UPath("memory://dasrust_h1b/remote/example.h5")
        path.unlink(missing_ok=True)  # another test's
        dasrust.write(dasrust.get_example_patch(), path, "dasdae")
        (UPath("memory://dasrust_h1b/folder") / "file.txt").write_text("x")
        return path

    @pytest.mark.parametrize("named", [UPath, str])
    def test_read(self, remote, named):
        """The spool lists, loads, chunks, joins and pickles its patch."""

        def read(dc):
            spool = dc.spool(named(remote))
            joined = spool.chunk(time=1) + dc.spool([dc.get_example_patch()])
            return spool, spool[0], len(joined), pickle.loads(pickle.dumps(spool))

        both(read)

    def test_update(self, remote):
        """An update scans the file again, which stays named by its URI."""

        def update(dc):
            spool = dc.spool(remote)
            return spool.update(), str(spool.spool_path)

        both(update)

    def test_folder_refused(self, remote):
        """A remote folder of files is no spool."""
        both(lambda dc: dc.spool(UPath("memory://dasrust_h1b/folder")))


class TestDurationBounds:
    """A spool of durations reads bounds as `Patch.select` does."""

    @pytest.mark.parametrize(
        "bounds",
        [
            ("1 seconds", "3 seconds"),
            (np.timedelta64(1, "s"), 3),
            (1.0, 3.0),
        ],
    )
    def test_selected(self, tmp_path, bounds):
        """Text, numbers and durations mixed select the one patch."""

        def select(dc):
            time = np.arange(5) * np.timedelta64(1, "s")
            patch = dc.Patch(data=np.arange(5.0), coords={"time": time}, dims=("time",))
            path = tmp_path / dc.__name__
            path.mkdir(exist_ok=True)
            (path / "p.h5").unlink(missing_ok=True)  # of an earlier run
            patch.io.write(path / "p.h5", "DASDAE")
            spools = (dc.spool([patch]), dc.spool(path).update())
            return [
                (list(x.select(time=bounds)), x.select(time=bounds).get_contents())
                for x in spools
            ]

        both(select)


class TestChunkOptions:
    """chunk refuses an explicit None where dascore's validators refuse it."""

    @pytest.mark.parametrize("option", ["conflict", "on_missing_dim"])
    def test_none_refused(self, option):
        """None is no conflict policy, nor a missing-dimension policy."""
        both(lambda dc: dc.get_example_spool().chunk(time=None, **{option: None}))
