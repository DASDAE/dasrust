"""
Boundary tests for the rest of the bugs dascore's own suite found with dasrust
in its place (H1c): each compares dasrust with dascore at the pin.
"""

import pickle

import dascore
import fsspec
import h5py
import numpy as np
import pytest
import upath
from fsspec.implementations.memory import MemoryFileSystem
from upath import UPath
from upath.implementations.memory import MemoryPath

import dasrust
from boundary import both


class _TokenMemory(MemoryFileSystem):
    """A memory filesystem that needs a token, as an object store might."""

    protocol = ("dasrusttoken",)

    def __init__(self, *args, token=None, **kwargs):
        if token != "secret":
            raise PermissionError("no token")
        super().__init__(*args, **kwargs)


class TestRemoteOptions:
    """A remote file's spool keeps the storage options of the path given."""

    @pytest.fixture
    def remote(self):
        """A DASDAE file on a filesystem that needs a token."""
        fsspec.register_implementation("dasrusttoken", _TokenMemory, clobber=True)
        upath.registry.register_implementation("dasrusttoken", MemoryPath, clobber=True)
        path = UPath("dasrusttoken://dasrust_h1c/example.h5", token="secret")
        dasrust.write(dasrust.get_example_patch(), path, "dasdae")
        return path

    def test_pickled_and_updated(self, remote):
        """Pickles, views of unions and updates load with the options."""

        def load(dc):
            spool = dc.spool(remote)
            joined = (spool + dc.spool([dc.get_example_patch()])).select()
            out = [pickle.loads(pickle.dumps(x)) for x in (spool, joined)]
            out.append(spool.update())
            return [[p.data.shape for p in x] for x in out], spool.spool_path

        both(load)


class TestDurationSelections:
    """A spool of durations selects reversed and empty ranges as dascore does."""

    @pytest.fixture
    def spools(self, tmp_path):
        """A memory and a directory spool of one duration patch, by library."""

        def make(dc):
            time = np.arange(5) * np.timedelta64(1, "s")
            patches = [
                dc.Patch(data=np.arange(5.0), coords={"time": time}, dims=("time",)),
                dc.Patch(
                    data=np.arange(2.0), coords={"time": time[1:3]}, dims=("time",)
                ),
            ]
            path = tmp_path / dc.__name__
            path.mkdir(exist_ok=True)
            for i, patch in enumerate(patches):
                file = path / f"p{i}.h5"
                file.unlink(missing_ok=True)  # of an earlier run
                patch.io.write(file, "DASDAE")
            return dc.spool(patches), dc.spool(path).update()

        return make

    @pytest.mark.parametrize(
        "bounds",
        [
            ("3 seconds", "1 seconds"),
            (np.timedelta64(3, "s"), np.timedelta64(1, "s")),
            (np.timedelta64(3, "s"), 1),
        ],
    )
    def test_reversed(self, spools, bounds):
        """The members spanning both ends, each between them."""

        def select(dc):
            return [list(x.select(time=bounds)) for x in spools(dc)]

        both(select)

    @pytest.mark.parametrize(
        "bounds",
        [("10 seconds", "20 seconds"), (np.timedelta64(10, "s"), 20)],
    )
    def test_empty(self, spools, bounds):
        """A range holding no sample selects no member."""
        both(lambda dc: [len(x.select(time=bounds)) for x in spools(dc)])


T0 = np.datetime64("2020-01-01T00:00:00.000000000")


class TestCoordinateValidation:
    """Coordinates refuse and build what dascore's do."""

    @pytest.mark.parametrize("length", [2.5, "3", True, np.int32(3)])
    def test_change_length(self, length):
        """A length is an integer and never a bool."""
        both(lambda dc: dc.get_coord(start=0, stop=10, step=1).change_length(length))
        both(lambda dc: dc.get_coord(shape=(10,)).change_length(length))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"shape": 1.5},
            {"shape": True},
            {"shape": np.int64(3)},
            {"start": 0, "step": 1, "shape": (-1,)},
            {"start": 0, "step": 1, "shape": -1},
            {"data": np.full(3, "NaT", dtype="datetime64[ns]"), "dtype": "m8[ns]"},
        ],
    )
    def test_built(self, kwargs):
        """Shapes, a grid's count and a blank's dtype."""
        both(lambda dc: dc.get_coord(**kwargs))

    def test_zero_step_clamps(self):
        """Values past a zero-step coordinate's one label take its index."""

        def index(dc):
            coord = dc.get_coord(data=np.array([1.5]), step=0)
            return coord.get_next_index([0.5, 2.5], allow_out_of_bounds=True)

        both(index)

    @pytest.mark.parametrize("unit", ["s", "Y"])
    def test_snap_past_nanoseconds(self, unit):
        """A span nanoseconds cannot hold is refused as a time overflow."""
        labels = np.array(["1700", "1800", "2250"], dtype=f"datetime64[{unit}]")
        both(lambda dc: dc.get_coord(data=labels, snap=False).snap())

    def test_summary_of_generic_time(self):
        """A summary stating no time unit rebuilds in its ends' unit."""

        def rebuild(dc):
            step = np.timedelta64(1, "s")
            summary = dc.core.CoordSummary(min=T0, max=T0 + 9 * step, step=step, len=10)
            return summary.to_coord()

        both(rebuild)


class TestDasdaeTags:
    """DASDAE files name each coordinate's kind, whichever library wrote them."""

    @pytest.fixture
    def written(self, tmp_path):
        """A DASDAE file of a patch with uneven time and text, from each library."""
        out = {}
        for dc in (dascore, dasrust):
            coords = {"distance": [0, 1], "time": [0.0, 1.0, 3.0]}
            patch = dc.Patch(data=np.ones((2, 3)), coords=coords, dims=tuple(coords))
            patch = patch.update_coords(station=("distance", np.array(["a", "b"])))
            out[dc.__name__] = tmp_path / f"{dc.__name__}.h5"
            dc.write(patch, out[dc.__name__], "DASDAE")
        return out

    def test_tags(self, written):
        """Both libraries tag the coordinates dascore's kinds."""
        tags = {}
        for name, path in written.items():
            with h5py.File(path) as h5:
                found = set()
                h5.visititems(lambda _, x: found.add(x.attrs.get("object_type")))
            tags[name] = found
        assert {"NumericCoord", "CoordString"} <= tags["dascore"]
        assert tags["dasrust"] == tags["dascore"]

    @pytest.mark.parametrize("writer", ["dascore", "dasrust"])
    def test_read_both_ways(self, written, writer):
        """Each library reads the file either wrote."""
        both(lambda dc: dc.read(written[writer]))


class TestUpdateClient:
    """An update hands a client's map batches of paths, as dascore does."""

    def test_batches_hold_paths(self, tmp_path):
        """Each batch holds the files as paths."""

        class Client:
            def __init__(self):
                self.batches = []

            def map(self, func, iterable):
                for batch in iterable:
                    self.batches.append(batch)
                    yield func(batch)

        def update(dc):
            path = tmp_path / dc.__name__
            path.mkdir()
            dc.get_example_patch().io.write(path / "p.h5", "DASDAE")
            client = Client()
            dc.spool(path).update(progress=False, client=client)
            return [[type(x).__name__, x.name] for b in client.batches for x in b]

        both(update)


class TestCalendarRelative:
    """Relative offsets in years or months select as each member does."""

    @pytest.mark.parametrize(
        "query",
        [
            {"time": (np.timedelta64(1, "Y"), None)},
            {"lag": (None, np.timedelta64(-13, "M"))},
        ],
    )
    def test_selected(self, query):
        """A year after 2021 is 2022, which an average year passes."""

        def select(dc):
            patches = []
            for start in (0, 3, 6):
                years = np.datetime64("2021", "Y") + np.arange(start, start + 2)
                lags = np.arange(start, start + 3).astype("m8[Y]")
                coords = {"time": years, "lag": lags}
                patches.append(
                    dc.Patch(data=np.zeros((2, 3)), coords=coords, dims=tuple(coords))
                )
            return list(dc.spool(patches).select(**query, relative=True))

        both(select)


class TestRemoteEmptyFile:
    """A remote file of no patches keeps its storage options too."""

    def test_pickled_and_updated(self):
        """Its pickle and update open it with the options."""
        fsspec.register_implementation("dasrusttoken", _TokenMemory, clobber=True)
        upath.registry.register_implementation("dasrusttoken", MemoryPath, clobber=True)
        path = UPath("dasrusttoken://dasrust_h1c/empty.h5", token="secret")
        dascore.write(dascore.spool([]), path, "DASDAE")

        def reopen(dc):
            spool = dc.spool(path)
            out = (pickle.loads(pickle.dumps(spool)), spool.update())
            return [len(x) for x in out], spool.spool_path.storage_options

        both(reopen)
