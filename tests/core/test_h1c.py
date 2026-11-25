"""
Boundary tests for the rest of the bugs dascore's own suite found with daso3
in its place (H1c): each compares daso3 with dascore at the pin.
"""

import pickle

import fsspec
import numpy as np
import pytest
import upath
from fsspec.implementations.memory import MemoryFileSystem
from upath import UPath
from upath.implementations.memory import MemoryPath

import daso3
from boundary import both


class _TokenMemory(MemoryFileSystem):
    """A memory filesystem that needs a token, as an object store might."""

    protocol = ("daso3token",)

    def __init__(self, *args, token=None, **kwargs):
        if token != "secret":
            raise PermissionError("no token")
        super().__init__(*args, **kwargs)


class TestRemoteOptions:
    """A remote file's spool keeps the storage options of the path given."""

    @pytest.fixture
    def remote(self):
        """A DASDAE file on a filesystem that needs a token."""
        fsspec.register_implementation("daso3token", _TokenMemory, clobber=True)
        upath.registry.register_implementation("daso3token", MemoryPath, clobber=True)
        path = UPath("daso3token://daso3_h1c/example.h5", token="secret")
        daso3.write(daso3.get_example_patch(), path, "dasdae")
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
                patch.io.write(path / f"p{i}.h5", "DASDAE")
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
