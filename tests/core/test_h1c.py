"""
Boundary tests for the rest of the bugs dascore's own suite found with daso3
in its place (H1c): each compares daso3 with dascore at the pin.
"""

import pickle

import fsspec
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
