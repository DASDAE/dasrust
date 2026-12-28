"""Spools written in the pickle format, and read again."""

import shutil

import dascore
import numpy as np
import pytest

import dasrust

VERBS = {
    "whole": lambda spool: spool,
    "selected": lambda spool: spool.select(x=(5, 14)),
    "chunked": lambda spool: spool.chunk(x=None),
    "windows": lambda spool: spool.chunk(x=7, overlap=2),
    "empty": lambda spool: spool[:0],
}


def _patches(dc):
    return [
        dc.Patch(np.arange(10.0) + 10 * i, {"x": np.arange(10.0) + 10 * i}, ("x",))
        for i in range(3)
    ]


def _written(dc, spool, path):
    """What a spool gives, written as pickle and read again."""
    dc.write(spool, path, "pickle")
    with dc.config_context(allow_pickle_format=True):
        return [(p.get_array("x").tolist(), p.data.tolist()) for p in dc.read(path)]


class TestPickledSpools:
    """A spool written as pickle reads as dascore's does."""

    @pytest.mark.parametrize("verb", VERBS)
    @pytest.mark.parametrize("files", [False, True])
    def test_as_dascore(self, tmp_path, verb, files):
        """Its patches, their labels and their data come back."""
        found = []
        for dc in (dascore, dasrust):
            spool = dc.spool(_patches(dc))
            if files:
                folder = tmp_path / dc.__name__
                folder.mkdir()
                for i, patch in enumerate(spool):
                    dc.write(patch, folder / f"{i}.h5", "dasdae")
                spool = dc.spool(folder).update()
            name = tmp_path / f"{dc.__name__}.pkl"
            found.append(_written(dc, VERBS[verb](spool), name))
        assert found[0] == found[1]
        assert found[0] or verb == "empty"

    def test_files_that_are_gone(self, tmp_path):
        """The pickle of a folder's spool needs none of its files."""
        folder = tmp_path / "files"
        folder.mkdir()
        dasrust.write(_patches(dasrust)[0], folder / "a.h5", "dasdae")
        path = tmp_path / "a.pkl"
        dasrust.write(dasrust.spool(folder).update(), path, "pickle")
        shutil.rmtree(folder)
        with dasrust.config_context(allow_pickle_format=True):
            assert dasrust.read(path)[0].data.tolist() == list(range(10))
