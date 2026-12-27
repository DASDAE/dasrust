"""
Boundary tests for the default names of patches: a file's name for its own
patches, their content for those a plan makes, and what a DASDAE file written
from a spool holds of them.
"""

import h5py
import numpy as np
import pytest

from boundary import both

T0 = np.datetime64("2024-01-01T00:00:00")
SECOND = np.timedelta64(1, "s")


def _files(dc, folder):
    """The spool of three files of 4 s, the first two abutting."""
    folder.mkdir(parents=True)
    for k, start in enumerate([0, 4, 60]):
        time = T0 + start * SECOND + np.arange(40) * np.timedelta64(100, "ms")
        coords = {"distance": np.arange(6.0), "time": time}
        data = np.arange(240.0).reshape(6, 40) + k
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
        dc.write(patch, folder / f"file_{k}.h5", "DASDAE")
    return dc.spool(folder).update(progress=None)


SPOOLS = {
    "files": lambda dc, spool: spool,
    "in memory": lambda dc, spool: dc.spool(list(spool)),
}
VIEWS = {
    "as given": lambda s: s,
    "selected": lambda s: s.select(distance=(1, 3)),
    "whole": lambda s: s.chunk(time=None),
    "windows": lambda s: s.chunk(time=1),
    "windows of channels": lambda s: s.chunk(distance=2),
    "cut": lambda s: s.cut(time=[(T0 + SECOND, T0 + 6 * SECOND)]),
    "cut channels": lambda s: s.cut(distance=[(1, 3)]),
    "concatenated": lambda s: s.concatenate(time=None),
    "planned, selected": lambda s: s.chunk(time=None).select(distance=(1, 3)),
    "planned twice": lambda s: s.chunk(time=None).chunk(distance=None),
    "planned and not": lambda s: s.chunk(time=2) + s,
}


@pytest.mark.parametrize("held", SPOOLS)
@pytest.mark.parametrize("view", VIEWS)
class TestDefaultNames:
    """What patches of spools are named, there and in files."""

    @pytest.fixture
    def spool(self, tmp_path, held, view):
        """The view of the spool of either library, files made at each call."""
        runs = iter(range(9))

        def made(dc):
            files = _files(dc, tmp_path / f"{dc.__name__}{next(runs)}")
            return VIEWS[view](SPOOLS[held](dc, files))

        return made

    def test_names(self, spool):
        """The spool's names and its patches', also once handed on."""

        def names(dc):
            made = spool(dc)
            patches = list(made)
            return (
                list(made.get_patch_names()),
                [p.get_patch_name() for p in patches],
                [p.abs().get_patch_name() for p in patches],
                list(dc.spool(patches).get_patch_names()),
            )

        both(names)

    def test_written(self, spool, tmp_path):
        """Written as one spool, each is a patch of the file."""

        def written(dc):
            made, path = spool(dc), tmp_path / f"{dc.__name__}.h5"
            path.unlink(missing_ok=True)
            dc.write(made, path, "DASDAE")
            with h5py.File(path) as h5:
                groups = sorted(h5["waveforms"])
            assert len(groups) == len(made)
            return groups, [p.data for p in dc.read(path)]

        both(written)
