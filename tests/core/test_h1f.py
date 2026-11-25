"""
Boundary tests for the MVP verbs' dascore-suite bugs with daso3 in dascore's
place (H1f): each compares daso3 with dascore at the pin.
"""

import shutil

import pytest
from dascore.config import config_context
from dascore.utils.downloader import fetch

from boundary import both

_TERRA15 = "terra15_das_1_trimmed.hdf5"


def _shown(error: Exception, root) -> tuple[str, str]:
    """An error's class and text, its folder named alike in both libraries."""
    return type(error).__name__, str(error).replace(str(root), "<root>")


@pytest.fixture(scope="module")
def path():
    """The Terra15 example file."""
    return fetch(_TERRA15)


class TestTwoSnaps:
    """Spools reading one file under two snaps do not combine (`hold_decodes`)."""

    @pytest.mark.parametrize(
        "one, other",
        [
            (dict(snap=False), {}),
            ({}, dict(snap=False)),
            (dict(snap=True), {}),
            (dict(snap=["time", "distance"]), dict(snap=True)),
            ({}, dict(snap="time")),
            (dict(snap=False), dict(snap=[])),
            (dict(snap=["time", "time"]), dict(snap="time")),
            ({}, {}),
        ],
    )
    def test_file_and_file(self, path, one, other):
        """Snaps naming other dimensions are refused; spellings of one combine."""
        both(lambda dc: dc.spool(path, **one) + dc.spool(path, **other))

    def test_another_max_shift(self, path):
        """A file opened under another max_shift is decoded another way."""

        def add(dc):
            with config_context(max_shift=0.25):
                shifted = dc.spool(path)
            return shifted + dc.spool(path)

        both(add)

    @pytest.mark.parametrize(
        "view",
        [
            lambda x: x.select(time=(None, None)),
            lambda x: x[0:1],
            lambda x: x + x.__class__([]),
            lambda x: x.select(distance=(10, 20)),
            lambda x: x.sort("time"),
            lambda x: x.chunk(time=None),
        ],
        ids=["no-op select", "slice", "union", "trim", "sort", "chunk"],
    )
    def test_views(self, path, view):
        """A view entering as its rows holds their decodes; a plan holds none."""
        both(lambda dc: view(dc.spool(path, snap=False)) + dc.spool(path))

    @pytest.mark.parametrize("snap", [False, None])
    def test_directory_and_its_file(self, path, tmp_path, snap):
        """A directory's files are read under its index's snap."""

        def add(dc):
            root = tmp_path / dc.__name__ / str(snap)
            root.mkdir(parents=True)
            shutil.copy(path, root / "terra15.hdf5")
            directory = dc.spool(root, snap=snap).update()
            try:
                out = directory + dc.spool(root / "terra15.hdf5")
            except Exception as error:
                return _shown(error, root)
            return [x.get_coord("time") for x in out]

        both(add)
