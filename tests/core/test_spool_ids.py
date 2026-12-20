"""A directory spool's ids are those a read of each file gives, and
dascore's spool's, on every platform and however the directory is spelled.
"""

import os
import shutil
from pathlib import Path

import dascore
import pytest
from dascore.utils.downloader import fetch

import dasrust
from parity import NATIVE_FILES


def _ids(patches):
    """Each patch's origin and data ids, sorted."""
    return sorted((p.attrs.origin_id, p.attrs.data_id) for p in patches)


def _spelled(archive: Path, spelling: str) -> Path | None:
    """The directory as given; through a link to it, where links can be
    made; or through its drive's administrative share, on Windows where the
    machine serves one. None where it cannot be spelled so.
    """
    if spelling == "path":
        return archive
    if spelling == "link":
        link = archive.with_name("link")
        try:
            link.symlink_to(archive, target_is_directory=True)
        except OSError:
            return None
        return link
    drive, rest = os.path.splitdrive(archive)
    if os.name != "nt" or not drive.endswith(":"):
        return None
    shared = Path(rf"\\localhost\{drive[0]}${rest}")
    return shared if shared.is_dir() else None


@pytest.fixture
def archive(tmp_path):
    """A directory holding a copy of each file a kernel reads."""
    path = tmp_path / "archive"
    path.mkdir()
    for name in NATIVE_FILES:
        shutil.copy(fetch(name), path / name)
    return path


class TestSpoolIds:
    """A spool's patches and its rows carry the ids a read gives."""

    @pytest.mark.parametrize("spelling", ["path", "link", "share"])
    def test_ids_are_reads(self, archive, spelling):
        """Each library's spool of the directory, its rows and its patches,
        and each library's read of each file give the same ids.
        """
        root = _spelled(archive, spelling)
        if root is None:
            pytest.skip(f"the directory cannot be reached by a {spelling}")
        files = sorted(p for p in root.iterdir() if not p.name.startswith("."))
        reads = _ids(p for f in files for p in dasrust.read(f))
        assert reads == _ids(p for f in files for p in dascore.read(f))
        ours = dasrust.spool(root).update()
        rows = ours.get_contents()
        assert sorted(zip(rows["origin_id"], rows["data_id"], strict=True)) == reads
        assert _ids(ours) == reads
        assert _ids(dascore.spool(root).update()) == reads
