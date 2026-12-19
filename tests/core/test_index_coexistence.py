"""Each library owns its index and its external index locations."""

import hashlib
import os
import sqlite3
import warnings
from contextlib import closing

import dascore
import pytest

import dasrust


def _stamp(path):
    return hashlib.sha256(path.read_bytes()).digest(), path.stat().st_mtime_ns


@pytest.fixture
def archive(tmp_path):
    """One data file in an unindexed archive."""
    root = tmp_path / "data"
    root.mkdir()
    dascore.write(dascore.get_example_patch(shape=(3, 10)), root / "a.h5", "DASDAE")
    return root


class TestIndependentIndexes:
    """Indexes and maps remain independent in a shared data directory."""

    @pytest.mark.parametrize("first", [dascore, dasrust], ids=lambda lib: lib.__name__)
    def test_coexist(self, archive, first):
        """Both orders build separate files and leave the other's bytes alone."""
        second = dasrust if first is dascore else dascore
        indexes = {
            lib: archive / f".{lib.__name__}_index.sqlite3" for lib in (first, second)
        }
        assert len(first.spool(archive)) == 1
        before = _stamp(indexes[first])
        assert not indexes[second].exists()
        assert len(second.spool(archive)) == 1
        assert _stamp(indexes[first]) == before
        stamps = {lib: _stamp(path) for lib, path in indexes.items()}
        for lib in (first, second, first):
            spool = lib.spool(archive)
            assert len(spool.get_contents()) == 1
            assert spool[0].shape == (3, 10)
            assert not spool.get_unread_sources()
        assert {lib: _stamp(path) for lib, path in indexes.items()} == stamps
        with closing(sqlite3.connect(indexes[dasrust])) as con:
            assert con.execute(
                "SELECT what_is_this, index_version FROM meta_data"
            ).fetchone() == ("dasrust_spool_index", 3)

    @pytest.mark.parametrize("version", [1, 44, 999])
    def test_foreign_versions_and_legacy_are_untouched(self, archive, version):
        """Neither a foreign schema version nor a legacy index needs migration."""
        assert len(dascore.spool(archive)) == 1
        foreign = archive / ".dascore_index.sqlite3"
        with closing(sqlite3.connect(foreign)) as con:
            con.execute("UPDATE meta_data SET index_version = ?", (version,))
            con.commit()
        legacy = archive / ".dascore_index.h5"
        legacy.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(16))
        before = _stamp(foreign), _stamp(legacy)
        with warnings.catch_warnings(record=True) as caught:
            assert len(dasrust.spool(archive).update(progress=None)) == 1
        assert not caught
        assert (archive / ".dasrust_index.sqlite3").exists()
        assert (_stamp(foreign), _stamp(legacy)) == before

    def test_custom_maps(self, archive, tmp_path):
        """Each map remembers its own custom index for the same directory."""
        indexes = {
            lib: tmp_path / f"{lib.__name__}.sqlite3" for lib in (dascore, dasrust)
        }
        with dascore.config_context(directory_index_map_dir=tmp_path / "maps"):
            for lib, path in indexes.items():
                assert len(lib.spool(archive, index=path)) == 1
            stamps = {lib: _stamp(path) for lib, path in indexes.items()}
            for lib, path in indexes.items():
                assert lib.spool(archive).indexer.index_path == path
                assert len(lib.spool(archive)) == 1
            assert {lib: _stamp(path) for lib, path in indexes.items()} == stamps
        assert (tmp_path / "maps" / ".dasrust" / ".dasrust_index_map.sqlite3").exists()

    @pytest.mark.parametrize("spelling", ["plain", "parent", "symlink"])
    def test_map_files_are_not_data(self, archive, tmp_path, spelling):
        """A map inside the archive hides only its own artifacts from scans."""
        maps = archive / "maps"
        maps.mkdir()
        for name in ("a" * 64 + ".json", "_dascore_index_digest.sqlite3"):
            (maps / name).write_text("index artifact")
        (maps / "notes.txt").write_text("unread data")
        configured = maps
        if spelling == "parent":
            configured = maps / ".." / "maps"
        elif spelling == "symlink":
            configured = tmp_path / "map-link"
            configured.symlink_to(maps, target_is_directory=True)
        with dascore.config_context(directory_index_map_dir=configured):
            theirs = dascore.spool(archive)
            assert set(theirs.get_unread_sources()) == set(maps.iterdir())
            spool = dasrust.spool(archive)
            assert len(spool) == 1
            assert spool.get_unread_sources() == [maps / "notes.txt"]

    @pytest.mark.parametrize("contents", [b"", b"not a database"])
    def test_unreadable_map_is_a_miss(self, archive, tmp_path, contents):
        """A missing table or corrupt map cannot stop unrelated directory opens."""
        maps = tmp_path / "maps"
        (maps / ".dasrust").mkdir(parents=True)
        (maps / ".dasrust" / ".dasrust_index_map.sqlite3").write_bytes(contents)
        with dascore.config_context(directory_index_map_dir=maps):
            assert len(dasrust.spool(archive)) == 1

    def test_invalid_explicit_index_is_not_remembered(self, archive, tmp_path):
        """Rejecting a foreign index leaves both it and later default opens safe."""
        assert len(dascore.spool(archive)) == 1
        foreign = archive / ".dascore_index.sqlite3"
        before = _stamp(foreign)
        with dascore.config_context(directory_index_map_dir=tmp_path / "maps"):
            with pytest.raises(
                dascore.exceptions.InvalidIndexError, match="own index path"
            ):
                dasrust.spool(archive, index=foreign)
            spool = dasrust.spool(archive)
            assert len(spool) == 1
            assert spool.indexer.index_path == archive / ".dasrust_index.sqlite3"
        assert _stamp(foreign) == before

    def test_directory_format_uses_own_fallback(self, tmp_path):
        """Directory formats keep independent indexes outside their data tree."""
        root = tmp_path / "data.zarr"
        dascore.write(dascore.get_example_patch(shape=(3, 10)), root, "ZARR")
        with dascore.config_context(directory_index_map_dir=tmp_path / "maps"):
            theirs = dascore.spool(root)
            ours = dasrust.spool(root)
            assert len(theirs) == len(ours) == 1
            path = ours.indexer.index_path
            assert path.parent == tmp_path / "maps" / ".dasrust"
            assert path.name.startswith(".dasrust_index_")
            assert path != theirs.indexer.index_path
            assert dasrust.spool(root).indexer.index_path == path

    def test_read_only_directory_uses_own_fallback(self, archive, tmp_path):
        """An unwritable archive uses stable external indexes in both libraries."""
        archive.chmod(0o555)
        try:
            if os.access(archive, os.W_OK):
                pytest.skip(
                    "Filesystem does not enforce read-only directory permissions"
                )
            with dascore.config_context(directory_index_map_dir=tmp_path / "maps"):
                theirs, ours = dascore.spool(archive), dasrust.spool(archive)
                assert len(theirs) == len(ours) == 1
                path = ours.indexer.index_path
                assert path.parent == tmp_path / "maps" / ".dasrust"
                assert path != theirs.indexer.index_path
                assert dasrust.spool(archive).indexer.index_path == path
        finally:
            archive.chmod(0o755)
