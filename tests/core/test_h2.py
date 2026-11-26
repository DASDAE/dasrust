"""
Boundary tests for the scope items Derrick settled (H2): each compares
daso3 with dascore at the pin, through the public names they reach.
"""

import copy
import tempfile
import types
from pathlib import Path

import dascore
import numpy as np
import pytest

import daso3
from boundary import both


def _folder(dc, tmp_path, count=2) -> Path:
    """A new folder of DASDAE files for one call, each patch tagged apart."""
    root = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))
    patch = dascore.get_example_patch()
    for num in range(count):
        patch.update_attrs(tag=f"t{num}").io.write(root / f"{num}.h5", "DASDAE")
    return root


class TestImportPaths:
    """`dc.core.coords` names daso3's coordinates; `dc.core.spool` is a module."""

    def test_coords_module_holds_daso3s_classes(self):
        """The coordinate names daso3 defines are daso3's under `core.coords`."""
        coords = daso3.core.coords
        assert coords.NumericCoord is daso3.NumericCoord
        assert coords.CoordString is daso3.CoordString
        assert coords.CoordSummary is daso3.CoordSummary
        assert coords.get_coord is daso3.get_coord
        assert coords.concat_coords is daso3.concat_coords

    def test_coords_module_forwards_the_rest(self):
        """A name daso3 does not define is dascore's own."""
        assert daso3.core.coords.Grid is dascore.core.coords.Grid
        assert daso3.core.coords.BaseCoord is dascore.core.coords.BaseCoord

    def test_concat_through_the_module(self):
        """`dc.core.coords.concat_coords` joins as dascore's does."""

        def joined(dc):
            first = dc.get_coord(start=0, stop=10, step=1)
            second = dc.get_coord(data=np.array([10, 12, 15]))
            return dc.core.coords.concat_coords(first, second)

        both(joined)

    def test_spool_is_a_module(self):
        """`dc.core.spool` is the module, holding daso3's spool names."""
        module = daso3.core.spool
        assert isinstance(module, types.ModuleType)
        assert module.Spool is daso3.Spool
        assert module.spool is daso3.spool
        assert module.BaseSpool is daso3.BaseSpool


class TestIndexer:
    """`spool.indexer` keeps a directory spool's index, as dascore's does."""

    def test_paths_and_decode(self, tmp_path):
        """It names the directory, the index file and the decode."""

        def stated(dc):
            root = _folder(dc, tmp_path)
            indexer = dc.spool(root, snap=["time"]).indexer
            index = indexer.index_path.relative_to(root)
            return indexer.path == root, str(index), indexer.snap, indexer.max_shift

        both(stated)

    def test_custom_index_path(self, tmp_path):
        """An index kept elsewhere is where the indexer says, and remembered."""

        def stated(dc):
            root = _folder(dc, tmp_path)
            index = root.parent / f"{root.name}.sqlite3"
            first = dc.spool(root, index=index).update(progress=None)
            return first.indexer.index_path == index, dc.spool(
                root
            ).indexer.index_path == index

        both(stated)

    @pytest.mark.parametrize(
        "make",
        [
            lambda dc, root: dc.spool([dascore.get_example_patch()]),
            lambda dc, root: dc.spool(root / "0.h5"),
            lambda dc, root: dc.spool(root).chunk(time=None),
            lambda dc, root: dc.spool(root) + dc.spool(root),
            lambda dc, root: dc.spool(index=dc.spool(root).update().indexer.index_path),
        ],
        ids=["memory", "file", "chunk", "union", "read_only"],
    )
    def test_other_spools_have_none(self, tmp_path, make):
        """Only a directory spool and its views have one."""
        both(lambda dc: make(dc, _folder(dc, tmp_path)).indexer is None)

    def test_views_and_copies_share_it(self, tmp_path):
        """A view, a slice and a copy hand back the one indexer."""

        def shared(dc):
            spool = dc.spool(_folder(dc, tmp_path)).update(progress=None)
            indexer = spool.indexer
            return (
                copy.deepcopy(indexer) is indexer,
                copy.copy(indexer) is indexer,
                spool.select(tag="t0").indexer is indexer,
                spool[1:].indexer is indexer,
            )

        both(shared)

    def test_update_through_it(self, tmp_path):
        """Its update returns it, and the spool then holds the new file."""

        def updated(dc):
            root = _folder(dc, tmp_path)
            spool = dc.spool(root).update(progress=None)
            dascore.get_example_patch().io.write(root / "new.h5", "DASDAE")
            indexer = spool.indexer
            again = indexer.update(progress=None, paths=["new.h5"])
            return again is indexer, len(spool), len(dc.spool(root))

        both(updated)

    def test_ensure_updated(self, tmp_path):
        """The first update runs once."""

        def ensured(dc):
            indexer = dc.spool(_folder(dc, tmp_path)).indexer
            return indexer.ensure_updated(), indexer.ensure_updated()

        both(ensured)

    def test_closed_index_is_rebuilt(self, tmp_path):
        """A closed index file can be removed, and the next spool rebuilds it."""

        def rebuilt(dc):
            root = _folder(dc, tmp_path)
            spool = dc.spool(root).update(progress=None)
            spool.indexer.close()
            spool.indexer.index_path.unlink()
            again = dc.spool(root).update(progress=None)
            out = len(again), again.indexer.index_path.exists()
            again.indexer.close()
            return out

        both(rebuilt)

    def test_closed_index_refuses(self, tmp_path):
        """A spool whose index was closed reads nothing more from it."""
        spool = daso3.spool(_folder(daso3, tmp_path))
        spool.indexer.close()
        with pytest.raises(dascore.exceptions.InvalidIndexError, match="is closed"):
            spool.get_contents()
