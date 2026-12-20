"""
Boundary tests for the scope items settled in H2: each compares
dasrust with dascore at the pin, through the public names they reach.
"""

import copy
import datetime as dt
import importlib
import shutil
import subprocess
import sys
import tempfile
import types
import warnings
from pathlib import Path

import dascore
import h5py
import numpy as np
import pytest
from dascore.exceptions import PatchConversionError
from dascore.io._index.catalog import PatchCatalog
from dascore.utils.coordmanager import merge_coord_managers
from dascore.utils.downloader import fetch

import dasrust
from boundary import assert_same, both, run


def _folder(dc, tmp_path, count=2) -> Path:
    """A new folder of DASDAE files for one call, each patch tagged apart."""
    root = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))
    patch = dascore.get_example_patch()
    for num in range(count):
        patch.update_attrs(tag=f"t{num}").io.write(root / f"{num}.h5", "DASDAE")
    return root


class TestImportPaths:
    """`dc.core.coords` names dasrust's coordinates; `dc.core.spool` is a module."""

    def test_coords_module_holds_dasrusts_classes(self):
        """The coordinate names dasrust defines are dasrust's under `core.coords`."""
        coords = dasrust.core.coords
        assert coords.NumericCoord is dasrust.NumericCoord
        assert coords.CoordString is dasrust.CoordString
        assert coords.CoordSummary is dasrust.CoordSummary
        assert coords.get_coord is dasrust.get_coord
        assert coords.concat_coords is dasrust.concat_coords

    def test_concat_through_the_module(self):
        """`dc.core.coords.concat_coords` joins as dascore's does."""

        def joined(dc):
            first = dc.get_coord(start=0, stop=10, step=1)
            second = dc.get_coord(data=np.array([10, 12, 15]))
            return dc.core.coords.concat_coords(first, second)

        both(joined)

    def test_spool_is_a_module(self):
        """`dc.core.spool` is the module, holding dasrust's spool names."""
        module = dasrust.core.spool
        assert isinstance(module, types.ModuleType)
        assert module.Spool is dasrust.Spool
        assert module.spool is dasrust.spool
        assert module.BaseSpool is dasrust.BaseSpool is dascore.BaseSpool


class TestIndexer:
    """`spool.indexer` keeps a directory spool's index, as dascore's does."""

    def test_paths_and_decode(self, tmp_path):
        """It names the directory, the index file and the decode."""

        def stated(dc):
            root = _folder(dc, tmp_path)
            indexer = dc.spool(root, snap=["time"]).indexer
            index = indexer.index_path.relative_to(root)
            assert str(index) == f".{dc.__name__}_index.sqlite3"
            return indexer.path == root, indexer.snap, indexer.max_shift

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
        spool = dasrust.spool(_folder(dasrust, tmp_path))
        spool.indexer.close()
        with pytest.raises(dascore.exceptions.InvalidIndexError, match="is closed"):
            spool.get_contents()


def _described(array):
    """What a DataArray states: data, coordinates, attrs, indexes and blocks."""
    coords = {k: np.asarray(v.values) for k, v in array.coords.items()}
    units = {k: v.attrs.get("units") for k, v in array.coords.items()}
    indexes = {k: type(v).__name__ for k, v in array.xindexes.items()}
    chunks = getattr(array.data, "chunks", None)
    return (
        array.dims,
        np.asarray(array.values),
        coords,
        units,
        dict(array.attrs),
        indexes,
        chunks,
    )


def _leaves(tree):
    """Each leaf's path and data variable, described."""
    return {
        node.path: _described(node.dataset["data"])
        for node in tree.subtree
        if "data" in node.dataset
    }


@pytest.fixture(scope="module")
def xarray():
    """The xarray module, skipping without it or dask."""
    pytest.importorskip("dask")
    return pytest.importorskip("xarray")


class TestPatchToXarray:
    """A patch converts to a DataArray and back as dascore's does."""

    @pytest.mark.parametrize("lazy", [False, True, ("time",)])
    def test_converts(self, xarray, lazy):
        """Data, coordinates, CF units, attrs and the lazy indexes agree."""

        def converted(dc):
            patch = dc.get_example_patch().update_attrs(data_units="m/s")
            return _described(patch.io.to_xarray(lazy_coords=lazy))

        both(converted)

    @pytest.mark.parametrize("lazy", [False, True])
    def test_round_trip(self, xarray, lazy):
        """The DataArray converts back to the patch, a lazy grid exactly."""

        def back(dc):
            patch = dc.get_example_patch()
            return dc.xarray.xarray_to_patch(patch.io.to_xarray(lazy_coords=lazy))

        both(back)

    def test_lazy_index_serves_the_coordinate(self, xarray):
        """A lazy index holds the patch's own coordinate."""

        def served(dc):
            patch = dc.get_example_patch()
            return patch.io.to_xarray(lazy_coords=True).xindexes["time"].coordinate

        both(served)

    def test_stacked_dimension_refused(self, xarray):
        """A stacked dimension has no patch dimension to be."""

        def stacked(dc):
            array = dc.get_example_patch().io.to_xarray()
            return dc.xarray.xarray_to_patch(array.stack(both=("distance", "time")))

        both(stacked)

    def test_restated_units_reach_a_lazy_coordinate(self, xarray):
        """Units an array states for a lazily served coordinate are its units."""

        def back(dc):
            array = dc.get_example_patch().io.to_xarray(lazy_coords=True)
            array.coords["distance"].attrs["units"] = "ft"
            return dc.xarray.xarray_to_patch(array).get_coord("distance")

        both(back)

    def test_jittered_labels_snap_to_a_grid(self, xarray):
        """Labels within the snapping allowance of a grid convert to the grid."""

        def back(dc):
            array = dc.get_example_patch().io.to_xarray()
            jitter = np.arange(array.sizes["distance"]) % 2 * 1e-9
            array = array.assign_coords(distance=array.distance.values + jitter)
            return dc.xarray.xarray_to_patch(array).get_coord("distance")

        both(back)

    def test_the_lazy_index_is_dasrusts(self, xarray):
        """A dasrust patch's lazy index, and its namespace, are dasrust's."""
        array = dasrust.get_example_patch().io.to_xarray(lazy_coords=True)
        index = importlib.import_module("dasrust.xarray.index")
        assert type(array.xindexes["time"]) is index.CoordIndex
        assert type(dascore.get_example_patch().io) is dascore.io.PatchIO
        assert type(dascore.get_example_spool("random_das").io) is dascore.io.SpoolIO

    def test_a_conversion_registers_the_accessor(self):
        """Converting a patch is enough for ``.dc`` to be dasrust's accessor."""
        pytest.importorskip("xarray")
        code = (
            "import dasrust; a = dasrust.get_example_patch().io.to_xarray(); "
            "print(type(a.dc).__module__)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "dasrust.xarray.accessor"

    def test_unread_units_warn_the_caller(self, xarray):
        """Units the conversion cannot read warn, as dascore's do."""

        def converted(dc):
            array = dc.get_example_patch().io.to_xarray()
            array.coords["distance"].attrs["units"] = "not_a_unit"
            return dc.xarray.xarray_to_patch(array)

        both(converted)


def _xarray_index(dc):
    """The library's xarray index module, which importing it leaves unloaded."""
    return importlib.import_module(f"{dc.__name__}.xarray.index")


class TestCoordIndex:
    """dasrust's lazy index answers as dascore's over a segmented coordinate."""

    @staticmethod
    def _segmented(dc):
        start, step = np.datetime64("2020-01-01", "ns"), np.timedelta64(1, "ms")
        grid = dc.get_coord(start=start, step=step, shape=(100,))
        return dc.core.coords.concat_coords(grid[:30], grid[50:])

    def _array(self, dc):
        index = _xarray_index(dc)
        coord = self._segmented(dc)
        made = index.CoordIndex.from_coord("x", coord)
        data = np.arange(len(coord))
        return xarray_module().DataArray(
            data, dims=("x",), coords=xarray_module().Coordinates.from_xindex(made)
        )

    def test_segmented_is_servable(self, xarray):
        """A segmented coordinate is served lazily."""
        both(lambda dc: _xarray_index(dc).is_servable(self._segmented(dc)))

    @pytest.mark.parametrize("key", [slice(5, 40), slice(None, None, 3), [1, 40, 7]])
    def test_isel(self, xarray, key):
        """A selection by position keeps the labels, lazily where it can."""

        def picked(dc):
            out = self._array(dc).isel(x=key)
            return _described(out), out.xindexes["x"].coordinate

        both(picked)

    def test_sel(self, xarray):
        """A selection by label answers as Patch.sel does."""

        def picked(dc):
            labels = self._segmented(dc).values
            return _described(self._array(dc).sel(x=slice(labels[3], labels[40])))

        both(picked)

    def test_concat_chains(self, xarray):
        """Abutting pieces concatenate to one lazy coordinate."""

        def joined(dc):
            array = self._array(dc)
            out = xarray_module().concat(
                [array.isel(x=slice(0, 20)), array.isel(x=slice(20, None))], "x"
            )
            return _described(out), out.xindexes["x"].coordinate

        both(joined)

    def test_concat_out_of_order_holds_labels(self, xarray):
        """Pieces out of order concatenate to the labels they hold."""

        def joined(dc):
            array = self._array(dc)
            out = xarray_module().concat(
                [array.isel(x=slice(20, None)), array.isel(x=slice(0, 20))], "x"
            )
            return _described(out), out.xindexes["x"].coordinate

        both(joined)

    def test_concat_with_held_labels(self, xarray):
        """A lazy piece and one of held labels concatenate as dascore's do."""

        def joined(dc):
            array = self._array(dc)
            held = array.isel(x=slice(20, None)).drop_indexes("x").set_xindex("x")
            out = xarray_module().concat([array.isel(x=slice(0, 20)), held], "x")
            return _described(out)

        both(joined)

    def test_concat_of_unjoinable_coordinates(self, xarray):
        """Coordinates no concatenation joins give their labels."""

        def joined(dc):
            index = _xarray_index(dc).CoordIndex
            coord = dc.get_coord(start=0, stop=10, step=1, units="m")
            other = dc.get_coord(start=0.5, stop=5.5, step=1.0, units="s")
            pieces = [index.from_coord("x", coord), index.from_coord("x", other)]
            return index.concat(pieces, "x").coordinate

        both(joined)

    @pytest.mark.parametrize(
        "make",
        [
            lambda dc: dc.get_coord(start=5, step=0, shape=(3,)),
            lambda dc: dc.get_coord(data=np.array([1.0, 2.5, 3.0])),
            lambda dc: dc.get_coord(data=np.array(["a", "b"])),
        ],
        ids=["one label repeated", "labels", "text"],
    )
    def test_unservable(self, xarray, make):
        """A coordinate of one label repeated, of labels or of text is not served."""

        def served(dc):
            index = _xarray_index(dc)
            return index.is_servable(make(dc)), index.CoordIndex.from_coord(
                "x", make(dc)
            )

        both(served)

    @pytest.mark.parametrize(
        "cuts",
        [((0, 21), (20, None)), ((0, 20), (10, 40)), ((40, None), (20, 40), (0, 20))],
        ids=["sharing a label", "overlapping", "three out of order"],
    )
    def test_concat_of_pieces(self, xarray, cuts):
        """Pieces that do not abut in order concatenate to the labels they hold."""

        def joined(dc):
            array = self._array(dc)
            pieces = [array.isel(x=slice(*c)) for c in cuts]
            out = xarray_module().concat(pieces, "x")
            return _described(out), out.xindexes["x"].coordinate

        both(joined)

    @pytest.mark.parametrize("labels", ["descending", "irregular", "text"])
    def test_concat_in_order(self, xarray, labels):
        """Descending, irregular and text pieces in order concatenate as dascore's."""

        def joined(dc):
            values = {
                "descending": np.arange(30.0)[::-1],
                "irregular": np.cumsum(np.linspace(1.0, 2.0, 30)),
                "text": np.array([f"c{i:02d}" for i in range(30)]),
            }[labels]
            array = xarray_module().DataArray(
                np.arange(30), dims=("x",), coords={"x": values}
            )
            array = array.drop_indexes("x").set_xindex(
                "x", _xarray_index(dc).CoordIndex
            )
            out = xarray_module().concat(
                [
                    array.isel(x=slice(0, 10)),
                    array.isel(x=slice(10, 20)),
                    array.isel(x=slice(20, None)),
                ],
                "x",
            )
            return _described(out), out.xindexes["x"].coordinate

        both(joined)

    @pytest.mark.parametrize("dtype", ["float16", "complex64"])
    @pytest.mark.parametrize("ask", ["values", "equals", "sel"])
    def test_labels_dasrust_holds_only(self, xarray, dtype, ask):
        """An index over labels dasrust only holds answers through dascore's twin."""

        def asked(dc):
            labels = np.array([1, 2, 4], dtype=dtype)
            array = xarray_module().DataArray(
                np.arange(3), dims=("x",), coords={"x": labels}
            )
            out = array.drop_indexes("x").set_xindex("x", _xarray_index(dc).CoordIndex)
            if ask == "equals":
                return out.equals(out.copy())
            return np.asarray(out.x.values if ask == "values" else out.sel(x=2).values)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # pandas on float16
            both(asked)

    def test_concat_at_positions(self, xarray):
        """Pieces given positions concatenate to their labels in that order."""

        def joined(dc):
            index, coord = _xarray_index(dc).CoordIndex, self._segmented(dc)
            pieces = [index.from_coord("x", x) for x in (coord[:40], coord[40:])]
            positions = [range(len(coord) - 40, len(coord)), range(len(coord) - 40)]
            return index.concat(pieces, "x", positions=positions).coordinate

        both(joined)

    def test_reverse(self, xarray):
        """Labels map back to the positions of their nearest samples."""

        def positions(dc):
            transform = self._array(dc).xindexes["x"].transform
            labels = self._segmented(dc).values[[3, 40]] + np.timedelta64(400, "us")
            return transform.reverse({"x": labels})

        both(positions)

    @pytest.mark.parametrize(
        "name, units",
        [("distance", None), ("distance", "ft"), ("time", "s"), ("time", "ms")],
    )
    def test_set_xindex(self, xarray, name, units):
        """
        An array's coordinate takes the index, in the units the array states
        for it, which a time takes none of.
        """

        def indexed(dc):
            array = dc.get_example_patch().io.to_xarray()
            if units:
                array.coords[name].attrs["units"] = units
            out = array.drop_indexes(name).set_xindex(
                name, _xarray_index(dc).CoordIndex
            )
            return out.xindexes[name].coordinate

        both(indexed)

    def test_set_xindex_keeps_jittered_labels(self, xarray):
        """An index set on labels near a grid holds them as they are."""

        def indexed(dc):
            values = np.arange(20.0) + np.arange(20) % 2 * 1e-9
            array = xarray_module().DataArray(
                np.arange(20), dims=("x",), coords={"x": values}
            )
            out = array.drop_indexes("x").set_xindex("x", _xarray_index(dc).CoordIndex)
            return out.xindexes["x"].coordinate

        both(indexed)

    @pytest.mark.parametrize("names", [("distance", "time"), ("grid",)])
    def test_set_xindex_refused(self, xarray, names):
        """The index serves one coordinate of one dimension."""

        def indexed(dc):
            array = dc.get_example_patch().io.to_xarray()
            array = array.assign_coords(grid=(array.dims, np.zeros(array.shape)))
            return array.set_xindex(list(names), _xarray_index(dc).CoordIndex)

        both(indexed)

    def test_alignment(self, xarray):
        """Two lazy arrays of the same labels align without reading them."""

        def aligned(dc):
            first, second = self._array(dc), self._array(dc)
            return _described(first + second)

        both(aligned)


def xarray_module():
    """xarray, imported where a test asks for it."""
    return pytest.importorskip("xarray")


class TestSpoolToXarray:
    """A spool converts to a DataTree as dascore's does."""

    @staticmethod
    def _files(dc, tmp_path):
        """A spool of a new folder of the random spool's patches, one a file."""
        root = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))
        for num, patch in enumerate(dascore.get_example_spool("random_das")):
            patch.new(data=patch.data + num).io.write(root / f"{num}.h5", "DASDAE")
        return dc.spool(root).update(progress=None)

    @pytest.mark.parametrize("block", [None, 0, "quarter", "500kB"])
    def test_directory(self, xarray, tmp_path, block):
        """Merged files' segments, names, values, coordinates, attrs and blocks."""

        def tree(dc):
            spool = self._files(dc, tmp_path)
            size = spool[0].data.nbytes // 4 if block == "quarter" else block
            return _leaves(spool.io.to_xarray(block_size=size))

        both(tree)

    @pytest.mark.parametrize("conflict", ["raise", "keep_first"])
    def test_conflict(self, xarray, conflict):
        """A conflict rule reaches the merge of patches whose attrs differ."""

        def tree(dc):
            first = dc.get_example_patch()
            later = first.update_coords(time_min=first.get_coord("time").max())
            spool = dc.spool([first, later.update_attrs(tag="other")])
            return _leaves(spool.io.to_xarray(conflict=conflict))

        both(tree)

    def test_a_selection_states_no_data_id(self, xarray, tmp_path):
        """Segments of a selected spool state no data id, as dascore's."""

        def tree(dc):
            spool = self._files(dc, tmp_path)
            start = spool.get_contents()["time_min"].min()
            selected = spool.select(time=(start + np.timedelta64(1, "s"), None))
            return _leaves(selected.io.to_xarray())

        both(tree)

    def test_negative_block_size_refused(self, xarray):
        """A block size is zero or more bytes."""
        both(lambda dc: dc.get_example_spool("random_das").io.to_xarray(block_size=-1))

    def test_descending_refused(self, xarray):
        """A descending dimension has no tree."""
        patch = dascore.get_example_patch()
        both(lambda dc: dc.spool([patch.flip("time")]).io.to_xarray())

    @pytest.mark.xfail(
        strict=True,
        reason="a merged output of loaded members is one block, where dascore "
        "cuts a block per member (docs/deviations.md)",
    )
    def test_memory(self, xarray):
        """A memory spool's segments, one block per member."""
        both(lambda dc: _leaves(dc.get_example_spool("random_das").io.to_xarray()))

    def test_groups(self, xarray):
        """Groups name the nodes as the spool names them."""

        def grouped(dc):
            patch = dc.get_example_patch()
            spool = dc.spool([patch.update_attrs(tag=x) for x in ("a", "b")])
            tree = spool.io.to_xarray(group="tag")
            return list(tree.children), _leaves(tree)

        both(grouped)

    def test_selection_reads_a_window(self, xarray, tmp_path):
        """A selection of the tree reads what it names."""

        def selected(dc):
            spool = dc.spool(_folder(dc, tmp_path, count=3)).update(progress=None)
            node = next(x for x in spool.io.to_xarray().subtree if "data" in x.dataset)
            data = node.dataset["data"]
            return np.asarray(data.isel(time=slice(3, 11), distance=[0, 4]).values)

        both(selected)

    @pytest.mark.parametrize(
        "select",
        [
            dict(time=(None, np.datetime64("2017-09-18T00:00:04"))),
            dict(distance=(0, 50)),
        ],
    )
    def test_pending_value_selection_refused(self, xarray, select):
        """A value selection cannot size the arrays."""
        both(
            lambda dc: (
                dc.get_example_spool("random_das").select(**select).io.to_xarray()
            )
        )

    def test_samples_selection_converts(self, xarray):
        """A sample selection on dimensions sizes the arrays exactly."""

        def converted(dc):
            spool = dc.get_example_spool("random_das").select(
                time=(2, 100), samples=True
            )
            return _leaves(spool.io.to_xarray())

        both(converted)

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_stepless_rows_refused(self, xarray, dim):
        """A patch of labels stating no step cannot be sized."""

        def stepless(dc):
            patch = dc.get_example_patch()
            values = patch.get_coord(dim).values.copy()
            values[1] = values[1] + (values[2] - values[1]) / 2
            spool = dc.spool([patch.update_coords(**{dim: values})])
            return _leaves(spool.io.to_xarray())

        both(stepless)

    def test_stepless_after_a_stepped_patch_refused(self, xarray):
        """A stepped patch converts until a later one of no step is reached."""

        def stepless(dc):
            patch = dc.get_example_patch()
            hour = np.timedelta64(1, "h")
            values = patch.get_coord("time").values + hour
            values[1] = values[1] + (values[2] - values[1]) / 2
            spool = dc.spool([patch, patch.update_coords(time=values)])
            return _leaves(spool.io.to_xarray())

        both(stepless)

    @pytest.mark.parametrize("chunked", [False, True])
    @pytest.mark.parametrize("stepped_first", [False, True])
    def test_stepless_file_gives_no_warning(
        self, xarray, tmp_path, chunked, stepped_first
    ):
        """A file of labels off its grid is refused without its snap warning."""
        source = fetch("prodml_2.1.h5")
        shutil.copy(source, tmp_path / "b.h5")
        with h5py.File(tmp_path / "b.h5", "r+") as file:
            times = file["Acquisition/Raw[0]/RawDataTime"]
            labels = times[:] + 10**12
            half = len(labels) // 2
            labels[half:] += 41 * (labels[1] - labels[0]) + np.arange(half) % 7 * 3
            times[:] = labels
        if stepped_first:
            shutil.copy(source, tmp_path / "a.h5")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for lib in (dascore, dasrust):
                lib.spool(tmp_path).update(progress=None)

        def refused(dc):
            spool = dc.spool(tmp_path)
            spool = spool.chunk(time=None) if chunked else spool
            return _leaves(spool.io.to_xarray())

        outcome = both(refused)
        assert isinstance(outcome.error, PatchConversionError)
        assert not outcome.warnings

    def test_index_of_another_snap_is_not_asked(self, xarray, tmp_path):
        """A spool converts after another scans its directory without a snap."""
        shutil.copy(fetch("h5_simple_2.h5"), tmp_path)

        def converted(dc):
            spool = dc.spool(tmp_path).update(progress=None)
            spool.get_contents()
            len(dc.spool(tmp_path, snap=False))
            return _leaves(spool.io.to_xarray())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert both(converted).error is None

    def test_changed_file_is_read(self, xarray, tmp_path):
        """A file written again with even labels is judged by them."""
        patch = dascore.get_example_patch(shape=(12, 40))
        uneven = patch.update_coords(distance=np.arange(12.0) ** 2)
        uneven.io.write(tmp_path / "a.h5", "DASDAE")
        spool = dasrust.spool(tmp_path).update(progress=None)
        assert spool.get_contents()["distance_step"].isna().all()
        (tmp_path / "a.h5").unlink()
        patch.io.write(tmp_path / "a.h5", "DASDAE")
        assert spool.io.to_xarray().leaves

    def test_stepless_rider_converts(self, xarray):
        """Labels of no step off a patch's dimensions, one elsewhere, convert."""
        patch = dascore.get_example_patch(shape=(12, 40))
        uneven = np.arange(12.0) ** 2
        later = patch.get_coord("time").values + np.timedelta64(9, "s")
        rider = patch.update_coords(time=later).rename_coords(distance="channel")
        rider = rider.update_coords(distance=("channel", uneven))

        both(lambda dc: _leaves(dc.spool([patch, rider]).io.to_xarray()))

    @pytest.mark.parametrize("how", ["chunk", "concatenate"])
    def test_even_part_of_stepless_converts(self, xarray, how):
        """A selection of even labels from uneven ones converts, joined again."""
        patch = dascore.get_example_patch(shape=(12, 40))
        uneven = np.arange(12.0)
        uneven[8:] += [0.3, 0.9, 1.1, 2.4]
        spool = dasrust.spool([patch.update_coords(distance=uneven)])
        part = spool.select(distance=(0, 8), samples=True)
        tree = getattr(part, how)(time=None).io.to_xarray()
        (leaf,) = (x for x in tree.leaves if x.has_data)
        assert leaf["data"].sizes["distance"] == 8

    def test_tolerance_joins_recorded_labels(self, xarray, tmp_path):
        """Files joined across a gap keep their labels, and convert."""

        def joined(dc):
            root = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))
            patch = dascore.get_example_patch()
            coord = patch.get_coord("distance")
            gap = patch.update_coords(distance_min=coord.max() + 5 * coord.step)
            patch.io.write(root / "a.h5", "DASDAE")
            gap.io.write(root / "b.h5", "DASDAE")
            spool = dc.spool(root).update(progress=None)
            tolerance = dc.get_quantity("10 m")
            return _leaves(spool.io.to_xarray(dim="distance", tolerance=tolerance))

        both(joined)

    def test_riders_left_out(self, xarray):
        """A segment states its dimensions' coordinates only."""

        def tree(dc):
            patch = dc.get_example_patch()
            lat = ("distance", np.linspace(10, 11, patch.shape[0]))
            return _leaves(dc.spool([patch.update_coords(latitude=lat)]).io.to_xarray())

        both(tree)

    def test_string_lazy_index(self, xarray):
        """A string coordinate served lazily spells and selects its labels."""

        def served(dc):
            patch = dc.get_example_patch()
            labels = np.array([f"c{x:03d}" for x in range(patch.shape[0])])
            array = patch.update_coords(distance=labels).io.to_xarray(
                lazy_coords=("distance",)
            )
            index = array.xindexes["distance"]
            picked = array.isel(distance=[3, 1]).sel(distance="c003")
            return list(index.to_pandas_index()), _described(picked)

        both(served)

    def test_empty(self, xarray):
        """An empty spool is an empty tree."""
        both(lambda dc: len(dc.spool([]).io.to_xarray().children))


class TestAccessor:
    """The ``.dc`` accessor runs dasrust's patch methods on dasrust's arrays."""

    @staticmethod
    def _methods(dc, array):
        """The library's own accessor on an array, whichever ``.dc`` names."""
        if dc is dascore:
            return dascore.xarray.accessor._PatchMethods(array)
        return dasrust.xarray.accessor.PatchMethods(array)

    def test_method_round_trips(self, xarray):
        """A method's patch comes back as a DataArray, its lazy index kept."""

        def ran(dc):
            array = dc.get_example_patch().io.to_xarray(lazy_coords=True)
            end = np.datetime64("2017-09-18T00:00:01")
            return _described(self._methods(dc, array).select(time=(None, end)))

        both(ran)

    def test_argument_converts(self, xarray):
        """A DataArray argument converts as the array called on does."""

        def added(dc):
            array = dc.get_example_patch().io.to_xarray(lazy_coords=True)
            return _described(self._methods(dc, array).__add__(array))

        both(added)

    def test_to_patch(self, xarray):
        """The patch an array describes is the library's own."""
        both(
            lambda dc: self._methods(
                dc, dc.get_example_patch().io.to_xarray()
            ).to_patch()
        )

    def test_registered_once(self, xarray):
        """DASRust's accessor names ``.dc``, and registering it again is silent."""
        dasrust.xarray.accessor.register()
        assert xarray.DataArray.dc is dasrust.xarray.accessor.PatchMethods

    @pytest.mark.parametrize("name", ["dims", "T", "not_a_method"])
    def test_attribute(self, xarray, name):
        """A patch's attribute comes back as it is, a patch as a DataArray."""

        def asked(dc):
            array = dc.get_example_patch().io.to_xarray()
            out = getattr(self._methods(dc, array), name)
            return _described(out) if isinstance(out, xarray.DataArray) else out

        both(asked)

    def test_window(self, xarray):
        """A window's reduction comes back as a DataArray."""

        def reduced(dc):
            methods = self._methods(dc, dc.get_example_patch().io.to_xarray())
            return _described(methods.window(time=0.1, step=0.1).mean())

        both(reduced)

    def test_ufunc_reduce(self, xarray):
        """A ufunc method keeps its reduction, which comes back as a DataArray."""

        def reduced(dc):
            methods = self._methods(dc, dc.get_example_patch().io.to_xarray())
            return _described(methods.add.reduce("time"))

        both(reduced)

    @pytest.mark.parametrize("by", ["position", "keyword"])
    def test_arguments_are_the_librarys_patches(self, xarray, by):
        """A DataArray given to a method reaches it as the library's patch."""

        def compared(dc):
            array = dc.get_example_patch().io.to_xarray()
            equals = self._methods(dc, array).equals
            return equals(array) if by == "position" else equals(other=array)

        assert both(compared).value is True

    def test_dir(self, xarray):
        """The accessor lists the patch's public names and its own."""
        both(lambda dc: dir(self._methods(dc, dc.get_example_patch().io.to_xarray())))

    @pytest.mark.parametrize("free", [1, 4_800_000, 10**12])
    def test_memory_guard(self, xarray, monkeypatch, free):
        """A conversion to numpy past the memory free is refused before it runs."""
        dask = pytest.importorskip("dask.array")
        for name in ("dascore", "dasrust"):
            module = importlib.import_module(f"{name}.xarray.accessor")
            monkeypatch.setattr(module, "available_memory", lambda: free)

        def filtered(dc):
            patch = dc.get_example_patch()
            data = dask.from_array(patch.data, chunks=(100, -1))
            array = patch.new(data=data).io.to_xarray()
            return _described(self._methods(dc, array).pass_filter(time=(None, 10)))

        both(filtered)


class TestPydantic:
    """dascore's pydantic API on coordinates and managers, through dascore."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda dc: dc.get_coord(start=0, stop=10, step=1, units="m"),
            lambda dc: dc.get_coord(data=np.array(["a", "b"])),
            lambda dc: dc.get_example_patch().coords,
        ],
        ids=["numeric", "string", "manager"],
    )
    def test_dumps(self, make):
        """A dump is dascore's dump of the same object."""
        both(lambda dc: (make(dc).model_dump(), make(dc).model_dump_json()))

    def test_copy_updates(self):
        """A copy takes its update, and its id is the updated coordinate's."""

        def copied(dc):
            coord = dc.get_coord(start=0, stop=10, step=1, units="m")
            out = coord.model_copy(update={"units": dc.get_quantity("ft")})
            return out, out.data_id, coord.model_copy(deep=True)

        both(copied)

    def test_manager_copy(self):
        """A manager copies as dascore's does."""
        both(lambda dc: dc.get_example_patch().coords.model_copy())

    def test_manager_validates_itself(self):
        """A manager validates as itself, as a pydantic model does."""

        def validated(dc):
            coords = dc.get_example_patch().coords
            return type(coords).model_validate(coords) is coords

        both(validated)

    @pytest.mark.parametrize("name", ["start", "bob"])
    def test_frozen(self, name):
        """Setting a field, or a new one, is refused as dascore refuses it."""

        def assigned(dc):
            setattr(dc.get_coord(start=0, stop=10, step=1), name, 10)

        both(assigned)

    def test_string_summary_states_what_dascore_sets(self):
        """A string coordinate's summary sets the fields dascore's sets."""
        both(
            lambda dc: (
                dc.get_coord(data=np.array(["a", "b"])).to_summary().model_fields_set
            )
        )


class TestObspy:
    """`dc.io.obspy_to_patch` hands back the library's own patch."""

    def test_converts(self):
        """A stream converts to the patch dascore's conversion makes."""
        pytest.importorskip("obspy")
        stream = dascore.get_example_patch().io.to_obspy()
        both(lambda dc: dc.io.obspy_to_patch(stream))


class TestDatetimeEnds:
    """`get_coord` takes `datetime` and `timedelta` ends as numpy's (deviation)."""

    @pytest.mark.parametrize(
        "ends",
        [
            ("2017-09-18T01", "2017-09-18T02", dt.timedelta(minutes=1)),
            (dt.timedelta(0), dt.timedelta(hours=1), dt.timedelta(minutes=1)),
        ],
    )
    def test_as_nanoseconds(self, ends):
        """The grid is the one numpy's nanosecond scalars give in dascore."""
        start, stop, step = (
            dt.datetime.fromisoformat(x) if isinstance(x, str) else x for x in ends
        )
        scalar = {dt.datetime: np.datetime64, dt.timedelta: np.timedelta64}
        expected = run(
            dascore.get_coord,
            **{
                k: scalar[type(v)](v, "ns")
                for k, v in dict(start=start, stop=stop, step=step).items()
            },
        )
        assert_same(expected, run(dasrust.get_coord, start=start, stop=stop, step=step))


# numpy's long double is a float64 on Windows and on ARM Macs.
FLOAT128 = pytest.mark.skipif(not hasattr(np, "float128"), reason="numpy has none")


class TestLogged:
    """The scope items left out, as they stand (docs/deviations.md)."""

    @pytest.mark.parametrize(
        ("labels", "named", "kept", "refused"),
        [
            (
                np.arange(5, dtype="float16"),
                "float16",
                [slice(1, 2), [3, 1]],
                [0, [0], [0, 0], np.array([True, False, False, False, False])],
            ),
            (
                np.array([b"ab"], dtype="V2"),
                r"\|V2",
                [slice(None), slice(None, None, -1)],
                [0, [0], [0, 0], np.array([True])],
            ),
        ],
        ids=["float16", "void"],
    )
    def test_opaque_coordinates_hold_values_only(self, labels, named, kept, refused):
        """A float16 or void coordinate holds its values, id, slices and
        takes of several positions, and compares as dascore's; sorting,
        selecting, and an index or take of one position or a repeated one
        are refused.
        """
        coord = dasrust.get_coord(data=labels)
        assert coord.values.dtype == labels.dtype and len(coord.data_id) == 32
        for key in kept:
            assert coord[key].values.tolist() == labels[key].tolist()
        both(lambda dc: dc.get_coord(data=labels) == dc.get_coord(data=labels))
        calls = [coord.sort, lambda: coord.select((1, 3))]
        for compute in [*calls, *(lambda k=k: coord[k] for k in refused)]:
            with pytest.raises(NotImplementedError, match=f"{named} support values"):
                compute()

    @FLOAT128
    def test_float128_scalars_refused(self):
        """A float128 number is not read."""
        ends = (np.float128(x) for x in (0, 5, 1))
        with pytest.raises(TypeError, match="float128 scalars"):
            dasrust.get_coord(**dict(zip(("start", "stop", "step"), ends, strict=True)))

    @pytest.mark.filterwarnings("ignore:Casting complex values")
    def test_complex_coordinates_hold_values_only(self):
        """A complex coordinate holds its values and id as dascore's does;
        computing with it is refused, where dascore computes.
        """
        labels = np.array([1 + 1j, 2, 3 - 1j, 5])

        def held(dc):
            coord = dc.get_coord(data=labels)
            return coord.values, coord[1:].values, coord[1:].data_id

        both(held)
        theirs, ours = dascore.get_coord(data=labels), dasrust.get_coord(data=labels)
        assert theirs.min() == 1 + 1j and len(theirs.select((1, 2))[0]) == 2
        for compute in (ours.min, ours.sort, lambda: ours.select((1, 2))):
            with pytest.raises(NotImplementedError, match="complex128 support values"):
                compute()

    @pytest.mark.parametrize(
        "labels",
        [
            np.array([0, 1, 2, 4], dtype="float16"),
            pytest.param(np.array([0, 1, 2, 4], dtype="longdouble"), marks=FLOAT128),
        ],
        ids=["float16", "float128"],
    )
    def test_evenly_spaced_pieces_keep_their_labels(self, labels):
        """A piece of evenly spaced labels has no step, where dascore's is a grid."""
        theirs = dascore.get_coord(data=labels)[:3]
        ours = dasrust.get_coord(data=labels)[:3]
        assert theirs.step == labels[1] - labels[0] and ours.step is None
        assert theirs.data_id != ours.data_id

    def test_merge_coord_managers_is_dascores(self):
        """The dascore helper merges dasrust's managers into its own."""
        coords = dasrust.get_example_patch().coords
        merged = merge_coord_managers([coords, coords], dim="time")
        assert type(merged) is dascore.core.CoordManager

    def test_equals_across_libraries(self):
        """A dasrust patch never equals a dascore one; only dascore's equals says so."""
        mine, theirs = dasrust.get_example_patch(), dascore.get_example_patch()
        assert not mine.equals(theirs) and not mine == theirs and not theirs == mine
        assert theirs.equals(mine)

    def test_patch_function_hands_dasrusts_spool_back(self):
        """A patch function hands dasrust's spool back as it is, its member
        keeping the id it was made with.
        """
        patch = dasrust.get_example_patch()

        @dasrust.patch_function()
        def as_spool(patch):
            """Return a spool of a new patch."""
            return dasrust.spool([patch.new(data=patch.data)])

        out = as_spool(patch)
        assert isinstance(out, dasrust.Spool)
        assert out[0].attrs.data_id == patch.new(data=patch.data).attrs.data_id

    def test_patch_catalog_builds_dascores_patches(self, tmp_path):
        """A PatchCatalog over a folder hands out dascore's patches."""
        catalog = PatchCatalog.from_directory(_folder(dasrust, tmp_path))
        patches = list(catalog.update(progress=None))
        catalog.close()
        assert patches and all(type(x) is dascore.Patch for x in patches)
