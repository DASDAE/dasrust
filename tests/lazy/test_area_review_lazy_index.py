"""
The lazy arrays and index area review's findings
(`.scratch/review-astra-1/lazy-index.md`, R2a), each a case that failed
before its fix.
"""

import os

import dascore
import fsspec
import numpy as np
import pytest
from dascore.core.coords import Labels
from dascore.core.source import ArraySource
from dascore.exceptions import PatchError
from dascore.lazy.array import LazyArray as DascoreLazyArray
from dascore.lazy.recipe import Recipe

import daso3
from boundary import assert_same, both, run
from daso3.lazy.array import LazyArray


class TestLabelOwnership:
    """Labels are borrowed only where the engine owns them, and else copied
    (docs/design/coordinates.md §5).
    """

    def test_a_coordinate_copies_a_view_of_writable_labels(self):
        """A read-only view of a writable base is copied into the store."""
        base = np.arange(10.0)
        view = base.view()
        view.flags.writeable = False
        coord = daso3.get_coord(runs=[Labels("x", 10)], sources={"x": view})
        base[0] = 42.0
        assert coord.values[0] == 0.0

    def test_a_coordinate_copies_frozen_labels_another_holds(self):
        """Labels another reference holds can be made writable again."""
        labels = np.arange(10.0)
        labels.flags.writeable = False
        coord = daso3.get_coord(runs=[Labels("x", 10)], sources={"x": labels})
        labels.flags.writeable = True
        labels[0] = 5.0
        assert coord.values[0] == 0.0

    def test_a_coordinate_copies_labels_a_daso3_array_borrows(self):
        """A daso3 array's bytes may be a caller's (the counterpart review)."""
        raw = np.array([3.0, 1.0, 2.0])
        labels = daso3.Array(raw).__array__()
        coord = daso3.get_coord(runs=[Labels("x", 3)], sources={"x": labels})
        raw.flags.writeable = True
        raw[0] = 9.0
        assert coord.values[0] == 3.0

    def test_a_lone_object_array_label_is_copied(self):
        """An array among object labels is another's (the counterpart review)."""
        base = np.array([1.0])
        labels = np.empty(1, dtype=object)
        labels[0] = base.reshape(())
        coords = {"x": [0.0], "label": ("x", labels)}
        manager = daso3.get_coord_manager(coords, dims=("x",))
        out = manager.isel(x=0)[0].get_coord("label")
        base[0] = 99.0
        assert out.values == 1.0
        assert base.flags.writeable

    def test_a_coordinates_own_labels_are_borrowed(self):
        """Labels the engine holds are read in place, not copied."""
        coord = daso3.get_coord(data=np.array([3.0, 1.0, 2.0]))
        again = daso3.get_coord(runs=coord.runs, sources=coord.sources)
        assert np.shares_memory(again.values, coord.values)


class TestLazyIndex:
    """The lazy arrays and index area's findings."""

    def test_an_object_coordinate_indexed_to_a_scalar(self):
        """A scalar index of object labels keeps the one label."""
        both(
            lambda dc: dc.get_coord_manager(
                {"x": np.array([1, 3, 2], dtype=object)}
            ).isel(x=0)[0]
        )

    def test_object_labels_riding_an_indexed_dimension(self):
        """Object labels riding a dimension are taken with it."""

        def call(dc, key):
            labels = np.array(["a", 3, None], dtype=object)
            coords = {"time": np.arange(3.0), "label": ("time", labels)}
            return dc.get_coord_manager(coords, dims=("time",)).isel(time=key)[0]

        for key in range(2):
            both(call, key)
        # None stays an object, whose min daso3 refuses with another class
        assert run(call, daso3, 2).value.get_coord("label").values == np.array(None)

    @pytest.mark.parametrize(
        "selector",
        [
            1,
            True,
            np.array([1]),
            np.bytes_(b"1"),
            np.ones(32, dtype=np.int64),
            np.array([b"1"] * 40),
            np.array(["1"] * 40, dtype=object),
            np.array([1] * 40, dtype=object),
        ],
    )
    def test_text_labels_select_only_text(self, selector):
        """A selector that is not text equals no text label."""
        both(lambda dc: dc.get_coord(data=["1", "None", "True"]).select(selector)[0])

    def test_a_union_leaves_out_values_of_other_units(self):
        """Values in units that do not convert to the column's are left out."""

        def call(dc):
            def spool(units):
                patch = dc.get_example_patch()
                return dc.spool([patch.update_attrs(resolution=dc.get_quantity(units))])

            joined = spool("2 m") + spool("2 s")
            return len(joined.select(resolution=(0, 3)))

        assert both(call).value == 1

    def test_a_file_stamped_before_the_epoch_reads(self, tmp_path):
        """A negative modification time is the file's, as os.stat gives it."""
        path = tmp_path / "early.h5"
        patch = dascore.get_example_patch()
        dascore.write(patch, path, "DASDAE")
        os.utime(path, ns=(-(10**9), -(10**9)))
        stat = os.stat(path)
        source = dascore.read(path)[0]._source
        fields = {**source.to_dict(), "dtype": source.dtype}
        fields |= {"mtime_ns": stat.st_mtime_ns, "size_bytes": stat.st_size}
        got = np.asarray(LazyArray(ArraySource(**fields)))
        np.testing.assert_array_equal(got, patch.data)

    def test_an_unchanged_remote_file_reads(self, tmp_path):
        """A URL's stats are its filesystem's: read as it is, as dascore does."""
        path = tmp_path / "example.h5"
        patch = dascore.get_example_patch()
        dascore.write(patch, path, "DASDAE")
        memory = fsspec.filesystem("memory")
        memory.pipe("/r2a/example.h5", path.read_bytes())
        stat = os.stat(path)
        source = dascore.read(path)[0]._source
        fields = {**source.to_dict(), "dtype": source.dtype}
        fields |= {"path": "memory://r2a/example.h5"}
        fields |= {"mtime_ns": stat.st_mtime_ns, "size_bytes": stat.st_size}
        source = ArraySource(**fields)
        try:
            expected = run(
                lambda: np.asarray(DascoreLazyArray(Recipe.from_source(source)))
            )
            assert_same(expected, run(lambda: np.asarray(LazyArray(source))))
        finally:
            memory.rm("/r2a", recursive=True)

    def test_a_file_url_is_measured_as_its_file(self, tmp_path):
        """A `file://` source is refused once its file changed, as a path's
        is (the counterpart review).
        """
        path = tmp_path / "example.h5"
        patch = dascore.get_example_patch()
        dascore.write(patch, path, "DASDAE")
        stat = os.stat(path)
        source = dascore.read(path)[0]._source
        fields = {**source.to_dict(), "dtype": source.dtype, "path": path.as_uri()}
        fields |= {"mtime_ns": stat.st_mtime_ns, "size_bytes": stat.st_size}
        got = np.asarray(LazyArray(ArraySource(**fields)))
        np.testing.assert_array_equal(got, patch.data)
        later = stat.st_mtime_ns + 10**9
        os.utime(path, ns=(later, later))
        with pytest.raises(PatchError, match="changed after the patch was read"):
            np.asarray(LazyArray(ArraySource(**fields)))
