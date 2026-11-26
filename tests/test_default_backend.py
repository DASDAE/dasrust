"""
The daso3 backend as a daso3 spool's default: every patch a spool hands out
holds a daso3 array, results stay on it without copies, and numpy data
meeting it are taken in.
"""

import pickle
import warnings
from itertools import pairwise

import dascore
import numpy as np
import pytest
from dascore.backends import NumpyBackend, get_backend
from dascore.config import config_context

import daso3
from daso3 import _engine

DASO3 = get_backend("daso3")


@pytest.fixture
def files(tmp_path):
    """A spool of four DASDAE files abutting along time."""
    whole = daso3.get_example_patch("random_das", shape=(6, 400))
    for index, (start, stop) in enumerate(pairwise([0, 100, 200, 300, 400])):
        part = whole.select(time=(start, stop), samples=True)
        part.io.write(tmp_path / f"part_{index}.h5", "dasdae")
    return daso3.spool(tmp_path).update()


@pytest.fixture
def plain(files):
    """A patch built by hand from a numpy array, like the spool's first."""
    first = files[0]
    data = np.array(first.data)
    return daso3.Patch(
        data=data, coords=first.coords, dims=first.dims, attrs=first.attrs
    )


def counted(f):
    """What `f` returns, and the engine's counts it moved."""
    before = _engine.kernel_counts()
    out = f()
    after = _engine.kernel_counts()
    return out, {k: after[k] - before[k] for k in after if after[k] != before[k]}


class TestDefault:
    """A spool's patches are daso3's unless the spool is set otherwise."""

    def test_spool_and_its_patches(self, files):
        """Every patch a file spool hands out holds a daso3 array."""
        assert files.backend == DASO3
        for patch in [files[0], *files, files.chunk(time=None)[0], *files.load()]:
            assert patch.backend == DASO3 and type(patch.data) is daso3.Array

    def test_memory_spool(self, files, plain):
        """A spool of patches hands each back as it was given, as dascore's."""
        spool = daso3.spool([plain, files[0]])
        assert spool.backend is None and spool[0] is plain
        assert spool[1].backend == DASO3
        assert daso3.spool([plain]).set_backend("daso3")[0].backend == DASO3
        # a spool of daso3 patches is on daso3's backend, and equals its source
        held = daso3.spool(list(files))
        assert held.backend == DASO3 and held[0] is held[0] and held == files

    def test_another_backend_compares_unequal(self, files):
        """A spool set to another backend is another spool, as in dascore."""
        assert files != files.set_backend("numpy") and files == files.set_backend(None)

    def test_a_patch_built_by_hand_is_numpys(self, plain):
        """A patch built from a numpy array is of no backend."""
        assert plain.backend is None and type(plain.data) is np.ndarray

    def test_none_opts_out_and_views_keep_it(self, files):
        """None hands patches out as read, and every view keeps it."""
        out = files.set_backend(None)
        views = [
            out,
            out.select(time=(None, None)),
            out[1:],
            pickle.loads(pickle.dumps(out)),
            out + out,
        ]
        for view in views:
            assert view.backend is None, view
            assert view[0].backend is None
        assert files.set_backend("numpy")[0].backend == NumpyBackend()

    def test_views_read_nothing(self, files):
        """Views of unread values compose on the recipe."""
        patch = files[0]
        t0 = patch.get_coord("time").min()
        for take in (
            lambda: patch.select(time=(t0, t0 + np.timedelta64(10, "ms"))),
            lambda: patch.isel(distance=slice(1, 4)),
            lambda: patch.transpose(),
            lambda: patch.select(distance=(1, 3)).transpose().squeeze(),
        ):
            out, counts = counted(take)
            assert counts == {} and out.backend == DASO3
        out = patch.select(distance=(1, 3)).demean("time")
        expected = files.set_backend(None)[0].select(distance=(1, 3)).demean("time")
        _, counts = counted(lambda: np.asarray(out.data))
        assert counts["runs"] == 1 and counts["computed"] == 1
        np.testing.assert_array_equal(out.data, expected.data)

    def test_joins_read_nothing(self, files):
        """Members cut by samples join as the recipes they are."""
        selected = files.select(distance=(1, 4), samples=True)
        (merged,), counts = counted(lambda: list(selected.chunk(time=None)))
        assert counts == {} and merged.backend == DASO3
        expected = files.set_backend(None).select(distance=(1, 4), samples=True)
        np.testing.assert_array_equal(merged.data, expected.chunk(time=None)[0].data)


class TestSticky:
    """Results stay daso3's, without copies."""

    def test_metadata_hands_the_array_on(self, files):
        """A metadata-only operation keeps the very array."""
        patch = files[0]
        for out in (patch.update_attrs(station="x"), patch.rename_coords(time="t")):
            assert out.data is patch.data

    def test_a_bridged_result_is_wrapped(self, files):
        """A bridged result is a daso3 array; a view shares its bytes."""
        patch = files[0].load()
        out = patch.pad(time=(2, 3))
        assert out.backend == DASO3 and type(out.data) is daso3.Array
        view = patch.select(time=(1, 5), samples=True)
        assert np.shares_memory(np.asarray(view.data), np.asarray(patch.data))

    def test_bytes_another_can_write_are_copied(self):
        """A base, or an exported buffer, that can still write is not shared."""
        held = np.arange(12.0)[2:]
        writer = memoryview(held)
        wrapped = daso3.Array(held)
        writer[0] = 999
        assert np.asarray(wrapped)[0] == 2.0
        shared = np.arange(12.0)
        copied = daso3.Array(shared[2:])
        assert not np.shares_memory(np.asarray(copied), shared)


class TestMixing:
    """Numpy data meeting a daso3 patch are taken in."""

    def test_arithmetic(self, files, plain):
        """Numpy patches meet a daso3 patch on numpy views of both."""
        patch = files[0]
        out = patch + plain
        assert out.backend == DASO3 and type(out.data) is daso3.Array
        np.testing.assert_array_equal(out.data, 2 * plain.data)
        assert (plain + patch).backend is None
        assert type((plain + patch).data) is np.ndarray
        # a patch set to numpy meets a numpy view
        out = patch + plain.set_backend("numpy")
        assert out.backend == DASO3
        np.testing.assert_array_equal(out.data, 2 * plain.data)
        assert np.sum(patch, axis=1).backend == DASO3
        # a daso3 array as an operand, and results in a tuple
        with config_context(numpy_fallback="raise"):
            assert type(np.add(patch, patch.data, dtype="float64").data) is daso3.Array
        assert [q.backend for q in np.gradient(patch)] == [DASO3, DASO3]

    def test_the_first_operand_decides(self, files, plain):
        """A reflected operator gives the backend of the operand on the left."""
        patch = files[0]
        theirs = dascore.Patch(plain)
        assert (theirs - patch).backend is None and (theirs + patch).backend is None
        assert (patch - theirs).backend == DASO3 and (1 - patch).backend == DASO3
        np.testing.assert_array_equal((theirs - patch).data, np.zeros(plain.shape))

    def test_numpys_conversions_warn_of_nothing(self, files):
        """Functions and integer ufuncs of numpy convert nothing to warn of."""
        patch = files[0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            whole = patch.new(data=np.asarray(patch.data).astype("int16"))
            for out in (np.sum(patch, axis=0), np.mean(patch), whole + 1):
                assert getattr(out, "backend", DASO3) == DASO3

    def test_operands_of_operations(self, files, plain):
        """Numpy operands of operations are read where they are."""
        patch = files[0]
        out = patch.where(plain > 0, other=plain)
        assert out.backend == DASO3
        np.testing.assert_array_equal(out.data, plain.data)
        template = plain.select(time=(0, 20), samples=True)
        cc = patch.correlate(other=template, lag_dim="time")
        expected = plain.correlate(other=template, lag_dim="time")
        assert cc.backend == DASO3
        np.testing.assert_allclose(cc.data, expected.data)

    def test_merges(self, files, plain):
        """A join takes numpy members in."""
        patch = files[0]
        step = patch.get_coord("time").step
        after = plain.update_coords(time_min=patch.get_coord("time").max() + step)
        merged = daso3.spool([patch, after]).chunk(time=None)
        assert len(merged) == 1 and merged[0].backend == DASO3
        expected = np.concatenate([np.asarray(patch.data), after.data], axis=1)
        np.testing.assert_array_equal(merged[0].data, expected)


FORMATS = [("NETCDF_CF", "out.nc"), ("DASDAE", "out.h5")]


class TestWrites:
    """dascore's writers and conversions are given numpy's arrays."""

    def back(self, path):
        """The one patch a written file reads back as."""
        (patch,) = daso3.spool(path)
        return patch

    def same(self, got, expected):
        """Data, dimensions and coordinates alike."""
        assert got.dims == expected.dims
        np.testing.assert_array_equal(np.asarray(got.data), np.asarray(expected.data))
        for dim in expected.dims:
            np.testing.assert_array_equal(
                got.get_coord(dim).values, expected.get_coord(dim).values
            )

    @pytest.mark.parametrize(("file_format", "name"), FORMATS)
    def test_patch_io_write(self, files, tmp_path, file_format, name):
        """A file spool's patch, written through its io namespace, reads back."""
        patch = files[0]
        assert patch.backend == DASO3
        patch.io.write(tmp_path / name, file_format)
        self.same(self.back(tmp_path / name), patch)

    @pytest.mark.parametrize(("file_format", "name"), FORMATS)
    def test_write(self, files, tmp_path, file_format, name):
        """dc.write of a patch and of a spool of one, on the default backend."""
        merged = files.chunk(time=None)
        daso3.write(merged, tmp_path / name, file_format)
        self.same(self.back(tmp_path / name), merged[0])
        daso3.write(merged[0], tmp_path / f"again_{name}", file_format)
        self.same(self.back(tmp_path / f"again_{name}"), merged[0])

    def test_conversions(self, files):
        """The conversions hold numpy's arrays, through the io namespaces or not."""
        patch = files[0]
        assert type(patch.io.to_xarray().data) is np.ndarray
        assert type(daso3.xarray.patch_to_xarray(patch).data) is np.ndarray
        assert patch.io.to_dataframe().shape == patch.shape
        # a spool's: a block per member, read through the recipe
        (leaf,) = (x for x in files.io.to_xarray().subtree if "data" in x.dataset)
        assert leaf.dataset["data"].chunksizes["time"] == (100,) * 4
