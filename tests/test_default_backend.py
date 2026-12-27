"""
The dasrust backend as a dasrust spool's default: every patch a spool hands out
holds a dasrust array, stating `lazy[dasrust]` until it is loaded, results stay
on it without copies, and numpy data meeting it are taken in.
"""

import pickle
import warnings
from itertools import pairwise

import dascore
import h5py
import numpy as np
import pytest
from dascore.config import config_context
from dascore.extensions import LazyArray as DascoreLazyArray
from dascore.extensions import LazyBackend, NumpyBackend, Recipe, get_backend

import dasrust
from boundary import both
from dasrust import _engine
from dasrust.backend import DasrustBackend

DASRUST = get_backend("dasrust")
LAZY_DASRUST = get_backend("lazy[dasrust]")
NAMES = ["lazy", "lazy[dasrust]", "dasrust", None]


def written(dc, directory):
    """A spool of four DASDAE files abutting along time, read with dc."""
    whole = dc.get_example_patch("random_das", shape=(6, 400))
    directory.mkdir(exist_ok=True)
    for index, (start, stop) in enumerate(pairwise([0, 100, 200, 300, 400])):
        part = whole.select(time=(start, stop), samples=True)
        path = directory / f"part_{index}.h5"
        path.unlink(missing_ok=True)  # of an earlier run
        dc.write(part, path, "dasdae")
    return dc.spool(directory).update()


@pytest.fixture
def files(tmp_path):
    """A spool of four DASDAE files abutting along time."""
    return written(dasrust, tmp_path)


@pytest.fixture
def plain(files):
    """A patch built by hand from a numpy array, like the spool's first."""
    first = files[0]
    data = np.array(first.data)
    return dasrust.Patch(
        data=data, coords=first.coords, dims=first.dims, attrs=first.attrs
    )


def counts():
    """The engine's counts, the lazy arrays' reads among them."""
    return _engine.kernel_counts() | {"reads": _engine.lazy_reads()}


def counted(f):
    """What `f` returns, and the engine's counts it moved."""
    before = counts()
    out = f()
    after = counts()
    return out, {k: after[k] - before[k] for k in after if after[k] != before[k]}


class Fast(DasrustBackend):
    """dasrust's backend under another name."""

    name = "h3_fast"


class TestDefault:
    """A spool's patches are dasrust's unless the spool is set otherwise."""

    def test_spool_and_its_patches(self, files):
        """Every patch a file spool hands out holds a dasrust array."""
        assert files.backend == LAZY_DASRUST
        for patch in [files[0], *files, files.chunk(time=None)[0]]:
            assert patch.backend == LAZY_DASRUST and type(patch.data) is dasrust.Array
        for patch in [files[0].load(), *files.load()]:
            assert patch.backend == DASRUST and type(patch.data) is dasrust.Array

    def test_memory_spool(self, files, plain):
        """A spool of patches hands each back as it was given, as dascore's."""
        spool = dasrust.spool([plain, files[0]])
        assert spool.backend is None and spool[0] is plain
        assert spool[1].backend == LAZY_DASRUST
        assert dasrust.spool([plain]).set_backend("dasrust")[0].backend == DASRUST
        # a spool of dasrust patches is on a file spool's backend, and equals it
        held = dasrust.spool(list(files))
        assert held.backend == LAZY_DASRUST and held[0] is held[0] and held == files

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
            assert counts == {} and out.backend == LAZY_DASRUST
        out = patch.select(distance=(1, 3)).demean("time")
        expected = files.set_backend(None)[0].select(distance=(1, 3)).demean("time")
        _, counts = counted(lambda: np.asarray(out.data))
        assert counts["runs"] == 1 and counts["computed"] == 1
        np.testing.assert_array_equal(out.data, expected.data)

    def test_joins_read_nothing(self, files):
        """Members cut by samples join as the recipes they are."""
        selected = files.select(distance=(1, 4), samples=True)
        (merged,), counts = counted(lambda: list(selected.chunk(time=None)))
        assert counts == {} and merged.backend == LAZY_DASRUST
        expected = files.set_backend(None).select(distance=(1, 4), samples=True)
        np.testing.assert_array_equal(merged.data, expected.chunk(time=None)[0].data)


# Patches of a spool, as each is taken from it.
TAKEN = {
    "unread": lambda spool: spool[0],
    "loaded": lambda spool: spool[0].load(),
    "selected": lambda spool: spool[0].select(distance=(1, 3)),
    "processed": lambda spool: spool[0].select(distance=(1, 3)).demean("time"),
    "merged": lambda spool: spool.chunk(time=None)[0],
    "of no backend": lambda spool: spool.set_backend(None)[0],
    "merged, of no backend": lambda spool: spool.set_backend(None).chunk(time=None)[0],
    "lazy": lambda spool: spool.set_backend("lazy")[0],
    "kept lazy": lambda spool: spool.set_backend(None)[0].set_backend("lazy"),
}


def _of_recipe(dc, stored):
    """A patch of dc built from a recipe of the stored patch's source."""
    data = Recipe.from_source(stored._source)
    return dc.Patch(data=data, coords=stored.coords, attrs=stored.attrs)


def _in_memory(dc, stored):
    """A patch of dc holding the stored patch's values."""
    return dc.Patch(data=stored.data, coords=stored.coords, attrs=stored.attrs)


# Patches built from a recipe or a source, which dascore's holds lazily.
BUILT = {
    "from a recipe": _of_recipe,
    "from a source": lambda dc, stored: dc.Patch(
        data=(dasrust.lazy.LazyArray if dc is dasrust else DascoreLazyArray)(
            stored._source
        ),
        coords=stored.coords,
        attrs=stored.attrs,
    ),
    "given a recipe": lambda dc, stored: _in_memory(dc, stored).new(
        data=Recipe.from_source(stored._source)
    ),
    "of metadata": lambda dc, stored: (
        _in_memory(dc, stored).drop_data().to_patch(Recipe.from_source(stored._source))
    ),
    "set lazy": lambda dc, stored: _of_recipe(dc, stored).set_backend("lazy"),
    "in a spool": lambda dc, stored: dc.spool([_of_recipe(dc, stored)])[0],
}
# Patches read or spooled in memory, as each is taken.
ELSEWHERE = {
    "read": lambda dc, paths: dc.read(paths[0])[0],
    "in memory": lambda dc, paths: dc.spool([dc.read(x)[0] for x in paths])[0],
    "merged in memory": lambda dc, paths: dc.spool(
        [dc.read(x)[0] for x in paths]
    ).chunk(time=None)[0],
}
# Data of other dtypes, made from an example's floats.
DTYPES = {
    "text": lambda data: data.astype(str),
    "float32": lambda data: data.astype(np.float32),
    "int16": lambda data: (data * 1000).astype(np.int16),
    "uint8": lambda data: (data * 255).astype(np.uint8),
    "complex64": lambda data: (data + 1j * data[::-1]).astype(np.complex64),
    "bool": lambda data: data > 0.5,
}
# summarised past 100 values to three places, then in full to five
DISPLAY = {
    "default": {},
    "changed": {"display_float_precision": 5, "display_array_threshold": 1000},
}


class TestDisplay:
    """A patch prints as dascore's patch of the same source prints: the values
    dascore's holds at dascore's display settings, read once, and where it
    holds a lazy array, described unread, as dascore's lazy array is.
    """

    @staticmethod
    def shown(patch, settings):
        """The patch's text, repr, HTML and rich styles at the display settings."""
        with config_context(**settings):
            spans = repr(patch.__rich__().spans)
            return str(patch), repr(patch), patch._repr_html_(), spans

    @pytest.mark.parametrize("settings", DISPLAY.values(), ids=DISPLAY)
    @pytest.mark.parametrize("take", TAKEN.values(), ids=TAKEN)
    def test_numbers(self, tmp_path, take, settings):
        """Numbers, read or not, at the default and at changed settings."""
        both(lambda dc: self.shown(take(written(dc, tmp_path / dc.__name__)), settings))

    @pytest.mark.parametrize("take", ELSEWHERE.values(), ids=ELSEWHERE)
    def test_read_or_in_memory(self, tmp_path, take):
        """A patch read, or of a spool in memory, merged or not."""

        def shown(dc):
            directory = tmp_path / dc.__name__
            written(dc, directory)
            return self.shown(take(dc, sorted(directory.glob("*.h5"))), {})

        both(shown)

    @pytest.mark.parametrize("settings", DISPLAY.values(), ids=DISPLAY)
    @pytest.mark.parametrize("take", ["unread", "of no backend", "lazy"])
    @pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES)
    def test_dtypes(self, tmp_path, dtype, take, settings):
        """Text, integers, complex numbers and bools, read or not."""

        def shown(dc):
            patch = dc.get_example_patch("random_das", shape=(6, 40))
            directory = tmp_path / dc.__name__
            directory.mkdir()
            dc.write(patch.new(data=dtype(patch.data)), directory / "a.h5", "dasdae")
            return self.shown(TAKEN[take](dc.spool(directory).update()), settings)

        both(shown)

    @pytest.mark.parametrize("build", BUILT.values(), ids=BUILT)
    def test_built_lazily(self, tmp_path, build):
        """A patch built from a recipe or a source is described unread, its text
        as dascore's but for the operations pending, which only dascore's own
        lazy array states (so its styles fall at other places).
        """
        path = tmp_path / "a.h5"
        dascore.write(dascore.get_example_patch(), path, "DASDAE")
        stored = dascore.read(path)[0]

        def shown(dc):
            text = self.shown(build(dc, stored), {})[:3]
            return [x.replace("; 0 operations pending", "") for x in text]

        assert "reads" not in counted(lambda: shown(dasrust))[1]
        both(shown)

    def test_printing_reads_once(self, files):
        """The values are read for the first print, then held."""
        for patch in (files[0], files.set_backend(None)[0]):
            assert counted(lambda: str(patch))[1]["reads"] == 1
            assert counted(lambda: (str(patch), patch._repr_html_()))[1] == {}

    def test_data_print_as_numpy(self, tmp_path):
        """A patch's data print as numpy prints dascore's."""
        both(lambda dc: str(written(dc, tmp_path / dc.__name__)[0].data))


class TestLazyDasrust:
    """A spool's patch states lazy[dasrust] until it is loaded, then dasrust."""

    def test_before_and_after_load(self, files):
        """Unread values state lazy[dasrust], made or not; loaded ones dasrust."""
        patch, counts = counted(lambda: files[0])
        assert counts == {} and str(patch.backend) == "lazy[dasrust]"
        np.asarray(patch.data)
        assert patch.backend == LAZY_DASRUST
        loaded = patch.load()
        assert loaded.backend == DASRUST and loaded.attrs.data_id == patch.attrs.data_id
        assert loaded.load() is loaded

    @pytest.mark.parametrize("name", NAMES)
    def test_a_patch_set_to(self, tmp_path, name):
        """An unread patch set to each, as dascore's lazy patch is."""

        def run(dc):
            spool = written(dc, tmp_path / dc.__name__).set_backend("lazy")
            out = spool[0].set_backend(name)
            return str(out.backend), out.load()

        both(run)

    @pytest.mark.parametrize("name", NAMES)
    def test_a_spool_set_to(self, tmp_path, name):
        """A spool set to each hands its patches out as dascore's does."""

        def run(dc):
            spool = written(dc, tmp_path / dc.__name__).set_backend(name)
            return str(spool.backend), str(spool[0].backend), spool[0].load()

        both(run)

    def test_what_each_reads(self, files):
        """Lazy ones read nothing; dasrust's reads the values once."""
        patch = files[0]
        for name in ("lazy", "lazy[dasrust]", None):
            _, counts = counted(lambda: patch.set_backend(name))
            assert counts == {}, name
        assert patch.set_backend("lazy[dasrust]") is patch
        assert type(patch.set_backend("lazy")._data) is dasrust.lazy.LazyArray
        assert patch.set_backend(None).data is patch.data
        loaded, counts = counted(lambda: patch.set_backend("dasrust"))
        assert counts["fills"] == 1 and loaded.backend == DASRUST
        assert counted(lambda: np.asarray(loaded.data))[1] == {}
        for name in ("lazy", "lazy[dasrust]", None):
            _, counts = counted(lambda: files.set_backend(name)[0])
            assert counts == {}, name
        assert files.set_backend("lazy[dasrust]") == files
        assert files.set_backend("lazy").backend == LazyBackend()
        assert type(files.set_backend("lazy")[0].data) is DascoreLazyArray
        out, counts = counted(lambda: files.set_backend("dasrust")[0])
        assert counts["fills"] == 1 and out.backend == DASRUST

    def test_a_backend_made_from_dasrusts(self, files):
        """A backend subclassing dasrust's reads, its lazy one keeps unread."""
        out = files[0].set_backend(Fast())
        assert out.backend == Fast() and counted(lambda: np.asarray(out.data))[1] == {}
        lazy, counts = counted(lambda: files.set_backend("lazy[h3_fast]")[0])
        assert counts == {} and str(lazy.backend) == "lazy[h3_fast]"
        assert lazy.load().backend == Fast()

    def test_dascores_lazy_array_stays_unread(self, tmp_path):
        """A dascore lazy array set to lazy[dasrust] stays dascore's, unread."""
        theirs = written(dascore, tmp_path).set_backend("lazy")[0]
        out = dasrust.Patch(theirs).set_backend("lazy[dasrust]")
        assert type(out._data) is DascoreLazyArray and out.backend == LAZY_DASRUST
        assert theirs.set_backend("lazy[dasrust]").backend == LAZY_DASRUST
        expected = theirs.load().data
        np.testing.assert_array_equal(np.asarray(out.load().data), expected)

    def test_a_chain_set_to_another_lazy_backend_runs(self, files):
        """A chained patch set to "lazy" runs its chain onto numpy, where
        dascore's keeps the steps lazy (docs/deviations.md).
        """
        chained = files[0].abs()
        out, counts = counted(lambda: chained.set_backend("lazy"))
        assert counts["runs"] == 1 and out.backend == NumpyBackend()
        expected = files.set_backend(None)[0].abs().data
        np.testing.assert_array_equal(out.data, expected)

    def test_operations_chain_in_the_engine(self, files):
        """Operations on a lazy[dasrust] patch chain, and load in one run."""
        opted_out = files.set_backend(None)[0]
        for patch in (files[0], opted_out.set_backend("lazy[dasrust]")):
            out, counts = counted(lambda: patch.detrend("time").abs())
            assert counts == {} and out.backend == LAZY_DASRUST
            loaded, counts = counted(out.load)
            assert counts["runs"] == 1 and counts["computed"] == 2
            assert loaded.backend == DASRUST
            expected = opted_out.detrend("time").abs()
            np.testing.assert_allclose(np.asarray(loaded.data), expected.data)

    def test_a_concatenation_stays_unread(self, files):
        """A concatenation's patch reads nothing until loaded, as on dascore's
        lazy[dasrust] spool.
        """
        out, counts = counted(lambda: files.concatenate(time=None)[0])
        assert counts == {} and out.backend == LAZY_DASRUST
        theirs = dascore.spool(files.spool_path).set_backend("lazy[dasrust]")
        expected = theirs.concatenate(time=None)[0]
        assert expected.backend == LAZY_DASRUST
        np.testing.assert_array_equal(out.load().data, expected.load().data)

    @pytest.mark.parametrize("private", ["coordinate", "dimension"])
    def test_private_coordinates_drop_unread(self, tmp_path, private):
        """Private coordinates drop unread, as dascore drops them; a private
        dimension stays.
        """

        def held(dc, name):
            patch = written(dc, tmp_path / name)[0]
            if private == "coordinate":
                return patch.update_coords(_private=("time", np.arange(100)))
            return patch.rename_coords(distance="_distance")

        both(lambda dc: held(dc, dc.__name__).drop_private_coords())
        out, counts = counted(held(dasrust, "counted").drop_private_coords)
        assert counts == {} and out.backend == LAZY_DASRUST
        kept = {"coordinate": "time", "dimension": "_distance"}[private]
        assert "_private" not in out.coords.coord_map and kept in out.dims


class TestSticky:
    """Results stay dasrust's, without copies."""

    def test_metadata_hands_the_array_on(self, files):
        """A metadata-only operation keeps the very array."""
        patch = files[0]
        for out in (patch.update_attrs(station="x"), patch.rename_coords(time="t")):
            assert out.data is patch.data

    def test_a_bridged_result_is_wrapped(self, files):
        """A bridged result is a dasrust array; a view shares its bytes."""
        patch = files[0].load()
        out = patch.pad(time=(2, 3))
        assert out.backend == DASRUST and type(out.data) is dasrust.Array
        view = patch.select(time=(1, 5), samples=True)
        assert np.shares_memory(np.asarray(view.data), np.asarray(patch.data))

    def test_bytes_another_can_write_are_copied(self):
        """A base, or an exported buffer, that can still write is not shared."""
        held = np.arange(12.0)[2:]
        writer = memoryview(held)
        wrapped = dasrust.Array(held)
        writer[0] = 999
        assert np.asarray(wrapped)[0] == 2.0
        shared = np.arange(12.0)
        copied = dasrust.Array(shared[2:])
        assert not np.shares_memory(np.asarray(copied), shared)


class TestMixing:
    """Numpy data meeting a dasrust patch are taken in."""

    def test_arithmetic(self, files, plain):
        """Numpy patches meet a dasrust patch on numpy views of both."""
        patch = files[0]
        out = patch + plain
        assert out.backend == DASRUST and type(out.data) is dasrust.Array
        np.testing.assert_array_equal(out.data, 2 * plain.data)
        assert (plain + patch).backend is None
        assert type((plain + patch).data) is np.ndarray
        # a patch set to numpy meets a numpy view
        out = patch + plain.set_backend("numpy")
        assert out.backend == DASRUST
        np.testing.assert_array_equal(out.data, 2 * plain.data)
        assert np.sum(patch, axis=1).backend == DASRUST
        # a dasrust array as an operand, and results in a tuple
        with config_context(numpy_fallback="raise"):
            assert (
                type(np.add(patch, patch.data, dtype="float64").data) is dasrust.Array
            )
        assert [q.backend for q in np.gradient(patch)] == [DASRUST, DASRUST]

    def test_the_first_operand_decides(self, files, plain):
        """A reflected operator gives the backend of the operand on the left."""
        patch = files[0]
        theirs = dascore.Patch(plain)
        assert (theirs - patch).backend is None and (theirs + patch).backend is None
        assert (patch - theirs).backend == DASRUST and (1 - patch).backend == DASRUST
        np.testing.assert_array_equal((theirs - patch).data, np.zeros(plain.shape))

    def test_numpys_conversions_warn_of_nothing(self, files):
        """Functions and integer ufuncs of numpy convert nothing to warn of."""
        patch = files[0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            whole = patch.new(data=np.asarray(patch.data).astype("int16"))
            for out in (np.sum(patch, axis=0), np.mean(patch), whole + 1):
                assert getattr(out, "backend", DASRUST) == DASRUST

    def test_operands_of_operations(self, files, plain):
        """Numpy operands of operations are read where they are."""
        patch = files[0]
        out = patch.where(plain > 0, other=plain)
        assert out.backend == LAZY_DASRUST
        np.testing.assert_array_equal(out.data, plain.data)
        template = plain.select(time=(0, 20), samples=True)
        cc = patch.correlate(other=template, lag_dim="time")
        expected = plain.correlate(other=template, lag_dim="time")
        assert cc.backend == DASRUST
        np.testing.assert_allclose(cc.data, expected.data)

    def test_merges(self, files, plain):
        """A join takes numpy members in."""
        patch = files[0]
        step = patch.get_coord("time").step
        after = plain.update_coords(time_min=patch.get_coord("time").max() + step)
        merged = dasrust.spool([patch, after]).chunk(time=None)
        assert len(merged) == 1 and merged[0].backend == LAZY_DASRUST
        expected = np.concatenate([np.asarray(patch.data), after.data], axis=1)
        np.testing.assert_array_equal(merged[0].data, expected)


FORMATS = [("NETCDF_CF", "out.nc"), ("DASDAE", "out.h5")]


class TestWrites:
    """dascore's writers and conversions are given numpy's arrays."""

    def back(self, path):
        """The one patch a written file reads back as."""
        (patch,) = dasrust.spool(path)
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
        assert patch.backend == LAZY_DASRUST
        patch.io.write(tmp_path / name, file_format)
        self.same(self.back(tmp_path / name), patch)

    @pytest.mark.parametrize(("file_format", "name"), FORMATS)
    def test_write(self, files, tmp_path, file_format, name):
        """dc.write of a patch and of a spool of one, on the default backend."""
        merged = files.chunk(time=None)
        dasrust.write(merged, tmp_path / name, file_format)
        self.same(self.back(tmp_path / name), merged[0])
        dasrust.write(merged[0], tmp_path / f"again_{name}", file_format)
        self.same(self.back(tmp_path / f"again_{name}"), merged[0])

    def test_conversions(self, files):
        """The conversions hold numpy's arrays, through the io namespaces or not."""
        patch = files[0]
        assert type(patch.io.to_xarray().data) is np.ndarray
        assert type(dasrust.xarray.patch_to_xarray(patch).data) is np.ndarray
        assert patch.io.to_dataframe().shape == patch.shape
        # a spool's: a block per member, read through the recipe
        (leaf,) = (x for x in files.io.to_xarray().subtree if "data" in x.dataset)
        assert leaf.dataset["data"].chunksizes["time"] == (100,) * 4


def unreadable(path):
    """A DASDAE file whose data are a gzip chunk cut through with bytes no
    deflate stream holds, so its metadata read and its data do not.
    """
    dascore.write(dascore.get_example_patch(), path, "DASDAE")
    with h5py.File(path, "a") as h5:
        group = next(iter(h5["waveforms"].values()))
        data, attrs = group["data"][()], dict(group["data"].attrs)
        del group["data"]
        chunks = {"chunks": (100, 500), "compression": "gzip"}
        made = group.create_dataset("data", data=data, **chunks)
        made.attrs.update(attrs)
        chunk = made.id.get_chunk_info(0)
    with open(path, "r+b") as raw:
        raw.seek(chunk.byte_offset + chunk.size // 2)
        raw.write(b"\xff" * 64)
    return path


class TestReadErrors:
    """An error reading a file's data surfaces where its data are first read,
    with dascore's class and message, not where the patch is handed out
    (docs/deviations.md).
    """

    def test_raised_at_first_read(self, tmp_path):
        """At `spool[0]` dascore raises; dasrust hands the patch out, and its
        data, a window's, a computation and a load raise dascore's error.
        """
        path = unreadable(tmp_path / "unreadable.h5")
        with pytest.raises(OSError) as expected:
            dascore.spool(path)[0]
        spool = dasrust.spool(path)
        patch = spool[0]
        # samples inside the cut chunk, the first 100 by 500
        window = spool.select(time=(0, 200), distance=(0, 50), samples=True)[0]
        assert window.shape == (50, 200)
        reads = [
            lambda: np.asarray(patch.data),
            lambda: np.asarray(window.data),
            lambda: patch.detrend("time").data.sum(),
            spool.load,
        ]
        for read in reads:
            with pytest.raises(OSError) as raised:
                read()
            assert str(raised.value) == str(expected.value)
