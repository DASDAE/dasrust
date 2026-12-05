"""
A daso3 patch holding lazy data, against dascore's patches of the same file.

daso3's lazy patch is a numpy patch which reads late: `.data` reads it once,
and the methods that take windows of it or move its axes read nothing. Its
values, ids and history are those of dascore's patch read from the file,
and of dascore's lazy patch where dascore's lazy backend keeps the
operation lazy; reads are counted with `lazy_reads`.
"""

import contextlib
import pickle

import dascore
import numpy as np
import pytest
from dascore._lazy.recipe import Recipe
from dascore.backends import LazyBackend, NumpyBackend
from dascore.utils.identity import operation_context

import daso3
from boundary import assert_same, both, run
from daso3.lazy.array import LazyArray
from proc.signal_cases import build_signal, signal_case
from proc.test_gate import CASES


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    """A DASDAE file of dascore's example patch."""
    out = tmp_path_factory.mktemp("lazy_patch") / "example.h5"
    dascore.write(dascore.get_example_patch(), out, "DASDAE")
    return out


def read(dc, path):
    """The patch of the file: dascore's read, or daso3's lazy over its source."""
    stored = dascore.read(path)[0]
    if dc is dascore:
        return stored
    # Inside an operation the attrs are the array's, as a reader gives them.
    with operation_context():
        return daso3.Patch(
            data=LazyArray(stored._source),
            coords=stored.coords,
            attrs=stored.attrs,
            source=stored._source,
        )


@contextlib.contextmanager
def reads(count):
    """Assert the engine reads `count` stored members inside the block."""
    before = daso3._engine.lazy_reads()
    yield
    assert daso3._engine.lazy_reads() - before == count


def _time(patch, index):
    return patch.get_array("time")[index]


# Methods that read nothing on lazy data, each in a form that keeps a window.
UNREAD = {
    "select": lambda p: p.select(time=(None, _time(p, 100))),
    "select_copy": lambda p: p.select(distance=(10, 20), samples=True, copy=True),
    "unselect": lambda p: p.unselect(distance=(0, 10), samples=True),
    "order": lambda p: p.order(distance=[3, 4, 5], samples=True),
    "isel": lambda p: p.isel(time=slice(5, 50)),
    "sel": lambda p: p.sel(time=slice(_time(p, 5), _time(p, 50))),
    "transpose": lambda p: p.transpose(),
    "T": lambda p: p.T,
    "squeeze": lambda p: p.select(distance=(0, 1), samples=True).squeeze("distance"),
    "append_dims": lambda p: p.append_dims("x"),
    "chain": lambda p: (
        p.select(time=(None, _time(p, 100)))
        .select(distance=(10, 20), samples=True)
        .append_dims("x")
        .transpose()
        .squeeze("x")
    ),
}
# Operations on metadata alone, which carry the lazy data on.
METADATA = {
    "update_attrs": lambda p: p.update_attrs(station="X"),
    "rename_coords": lambda p: p.rename_coords(distance="channel"),
    "set_units": lambda p: p.set_units("m/s"),
    "update_coords": lambda p: p.update_coords(time_min=np.datetime64("2020-01-01")),
    "update": lambda p: p.update(attrs={"station": "Y"}),
}


class TestUnread:
    """Nothing is read before `.data`, and then only the window kept."""

    def test_data_is_the_file_s(self, path):
        """`.data` reads once and is the array dascore read, read-only."""
        with reads(0):
            patch = read(daso3, path)
            assert patch.backend is None and patch.shape == (300, 2000)
            assert patch.dtype == np.float64
        with reads(1):
            data = patch.data
            assert patch.data is data
        assert not data.flags.writeable
        both(read, path)

    def test_repr_reads_nothing(self, path):
        """A lazy patch is described unread, as dascore's lazy patch is, but
        for the operations pending, which only dascore's own lazy array states.
        """
        with reads(0):
            text = repr(read(daso3, path))
        theirs = repr(dascore.spool(path).set_backend("lazy")[0])
        assert text == theirs.replace("; 0 operations pending", "")

    @pytest.mark.parametrize("name", UNREAD)
    def test_methods_read_nothing(self, path, name):
        """Windows, transposes and new or dropped axes compose on the recipe."""
        with reads(0):
            out = UNREAD[name](read(daso3, path))
        assert isinstance(out._data, LazyArray)
        with reads(1):
            out.data
        both(lambda dc: UNREAD[name](read(dc, path)))

    def test_only_the_window_is_read(self, path, monkeypatch):
        """With native readers off, the reader is asked for the window the
        methods kept, once.
        """
        windows = []
        original = dascore.io.core._open_array_reader

        def spy(source, *args, **kwargs):
            windows.append(source.windows)
            return original(source, *args, **kwargs)

        monkeypatch.setattr(dascore.io.core, "_open_array_reader", spy)
        out = UNREAD["chain"](read(daso3, path))
        assert not windows
        with daso3.native_readers(False):
            out.data
        assert windows == [((10, 20), (0, 101))]

    @pytest.mark.parametrize("name", METADATA)
    def test_metadata_operations_read_nothing(self, path, name):
        """The lazy data are carried on, unread."""
        patch = read(daso3, path)
        with reads(0):
            out = METADATA[name](patch)
        assert out._data is patch._data
        both(lambda dc: METADATA[name](read(dc, path)))

    def test_what_dascore_keeps_lazy(self, path):
        """Where dascore's lazy backend defers, its loaded result is daso3's,
        of no backend.
        """
        for name in ("select", "select_copy", "order"):
            lazy = dascore.spool(path).set_backend("lazy")[0]
            expected = run(
                lambda name=name, lazy=lazy: UNREAD[name](lazy).load().set_backend(None)
            )
            with reads(0):
                out = UNREAD[name](read(daso3, path))
            assert_same(expected, run(lambda out=out: out))

    def test_other_operations_read_once(self, path):
        """An operation that computes reads the data once, then holds them."""
        patch = read(daso3, path)
        with reads(1):
            patch.pass_filter(time=(None, 50))
            patch.detrend("time").abs()
        both(lambda dc: read(dc, path).pass_filter(time=(None, 50)))

    def test_registered_kernels_get_arrays(self, path):
        """A kernel registered for an operation is handed the data read."""
        from dascore.core.processor import register_kernel  # noqa: PLC0415
        from dascore.proc.coords import Select  # noqa: PLC0415

        def kernel(processor, data, **plan):
            assert isinstance(data, np.ndarray)
            return Select.kernel(processor, data, **plan)

        register_kernel(Select, "numpy")(kernel)
        try:
            both(lambda dc: UNREAD["select"](read(dc, path)))
        finally:
            del Select._kernels

    def test_read_patches_give_views(self, path):
        """After `.data`, the methods slice what is held."""
        patch = read(daso3, path)
        held = patch.data
        with reads(0):
            out = patch.select(time=(None, _time(patch, 50))).transpose()
            assert np.shares_memory(out.data, held)
            for _ in range(100):
                patch.select(distance=(5, 15), samples=True).data


class TestPatch:
    """load, set_backend, the source and pickling over lazy data."""

    def test_load_reads_once_and_keeps_the_id(self, path):
        """`load` reads and gives the patch in memory, as dascore's lazy one,
        of no backend.
        """
        lazy = dascore.spool(path).set_backend("lazy")[0]
        patch = read(daso3, path)
        with reads(1):
            loaded = patch.load()
        assert loaded.backend is None and loaded.load() is loaded
        assert_same(run(lambda: lazy.load().set_backend(None)), run(lambda: loaded))

    def test_set_backend(self, path):
        """As dascore sets the backend of the patch it read: read, and on
        the backend; none leaves it unread.
        """
        with reads(0):
            patch = read(daso3, path)
            assert patch.set_backend(None) is patch
        with reads(1):
            out = patch.set_backend("numpy")
        both(lambda dc: read(dc, path).set_backend("numpy"))
        assert out.backend == NumpyBackend()

    def test_unregistered_backend_refused(self, path):
        """A name no backend is registered under is refused, reading nothing."""
        with reads(0):
            both(lambda dc: read(dc, path).set_backend("dask"))

    def test_source_narrows_as_dascore_s(self, path):
        """A window's source is dascore's window of the file."""
        both(
            lambda dc: (
                read(dc, path).select(time=(10, 60), samples=True)._source.to_dict()
            )
        )

    @pytest.mark.parametrize("stored", [True, False], ids=["file", "memory"])
    def test_lazy_backend_keeps_it(self, path, stored):
        """
        The lazy backend holds daso3's lazy array as its own, unread, as it
        holds any registered lazy array, reading nothing.
        """
        patch = read(daso3, path)
        if not stored:
            coords = {"x": range(300), "y": range(2000)}
            patch = daso3.Patch(
                data=LazyArray(patch.data), coords=coords, dims=("x", "y")
            )
        with reads(0):
            out = patch.set_backend("lazy")
        assert out._data is patch._data and out.backend == LazyBackend()
        assert np.array_equal(out.data, patch.data)

    @pytest.mark.parametrize("verb", ["rename_coords", "drop_private_coords"])
    def test_metadata_alone_keeps_the_lazy_backend(self, tmp_path, verb):
        """An operation on metadata alone keeps the lazy backend, reading
        nothing, as on dascore's lazy patch.
        """
        patch = dascore.get_example_patch()
        private = patch.update_coords(_private=("time", np.arange(patch.shape[1])))
        dascore.write(private, tmp_path / "private.h5", "DASDAE")
        done = METADATA.get(verb, lambda p: p.drop_private_coords())
        theirs, ours = (
            dc.spool(tmp_path / "private.h5").set_backend("lazy")[0]
            for dc in (dascore, daso3)
        )
        with reads(0):
            out = done(ours)
        expected = done(theirs)
        assert out.backend == expected.backend == LazyBackend()
        assert_same(run(lambda: expected.load()), run(lambda: out.load()))

    @pytest.mark.parametrize("name", ["select", "transpose", "squeeze"])
    def test_methods_refuse_metadata(self, name):
        """A patch method handed metadata refuses it as dascore's does."""
        both(lambda dc: getattr(dc.Patch, name)(dc.get_example_patch().drop_data()))

    def test_pickles_with_its_data(self, path):
        """A pickled lazy patch carries the data it read."""
        back = pickle.loads(pickle.dumps(read(daso3, path)))
        assert_same(run(read, dascore, path), run(lambda: back))

    def test_recipe_becomes_daso3_s_array(self, path):
        """A recipe given to the patch is held as daso3's lazy array, unread."""
        stored = dascore.read(path)[0]
        recipe = Recipe.from_source(stored._source)
        with reads(0):
            patch = daso3.Patch(data=recipe, coords=stored.coords, dims=stored.dims)
        assert isinstance(patch._data, LazyArray)
        assert np.array_equal(patch.data, stored.data)


class TestGate:
    """The processing gate on lazy patches gives what dascore's gives."""

    @pytest.mark.parametrize(("name", "form", "call"), CASES)
    def test_form(self, name, form, call):
        """One form of one gate function, on daso3's patch with lazy data."""
        case = signal_case(1)
        both(lambda dc: call(build_signal(dc, case, lazy=True)))
