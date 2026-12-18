"""
The `dasrust` array backend, and backends of dascore's model on dasrust's
spools: what each reads, which kernels run, and which arrays mix.
"""

import warnings
from itertools import pairwise

import dascore
import numpy as np
import pytest
from dascore.config import config_context
from dascore.core.processor import PatchProcessor
from dascore.extensions import LazyBackend, NumpyBackend, get_backend, register_kernel
from dascore.proc.coords import Select
from dascore.proc.detrend import Detrend
from dascore.proc.filter import PassFilter
from dascore.warnings import NumpyFallbackWarning

import dasrust
from boundary import both


def four_files(dc, directory):
    """A spool of four DASDAE files abutting along time, written with dc."""
    whole = dc.get_example_patch("random_das", shape=(6, 400))
    edges = [0, 100, 200, 300, 400]
    directory.mkdir()
    for index, (start, stop) in enumerate(pairwise(edges)):
        part = whole.select(time=(start, stop), samples=True)
        dc.write(part, directory / f"part_{index}.h5", "dasdae")
    return dc.spool(directory).update()


class Wrapped:
    """An array of no array library, which a backend makes of each read."""

    def __init__(self, data):
        self.shape, self.dtype, self.ndim = data.shape, data.dtype, data.ndim
        self._data = data

    def __array__(self, dtype=None, copy=None):
        return self._data

    def __getitem__(self, index):
        return self._data[index]


class Wrapping(NumpyBackend):
    """NumPy's, reading each recipe into a wrapper."""

    def from_recipe(self, recipe):
        """Return the recipe's array, wrapped."""
        return Wrapped(recipe.load())


class Narrowing(NumpyBackend):
    """NumPy's, reading each recipe into fewer bits."""

    def from_recipe(self, recipe):
        """Return the recipe's array as float32."""
        return recipe.load().astype(np.float32)


class Tripling(NumpyBackend):
    """NumPy's arrays, under a name its own kernels are registered for."""

    name = "k1_tripling"


class Whole(PatchProcessor):
    """An operation which states no contract, so reads lazy data whole."""

    name = None

    def numpy_kernel(self, data):
        """Return the data doubled."""
        return data * 2


@register_kernel(Whole, "k1_tripling")
def _whole_tripled(self, data):
    return data * 3


class TestTheBackend:
    """`dasrust` is a registered backend whose arrays are dasrust's."""

    def test_registered(self):
        """The name finds the backend, and it makes dasrust arrays."""
        backend = get_backend("dasrust")
        assert str(backend) == "dasrust" and backend.array_type is dasrust.Array
        assert type(backend.from_array(np.ones(3))) is dasrust.Array

    def test_patch_on_it(self):
        """A patch put on it holds a dasrust array of the same values."""
        patch = dasrust.get_example_patch()
        out = patch.set_backend("dasrust")
        assert type(out.data) is dasrust.Array and out.backend == get_backend("dasrust")
        assert out.attrs.data_id == patch.attrs.data_id
        np.testing.assert_array_equal(np.asarray(out.data), patch.data)

    def test_every_operation_of_dascores_has_its_kernel(self):
        """Each of dascore's operations runs a dasrust kernel, converting nothing."""
        kernel = Detrend.kernel_for("dasrust", "dasrust")
        assert kernel is not None and not hasattr(kernel, "_converts")
        patch = dasrust.get_example_patch().set_backend("dasrust")
        with warnings.catch_warnings():
            warnings.simplefilter("error", NumpyFallbackWarning)
            out = patch.detrend("time").taper(time=0.05).mean("distance")
        assert type(out.data) is dasrust.Array

    def test_an_operation_from_elsewhere_falls_back(self):
        """An operation outside dascore converts as the setting says."""
        patch = dasrust.get_example_patch().set_backend("dasrust")
        with pytest.warns(NumpyFallbackWarning, match="has no dasrust"):
            out = Whole()(patch)
        assert type(out.data) is dasrust.Array

    def test_numpy_members_are_taken_in(self):
        """A merge of dasrust data and numpy data takes the numpy members in."""
        patch = dasrust.get_example_patch()
        after = patch.get_coord("time").max() + patch.get_coord("time").step
        later = patch.update_coords(time_min=after)
        spool = dasrust.spool([patch.set_backend("dasrust"), later])
        merged = spool.chunk(time=None)[0]
        assert type(merged.data) is dasrust.Array
        expected = np.concatenate([patch.data, later.data], axis=1)
        np.testing.assert_array_equal(merged.data, expected)

    def test_arithmetic_takes_numpy_in(self):
        """A numpy patch of no backend is taken in by arithmetic, as dascore's is."""
        patch = dasrust.get_example_patch()
        out = patch.set_backend("dasrust") + patch
        assert type(out.data) is dasrust.Array and out.backend.name == "dasrust"

    def test_pipeline(self):
        """A pipeline runs on the backend's arrays as on numpy's, and
        predicts a PatchMeta's metadata as dascore's does.
        """

        def piped(dc, meta):
            pipe = dc.Pipeline().pass_filter(time=(None, 10)).decimate(time=4)
            patch = dc.get_example_patch()
            if meta:
                return pipe(patch.drop_data())
            return pipe(patch.set_backend("dasrust") if dc is dasrust else patch)

        assert type(both(piped, False).value.data) is dasrust.Array
        assert isinstance(both(piped, True).value, dasrust.PatchMeta)


class TestReadBackends:
    """A backend which makes its arrays its own way is handed each read."""

    def test_backend_making_its_own_arrays(self, tmp_path):
        """Each stored window is the backend's to make, as dascore's spool makes it."""

        def read(dc):
            spool = four_files(dc, tmp_path / dc.__name__).set_backend(Wrapping())
            return type(spool[0].data).__name__

        assert both(read).value == "Wrapped"

    @pytest.mark.parametrize("merged", [False, True])
    def test_backend_making_another_dtype(self, tmp_path, merged):
        """A read which is not the stored array is refused, merged or not."""

        def read(dc):
            spool = four_files(dc, tmp_path / dc.__name__).set_backend(Narrowing())
            return (spool.chunk(time=None) if merged else spool)[0]

        assert both(read).error is not None

    def test_lazy_backend_computing_on_one(self, tmp_path):
        """A lazy patch computed on such a backend is refused when loaded."""

        def read(dc):
            spool = four_files(dc, tmp_path / dc.__name__)
            return spool.set_backend(LazyBackend(compute=Narrowing()))[0].abs().load()

        assert both(read).error is not None

    def test_lazy_patch_runs_the_kernels_computed_on(self, tmp_path):
        """An operation reading lazy data runs the backend computed on's kernel."""

        def read(dc):
            spool = four_files(dc, tmp_path / dc.__name__)
            lazy = spool.set_backend("lazy[k1_tripling]")[0]
            with config_context(numpy_fallback="ignore"):
                return np.asarray(Whole()(lazy).data) / np.asarray(lazy.load().data)

        assert np.allclose(both(read).value, 3)

    @pytest.mark.parametrize("name", ["k1_tripling", "lazy[k1_tripling]"])
    def test_spool_load_keeps_it(self, tmp_path, name):
        """Patches a spool loads are of the backend computed on."""

        def read(dc):
            spool = four_files(dc, tmp_path / dc.__name__).set_backend(name)
            return [str(x.backend) for x in spool.load()]

        assert set(both(read).value) == {"k1_tripling"}


# what the engine hands dascore (float16 detrends and filters), and an
# operation run on lazy data unread
_DECLINED = {
    "detrend": ("float16", lambda p: p.detrend("time")),
    "pass_filter": ("float16", lambda p: p.pass_filter(time=(1, 10))),
    "select": ("float64", lambda p: p.select(distance=(None, 100))),
}


class TestDeclinedKernels:
    """A numpy kernel registered whose `accepts` declines is passed over."""

    @pytest.fixture()
    def declining(self):
        """Zeros registered for numpy against operations, declining each."""
        calls = []

        def zeros(processor, data, **plan):
            calls.append(type(processor).__name__)
            return np.zeros_like(np.asarray(data))

        keys = ("_kernels", "_accepts")
        held = {
            x: {k: x.__dict__[k] for k in keys if k in x.__dict__}
            for x in (Detrend, PassFilter, Select)
        }
        for owner in held:
            register_kernel(owner, "numpy", accepts=lambda _: False)(zeros)
        yield calls
        for owner, kept in held.items():
            for key in keys:
                if key in kept:
                    setattr(owner, key, kept[key])
                else:
                    delattr(owner, key)

    @pytest.mark.parametrize("name", _DECLINED)
    @pytest.mark.parametrize("held", ["spool", "backend"])
    def test_passed_over(self, declining, tmp_path, name, held):
        """The operation's own kernel runs, on a spool's patch and the backend."""
        dtype, operation = _DECLINED[name]
        patch = dascore.get_example_patch()
        patch = patch.new(data=patch.data.astype(dtype))
        dascore.write(patch, tmp_path / "patch.h5", "dasdae")

        def run(dc):
            if held == "spool":
                return operation(dc.spool(tmp_path).update()[0])
            given = dc.get_example_patch()
            given = given.new(data=given.data.astype(dtype))
            if dc is dasrust:
                given = given.set_backend("dasrust")
            return operation(given)

        both(run)
        assert declining == []
