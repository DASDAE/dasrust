"""Fresh file reads let the selected lazy backend execute processing chains."""

from typing import ClassVar

import dascore
import numpy as np
import pytest
from dascore.config import config_context
from dascore.exceptions import LazyOperationError
from dascore.extensions import LazyArray, NumpyBackend, get_backend, reading_onto

import dasrust
from boundary import both


class Recorded(NumpyBackend):
    """Record the processors passed to each compiled-chain opportunity."""

    name = "pf2_recorded"
    chains: ClassVar[list[list[str]]] = []

    def run_chain(self, steps, data):
        """Record one run, then execute its steps with their shape checks."""
        self.chains.append([type(step.processor).__name__ for step in steps])
        return super().run_chain(steps, data)


BACKEND = "lazy[pf2_recorded]"


@pytest.fixture
def files(tmp_path):
    """Each library gets two adjacent files and a separate directory index."""
    times = np.datetime64("2024-01-01", "ns") + np.arange(24) * np.timedelta64(1, "s")
    whole = dascore.Patch(
        data=np.arange(72, dtype=float).reshape(3, 24) - 36,
        coords={"distance": np.arange(3), "time": times},
        dims=("distance", "time"),
    )
    for dc in (dascore, dasrust):
        directory = tmp_path / dc.__name__
        directory.mkdir()
        for index, start in enumerate((0, 12)):
            part = whole.select(time=(start, start + 12), samples=True)
            dascore.write(part, directory / f"part_{index}.h5", "DASDAE")
    return tmp_path, times


@pytest.fixture
def gapped_files(files):
    """Move the second file three samples later, leaving a stored gap."""
    root, times = files
    for dc in (dascore, dasrust):
        path = root / dc.__name__ / "part_1.h5"
        original = dascore.read(path)[0]
        patch = original.update_coords(time_min=times[15]).update_attrs(
            history=original.attrs.history
        )
        path.unlink()
        dascore.write(patch, path, "DASDAE")
    return files


@pytest.fixture
def mixed_files(files):
    """The first file holds float32 and the adjacent second holds float64."""
    root, _ = files
    original = dascore.read(root / "dascore" / "part_0.h5")[0]
    patch = original.new(data=original.data.astype("float32"))
    for dc in (dascore, dasrust):
        path = root / dc.__name__ / "part_0.h5"
        path.unlink()
        dascore.write(patch, path, "DASDAE")
    return files


@pytest.fixture
def aligned_files(files):
    """Both files share one coordinate grid, for a join along a new axis."""
    root, times = files
    for dc in (dascore, dasrust):
        path = root / dc.__name__ / "part_1.h5"
        original = dascore.read(path)[0]
        patch = original.update_coords(time_min=times[0]).update_attrs(
            history=original.attrs.history
        )
        path.unlink()
        dascore.write(patch, path, "DASDAE")
    return files


@pytest.fixture
def opened(monkeypatch):
    """Count actual array readers, including the reference executor's reads."""
    sources = []
    original = dascore.io.core._open_array_reader

    def spy(source, *args, **kwargs):
        sources.append(source)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(dascore.io.core, "_open_array_reader", spy)
    return sources


def prepared(dc, files, route):
    """Take file patches through a public spool or read entry point."""
    root, times = files
    directory = root / dc.__name__
    if route == "read":
        with reading_onto(get_backend(BACKEND)):
            return list(dc.read(directory / "part_0.h5"))
    spool = dc.spool(directory).update(progress=None).set_backend(BACKEND)
    if route == "index":
        return [spool[0]]
    if route == "selection":
        spool = spool.select(time=(times[3], times[18]))
    elif route == "chunk":
        spool = spool.chunk(time=None)
    elif route == "concatenate":
        spool = spool.concatenate(time=None)
    elif route == "fill":
        spool = spool.fill_gaps(time=None)
    return list(spool)


class TestRunChain:
    """Steps remain pending across metadata changes and reach run_chain."""

    @pytest.mark.parametrize(
        "route",
        ["index", "iteration", "selection", "chunk", "concatenate", "fill", "read"],
    )
    @pytest.mark.parametrize("native", [True, False])
    def test_file_paths(self, files, opened, route, native):
        """Every fresh read uses real recipes and defers both Abs operations."""

        def loaded(dc):
            opened.clear()
            Recorded.chains.clear()
            before = dasrust._engine.lazy_reads()
            patches = prepared(dc, files, route)
            if route in ("chunk", "concatenate", "fill"):
                assert len(patches) == 1 and patches[0].shape == (3, 24)
            pending = [p.abs().update_attrs(station="x").abs() for p in patches]
            assert pending and all(isinstance(p.data, LazyArray) for p in pending)
            backend = None if route == "read" else get_backend(BACKEND)
            assert all(p.backend == backend for p in pending)
            assert not opened and not Recorded.chains
            assert dasrust._engine.lazy_reads() == before
            out = [p.load() for p in pending]
            assert opened and Recorded.chains
            assert all(chain == ["Abs", "Abs"] for chain in Recorded.chains)
            if route in ("index", "read"):
                assert Recorded.chains == [["Abs", "Abs"]]
            return out

        with dasrust.native_readers(native):
            assert both(loaded).error is None

    def test_spool_load_executes_pending_chains(self, files, opened):
        """Spool.load executes the chains recorded on its file patches."""

        def loaded(dc):
            opened.clear()
            Recorded.chains.clear()
            pending = [
                p.abs().update_attrs(station="x").abs()
                for p in prepared(dc, files, "iteration")
            ]
            assert not opened and not Recorded.chains
            out = dc.spool(pending).load()
            assert opened and Recorded.chains
            assert all(chain == ["Abs", "Abs"] for chain in Recorded.chains)
            return list(out)

        assert both(loaded).error is None

    @pytest.mark.parametrize("operation", ["mean", "stack"])
    def test_unsupported_operations_stay_unread(self, files, opened, operation):
        """Fresh lazy reads refuse eager operations under the default policy."""

        def refused(dc):
            opened.clear()
            Recorded.chains.clear()
            before = dasrust._engine.lazy_reads()
            patches = prepared(dc, files, "iteration")
            with pytest.raises(LazyOperationError) as error:
                if operation == "mean":
                    patches[0].mean("time")
                else:
                    dc.spool(patches).stack()
            assert not opened and not Recorded.chains
            assert dasrust._engine.lazy_reads() == before
            return error.value

        assert both(refused).error is None

    @pytest.mark.parametrize("backend", ["lazy", "lazy[numpy]", BACKEND])
    def test_file_spool_load(self, files, opened, backend):
        """Loading a file spool produces the computing backend's values."""

        def loaded(dc):
            root, _ = files
            spool = dc.spool(root / dc.__name__).update(progress=None)
            opened.clear()
            before = dasrust._engine.lazy_reads()
            lazy = spool.set_backend(backend)
            assert not opened
            assert dasrust._engine.lazy_reads() == before
            out = list(lazy.load())
            assert out and all(p.backend == get_backend(backend).compute for p in out)
            # Spool.load reads on the compute backend directly, without recipes.
            assert all(isinstance(p.data, np.ndarray) for p in out)
            return out

        assert both(loaded).error is None

    def test_fill_with_a_gap_has_the_lazy_refusal(self, gapped_files, opened):
        """A gap requiring allocation keeps the pinned lazy fill refusal."""

        def filled(dc):
            root, _ = gapped_files
            spool = (
                dc.spool(root / dc.__name__).update(progress=None).set_backend(BACKEND)
            )
            opened.clear()
            Recorded.chains.clear()
            with pytest.raises(
                LazyOperationError, match="fill cannot stay lazy"
            ) as error:
                list(spool.fill_gaps(time=None))
            assert not opened and not Recorded.chains
            return error.value

        assert both(filled).error is None

    def test_fill_can_load_pending_chains_when_allowed(self, gapped_files, opened):
        """An allowed eager fill executes the file patches' pending chains."""

        def filled(dc):
            opened.clear()
            Recorded.chains.clear()
            before = dasrust._engine.lazy_reads()
            pending = [
                p.abs().update_attrs(station="x").abs()
                for p in prepared(dc, gapped_files, "iteration")
            ]
            assert not opened and not Recorded.chains
            assert dasrust._engine.lazy_reads() == before
            with config_context(numpy_fallback="ignore"):
                out = list(dc.spool(pending).fill_gaps(time=None))
            assert len(out) == 1 and out[0].shape == (3, 27)
            assert np.isnan(out[0].data[:, 12:15]).all()
            assert opened and Recorded.chains
            assert all(chain == ["Abs", "Abs"] for chain in Recorded.chains)
            return out

        assert both(filled).error is None


class TestLazyAssembly:
    """Assembly obeys the lazy fallback policy before reading stored arrays."""

    @pytest.mark.parametrize("route", ["chunk", "fill"])
    def test_mixed_file_recipe_keeps_processing_lazy(self, mixed_files, opened, route):
        """The index can describe promotion in a recipe without loading members."""

        def loaded(dc):
            opened.clear()
            Recorded.chains.clear()
            before = dasrust._engine.lazy_reads()
            (patch,) = prepared(dc, mixed_files, route)
            pending = patch.abs().update_attrs(station="x").abs()
            assert pending.shape == (3, 24) and pending.dtype == np.dtype("float64")
            assert isinstance(pending.data, LazyArray)
            assert pending.backend == get_backend(BACKEND)
            assert not opened and not Recorded.chains
            assert dasrust._engine.lazy_reads() == before
            out = pending.load()
            assert opened and Recorded.chains
            assert all(chain == ["Abs", "Abs"] for chain in Recorded.chains)
            return out

        assert both(loaded).error is None

    @pytest.mark.parametrize("route", ["chunk", "fill"])
    def test_mixed_dtypes_refuse_before_reading(self, mixed_files, opened, route):
        """A per-member promotion refuses exactly as the reference merge does."""

        def refused(dc):
            opened.clear()
            Recorded.chains.clear()
            before = dasrust._engine.lazy_reads()
            spool = dc.spool(prepared(dc, mixed_files, "iteration"))
            with pytest.raises(
                LazyOperationError, match="This merge cannot stay lazy"
            ) as error:
                list(
                    getattr(spool, "chunk" if route == "chunk" else "fill_gaps")(
                        time=None
                    )
                )
            assert not opened and not Recorded.chains
            assert dasrust._engine.lazy_reads() == before
            return error.value

        assert both(refused).error is None

    @pytest.mark.parametrize("route", ["chunk", "fill"])
    def test_mixed_dtypes_load_when_allowed(self, mixed_files, opened, route):
        """Allowed promotion reads and retains the chosen computing backend."""

        def loaded(dc):
            opened.clear()
            spool = dc.spool(prepared(dc, mixed_files, "iteration"))
            assert not opened
            with config_context(numpy_fallback="ignore"):
                (patch,) = getattr(spool, "chunk" if route == "chunk" else "fill_gaps")(
                    time=None
                )
            assert opened
            assert patch.shape == (3, 24) and patch.dtype == np.dtype("float64")
            assert isinstance(patch.data, np.ndarray)
            assert patch.backend == Recorded()
            out = patch.abs().update_attrs(station="x").abs()
            assert out.backend == Recorded()
            return out

        assert both(loaded).error is None

    def test_new_axis_refuses_before_reading(self, aligned_files, opened):
        """A new-axis concatenate keeps the lazy join's explicit refusal."""

        def refused(dc):
            root, _ = aligned_files
            spool = (
                dc.spool(root / dc.__name__).update(progress=None).set_backend(BACKEND)
            )
            opened.clear()
            Recorded.chains.clear()
            before = dasrust._engine.lazy_reads()
            with pytest.raises(
                LazyOperationError, match="a new axis is added to lazy data"
            ) as error:
                list(spool.concatenate(shot=None))
            assert not opened and not Recorded.chains
            assert dasrust._engine.lazy_reads() == before
            return error.value

        assert both(refused).error is None

    def test_new_axis_loads_when_allowed(self, aligned_files, opened):
        """An allowed new-axis join reads and produces the reference's values."""

        def loaded(dc):
            root, _ = aligned_files
            spool = (
                dc.spool(root / dc.__name__).update(progress=None).set_backend(BACKEND)
            )
            opened.clear()
            with config_context(numpy_fallback="ignore"):
                (patch,) = spool.concatenate(shot=None)
            assert opened
            assert patch.dims == ("distance", "time", "shot")
            assert patch.shape == (3, 12, 2)
            assert isinstance(patch.data, np.ndarray)
            assert patch.backend == Recorded()
            return patch.abs()

        assert both(loaded).error is None
