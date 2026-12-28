"""
Boundary tests for the last dascore-suite bugs with dasrust in dascore's place
(H1e): each compares dasrust with dascore at the pin.
"""

import warnings

import dascore
import numpy as np
import pytest
from dascore.utils.time import to_timedelta64
from dascore.warnings import DASCoreWarning

from boundary import both

_T0 = np.datetime64("2024-01-02T00:00:00")


def _halves(dc, step, count, where, root):
    """One patch on an exact grid, cut in two, in memory or in files."""
    coord = dc.get_coord(start=_T0, step=step, shape=(count,))
    data = np.arange(2 * count).reshape(2, count)
    whole = dc.Patch(data=data, coords={"x": coord, "y": [0, 1]}, dims=("y", "x"))
    pieces = [(0, count // 2), (count // 2, None)]
    spool = dc.spool([whole.select(x=x, samples=True) for x in pieces])
    if where == "memory":
        return spool
    folder = root / f"halves_{dc.__name__}"
    folder.mkdir()
    for k, patch in enumerate(_halves(dascore, step, count, "memory", root)):
        patch.io.write(folder / f"{k}.h5", "dasdae")
    return dc.spool(folder).update(progress=None)


class TestSampleSelectedViews:
    """A view selected by samples on a fractional grid chunks as its load does."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize(
        "step, count, samples, length",
        [
            ((1, 3000), 9000, (1000, None), 1.001),
            ((1, 3000), 9000, (1001, -7), 0.5003),
            ((1, 1024), 3000, (3, None), 0.0098),
            ((-1, 1024), 3000, (3, 2000), 0.0098),
            ((1, 3), 90, (1, None), 2.5),
            ((1, 7), 700, (5, None), 3.3),
        ],
    )
    def test_view_chunks_as_its_load(
        self, tmp_path, where, step, count, samples, length
    ):
        """Windows of the view hold the samples its loaded patches' windows do."""

        def chunk(dc):
            view = _halves(dc, step, count, where, tmp_path).select(
                x=samples, samples=True
            )
            loaded = dc.spool([patch.new() for patch in view])
            kwargs = dict(x=to_timedelta64(length), keep_partial=True)
            out = [
                [p.get_coord("x").values.tolist() for p in x.chunk(**kwargs)]
                for x in (view, loaded)
            ]
            assert out[0] == out[1], "the view and its load differ"
            return out[0]

        assert both(chunk).error is None

    def test_pieces_of_a_view_chunk_again(self):
        """Explicit windows' pieces keep the grid of the samples left."""

        def chunk(dc):
            view = _halves(dc, (1, 7), 60, "memory", None)
            view = view.select(x=(3, None), samples=True)
            ends = _T0 + np.arange(1, 5)[:, None] * to_timedelta64(np.array([1, 3]))
            out = view.select(x=ends).chunk(x=to_timedelta64(1.1), keep_partial=True)
            return [p.get_coord("x").values for p in out], out.get_contents()

        assert both(chunk).error is None

    def test_rider_selected_after_the_samples(self):
        """A selection by a rider restates the grid of the samples it keeps."""

        def chunk(dc):
            coord = dc.get_coord(start=_T0, step=(1, 3000), shape=(30,))
            coords = {"x": coord, "q": ("x", np.arange(30))}
            patch = dc.Patch(data=np.arange(30), coords=coords, dims=("x",))
            view = dc.spool([patch]).select(x=(1, None), samples=True)
            view = view.select(q=(2, None), samples=True)
            out = view.chunk(x=np.timedelta64(1, "ms"), keep_partial=True)
            return [p.get_coord("x").values for p in out], out.get_contents()

        both(chunk)


class TestSteplessSteps:
    """A window of labels stating no step states the step its patch's index row does."""

    @pytest.mark.parametrize(
        "micros, length",
        [([0, 101, 203, 304, 1000, 1501], 500), ([0, 101, 202, 303, 1000, 1501], 500)],
    )
    def test_window_states_what_loads(self, micros, length):
        """101.5 us apart in microseconds states no step, 101 us apart states it."""
        micro = np.timedelta64(1, "us")
        times = _T0.astype("M8[us]") + np.array(micros) * micro

        def chunk(dc):
            patch = dc.Patch(
                data=np.arange(len(times)), coords={"time": times}, dims=("time",)
            )
            out = dc.spool([patch]).chunk(time=length * micro)
            return out.get_contents()[["time_min", "time_max", "time_step"]]

        both(chunk)


class TestChangedMember:
    """A member rewritten after planning loads its new labels, not the grid."""

    def test_rewritten_member_keeps_its_labels(self, tmp_path):
        """The stretch's grid numbers the planned samples, which moved."""
        ms = np.timedelta64(1, "ms")

        def at(dc, start):
            time = dc.get_coord(start=_T0 + start * ms, step=ms, shape=(10,))
            data = np.arange(20.0).reshape(2, 10)
            coords = {"distance": np.arange(2), "time": time}
            return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

        def rewritten(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            for num in range(3):
                at(dascore, 10.15 * num).io.write(folder / f"{num}.h5", "dasdae")
            spool = dc.spool(folder).update(progress=None)
            chunked, windows = spool.chunk(time=None), spool.chunk(time=4 * ms)
            with pytest.warns(DASCoreWarning, match="Replaced another patch"):
                at(dascore, 12.15).io.write(folder / "1.h5", "dasdae")
            return [chunked[0].get_array("time")] + [
                x.get_array("time") for x in windows
            ]

        both(rewritten)

    def test_member_of_a_union_with_memory(self, tmp_path):
        """A file member is measured though another member is in memory."""
        ms = np.timedelta64(1, "ms")

        def at(dc, start):
            time = dc.get_coord(start=_T0 + start * ms, step=ms, shape=(10,))
            data = np.arange(20.0).reshape(2, 10)
            coords = {"distance": np.arange(2), "time": time}
            return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

        def rewritten(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            for num in range(2):
                at(dascore, 10.15 * num).io.write(folder / f"{num}.h5", "dasdae")
            files = dc.spool(folder).update(progress=None)
            chunked = (files + dc.spool([at(dc, 20.3)])).chunk(time=None)
            with pytest.warns(DASCoreWarning, match="Replaced another patch"):
                at(dascore, 12.15).io.write(folder / "1.h5", "dasdae")
            return chunked[0].get_array("time")

        both(rewritten)


def _runs(dc, count, station=""):
    """A patch whose time holds ``count`` runs of ten samples a minute apart."""
    ms = np.timedelta64(1, "ms")
    runs = [
        dc.get_coord(start=_T0 + 60_000 * k * ms, step=ms, shape=(10,))
        for k in range(count)
    ]
    coords = {"distance": np.arange(2), "time": dc.core.concat_coords(*runs)}
    data = np.zeros((2, 10 * count))
    patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
    return patch.update_attrs(station=station)


class TestRunsPastTheCap:
    """A value range clips a row past max_index_runs to the runs its source holds."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize(
        "bounds", [(30_000, 150_000), (30_000, None), (None, 59_000), (61_000, 65_000)]
    )
    def test_range_clips_to_runs(self, tmp_path, where, bounds):
        """Each row states the runs the range reaches, the capped one too."""
        ms = np.timedelta64(1, "ms")
        lo, hi = (None if x is None else _T0 + x * ms for x in bounds)

        def contents(dc):
            with dascore.config_context(max_index_runs=5):
                patches = [_runs(dc, 3), _runs(dc, 10, "b")]
                spool = dc.spool(patches)
                if where == "directory":
                    folder = tmp_path / f"runs_{dc.__name__}"
                    files = [_runs(dascore, 3), _runs(dascore, 10, "b")]
                    dascore.examples.spool_to_directory(dascore.spool(files), folder)
                    with warnings.catch_warnings():  # the cap's names the folder
                        warnings.simplefilter("ignore", UserWarning)
                        spool = dc.spool(folder).update(progress=None)
                out = spool.select(time=(lo, hi)).get_contents()
            return out[["station", "time_min", "time_max"]].sort_values("station")

        both(contents)

    def test_source_gone(self, tmp_path):
        """A capped row whose file was removed keeps its envelope."""
        ms = np.timedelta64(1, "ms")

        def contents(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            with dascore.config_context(max_index_runs=5):
                _runs(dascore, 10, "a").io.write(folder / "a.h5", "dasdae")
                with warnings.catch_warnings():  # the cap's names the folder
                    warnings.simplefilter("ignore", UserWarning)
                    spool = dc.spool(folder).update(progress=None)
                view = spool.select(time=(_T0 + 30_000 * ms, _T0 + 150_000 * ms))
                (folder / "a.h5").unlink()
                return len(view.select(station="absent").get_contents())

        both(contents)


class TestFloat32Cuts:
    """Chunks of float32 files cut from one grid equal what they load."""

    @pytest.mark.parametrize("length", [3.5, 5.0])
    def test_chunks_equal_their_loads(self, tmp_path, length):
        """A window wholly in the later file names what it loads, and only that."""
        count, cut = 19, 8

        def chunked(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            start = np.float32(-38.449)
            coord = dascore.get_coord(start=start, step=2.111, shape=(count,))
            data = np.arange(count, dtype=np.float64)
            coords = {"distance": coord}
            parent = dascore.Patch(data=data, coords=coords, dims=("distance",))
            for num, x in enumerate(((0, cut), (cut, count))):
                part = parent.isel(distance=slice(*x))
                part.io.write(folder / f"p{num}.h5", "DASDAE")
            spool = dc.spool(folder).update(progress=None)
            out = spool.chunk(distance=length * 2.111, keep_partial=True)
            alike = [out[i : i + 1] == dc.spool([out[i]]) for i in range(len(out))]
            return alike, out == dc.spool([x * 2 for x in out])

        both(chunked)
