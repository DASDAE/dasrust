"""
The io area reviews' findings (`.scratch/review-astra-2/io-*.md` and
`threads.md`, R3b), each a case that failed before its fix.
"""

import gc
import threading
import warnings
import weakref

import dascore
import dascore.io.utils as io_utils
import h5py
import numpy as np
import pytest
from dascore.extensions import ArraySource, Recipe
from dascore.io.optodas.core import OptoDASPatchAttrs
from dascore.proc.basic import Abs
from dascore.utils.downloader import fetch

import dasrust
from boundary import both
from dasrust import _engine

DASHDF5_GROUPS = ("channel", "das", "t", "trace", "x", "y", "z")


def _interrupting(monkeypatch, module, name):
    """Make `module.name` raise KeyboardInterrupt on its first call."""
    original = getattr(module, name)
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise KeyboardInterrupt("stop conversion")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, interrupted)
    return calls


def _warning_from_validation(monkeypatch):
    """Make OptoDAS attrs validation warn from this module."""
    original = OptoDASPatchAttrs.from_dict.__func__

    def warned(cls, *args, **kwargs):
        warnings.warn("vendor validation warning", UserWarning)
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(OptoDASPatchAttrs, "from_dict", classmethod(warned))


class TestDetect:
    """The io-detect report's findings."""

    def test_an_interrupted_conversion(self, monkeypatch):
        """An interrupt converting a kernel's attrs is raised, not read
        again through dascore (io-detect B1, threads B5).
        """
        path = fetch("silixa_h5_1.hdf5")
        calls = _interrupting(monkeypatch, io_utils, "convert_units")
        with pytest.raises(KeyboardInterrupt):
            dasrust.read(path)
        assert len(calls) == 1

    def test_a_validation_warning_the_caller_ignores(self, monkeypatch):
        """The caller's filters judge a validation warning where it is
        issued (io-detect B2).
        """
        _warning_from_validation(monkeypatch)
        path = fetch("opto_das_1.hdf5")

        def read(dc):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                warnings.filterwarnings(
                    "ignore", message="vendor validation warning", module=__name__
                )
                return dc.read(path)

        both(read)

    def test_chunks_of_no_extent(self, tmp_path):
        """A dataset chunked zero wide is declined, not divided by
        (io-detect B3).
        """
        path = tmp_path / "zero.h5"
        with h5py.File(path, "w") as h5:
            h5.create_dataset(
                "d", shape=(1,), maxshape=(None,), chunks=(4660,), dtype="f8"
            )
        data = bytearray(path.read_bytes())
        marker = (4660).to_bytes(4, "little")
        assert data.count(marker) == 1
        at = data.index(marker)
        data[at : at + 4] = bytes(4)
        path.write_bytes(bytes(data))
        assert isinstance(_engine.h5_window(path, "/d", [(0, 1)]), str)

    @pytest.mark.parametrize("shape", [(2,), (1, 2)])
    def test_dashdf5_conventions_of_rows(self, tmp_path, shape):
        """Conventions stored as rows of text are not DASHDF5's
        (io-detect B4).
        """
        path = tmp_path / "rows.h5"
        with h5py.File(path, "w") as h5:
            for name in DASHDF5_GROUPS:
                h5.create_group(name)
            conventions = np.array(
                ["CF-1.7", "DAS-HDF5-1.0"], dtype=h5py.string_dtype()
            )
            h5.attrs["Conventions"] = conventions.reshape(shape)
        both(lambda dc: dc.get_format(path, file_format="DASHDF5"))


class TestReaders:
    """The io-readers report's findings."""

    @pytest.mark.parametrize("dtype", [">f8", ">i8"])
    def test_a_big_endian_range_keeps_its_order(self, tmp_path, dtype):
        """A compact range keeps the byte order it was written in (io-readers B1)."""
        patch = dascore.Patch(
            data=np.ones((2, 4)),
            coords={"distance": [0, 1], "time": np.arange(4).astype(dtype)},
            dims=("distance", "time"),
        )
        path = tmp_path / "big.h5"
        dascore.write(patch, path, "DASDAE")
        dtypes = [
            str(dc.read(path)[0].get_coord("time").dtype) for dc in (dascore, dasrust)
        ]
        assert dtypes == [dtype, dtype]
        both(lambda dc: dc.read(path))

    def test_a_time_step_past_int64(self, tmp_path):
        """A version 1 time step past an int64 is dascore's OverflowError
        (io-readers B2).
        """
        path = tmp_path / "step.h5"
        patch = dascore.get_example_patch()
        dascore.write(patch, path, "DASDAE", file_version="1")
        with h5py.File(path, "a") as h5:
            group = h5["waveforms"][next(iter(h5["waveforms"]))]
            node = group["_coord_time"]
            attrs = {
                **node.attrs,
                "is_datetime64": True,
                "step": np.uint64(2**64 - 1),
                "step_is_timedelta64": True,
            }
            count = node.shape[0]
            del group["_coord_time"]
            labels = np.arange(count, 0, -1, dtype="int64") + 98
            group.create_dataset("_coord_time", data=labels).attrs.update(attrs)
        both(lambda dc: dc.read(path))


class TestThreads:
    """The threads report's findings."""

    def test_concurrent_held_warnings(self, monkeypatch):
        """Two threads' held warnings leave the warning machinery as it was
        (threads B1).
        """
        path = fetch("opto_das_1.hdf5")
        dasrust.scan(path)
        original = OptoDASPatchAttrs.from_dict.__func__
        handler = warnings._showwarnmsg_impl
        main, other, done = threading.Event(), threading.Event(), threading.Event()

        def validate(cls, *args, **kwargs):
            if threading.current_thread() is threading.main_thread():
                main.set()
                other.wait(1)
            else:
                other.set()
                done.wait(1)
            return original(cls, *args, **kwargs)

        monkeypatch.setattr(OptoDASPatchAttrs, "from_dict", classmethod(validate))

        def worker():
            assert main.wait(5)
            dasrust.scan(path)

        thread = threading.Thread(target=worker)
        thread.start()
        dasrust.scan(path)
        done.set()
        thread.join(10)
        assert warnings._showwarnmsg_impl is handler

    def test_overlapping_wrapping_blocks(self):
        """Blocks of two threads closing out of order leave wrapping off
        (threads B3).
        """
        entered_a, entered_b, exited_a = (threading.Event() for _ in range(3))
        before = dasrust.set_integer_wrapping(False)

        def a():
            with dasrust.integer_wrapping():
                entered_a.set()
                assert entered_b.wait(3)
            exited_a.set()

        def b():
            assert entered_a.wait(3)
            with dasrust.integer_wrapping():
                entered_b.set()
                assert exited_a.wait(3)

        threads = [threading.Thread(target=f) for f in (a, b)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        try:
            assert dasrust.set_integer_wrapping(False) is False
        finally:
            dasrust.set_integer_wrapping(before)

    def test_native_readers_shared_by_threads(self):
        """One native_readers block shared by two threads resets each
        thread's own setting (threads B4).
        """
        ctx = dasrust.native_readers(False)
        entered, leave = threading.Event(), threading.Event()
        errors = []

        def leave_context():
            try:
                ctx.__exit__(None, None, None)
            except ValueError as e:
                errors.append(e)

        def worker():
            ctx.__enter__()
            entered.set()
            leave.wait(5)
            leave_context()

        ctx.__enter__()
        thread = threading.Thread(target=worker)
        thread.start()
        entered.wait(5)
        leave_context()
        leave.set()
        thread.join(5)
        assert errors == []

    def test_an_object_label_raising(self):
        """An object label's own error indexing it is raised (threads B6)."""

        class Label:
            fail = False

            def __array__(self, dtype=None, copy=None):
                if self.fail:
                    raise KeyboardInterrupt("label conversion interrupted")
                return np.array(1, dtype=dtype)

        labels = np.empty(1, dtype=object)
        labels[0] = Label()
        coord = dasrust.NumericCoord.from_labels(labels)
        cm = dasrust.get_coord_manager(
            coords={"x": [0], "label": ("x", coord)}, dims=("x",)
        )
        labels[0].fail = True
        with pytest.raises(KeyboardInterrupt):
            cm.isel(x=0)

    def test_a_pending_array_in_a_cycle(self):
        """A processor holding its output is collected with it (threads B7)."""
        recipe = Recipe.from_source(ArraySource.full((4,), -2.0))
        data = dasrust.lazy.array.LazyArray(recipe)
        patch = dasrust.Patch(data=data, coords={"x": np.arange(4.0)}, dims=("x",))
        proc = Abs()
        out = proc(patch.set_backend("lazy[dasrust]"))
        assert type(out._data).__name__ == "Array"
        proc._output = out
        ref = weakref.ref(proc)
        del patch, out, proc, data
        gc.collect()
        assert ref() is None
