"""The counterpart review's findings on the dasrust backend (K1), each a test."""

import ctypes

import dascore
import numpy as np
import pyarrow as pa
import pytest

import dasrust
from test_kernels import computed

BIG32, BIG64 = np.finfo("float32").max, np.finfo("float64").max


def patch_of(dc, data, dims=("distance", "time")):
    """A patch of these data on plain index coordinates."""
    coords = {d: np.arange(n, dtype=float) for d, n in zip(dims, data.shape)}
    return dc.Patch(data=data, coords=coords, dims=dims)


def same(call, data, dims=("distance", "time")):
    """`call` on the dasrust backend gives dascore's numpy bits, signs of zero too."""
    expected = np.asarray(call(patch_of(dascore, data, dims)).data)
    got, _ = computed(call, patch_of(dasrust, data, dims))
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(
        got.view(f"u{got.itemsize}"), expected.view(f"u{expected.itemsize}")
    )


class TestBuffers:
    """The buffer protocol and the bytes behind the array."""

    def test_contiguous_requests_are_refused_for_strided_data(self):
        """A request for C- or F-ordered bytes of a reversed view is refused."""
        base = np.arange(8.0)
        base.flags.writeable = False
        array = dasrust.Array(base[::-1])
        view = (ctypes.c_byte * 80)()
        get = ctypes.pythonapi.PyObject_GetBuffer
        get.argtypes = (ctypes.py_object, ctypes.c_void_p, ctypes.c_int)
        for flags in (0x38, 0x58, 0x98):  # C, F, ANY contiguous with strides
            with pytest.raises(BufferError):
                get(array, ctypes.addressof(view), flags)

    def test_writable_alias_is_copied(self):
        """An array another view can write is held as a copy."""
        base = np.arange(8.0)
        alias = base.view()
        array = dasrust.Array(base[:])
        alias[0] = 99.0
        assert np.asarray(array)[0] == 0.0

    @pytest.mark.parametrize("shape", [(0,), (0, 3), (3, 0)])
    def test_empty_arrays_to_arrow(self, shape):
        """Arrow reads an empty array of numbers."""
        out = pa.array(dasrust.Array(np.empty(shape, dtype="f8")))
        assert len(out) == shape[0]

    def test_unaligned_values_to_arrow(self):
        """Values off their alignment are copied for Arrow."""
        raw = np.zeros(8 * 4 + 1, dtype=np.uint8)
        values = raw[1:].view(np.float64)
        np.testing.assert_array_equal(
            pa.array(dasrust.Array(values)).to_numpy(), values
        )


class TestOrders:
    """Results whose bits hang on numpy's order and layout."""

    def test_reduction_keeps_the_layout(self):
        """A reduction of a permuted array is laid out as numpy lays it out."""
        rng = np.random.default_rng(10)
        data = rng.standard_normal((9, 11, 13)).astype("float32").transpose(0, 2, 1)
        same(lambda p: p.sum("x").sum("y"), data, ("x", "y", "z"))

    def test_overlapping_view(self):
        """A view whose windows overlap sums as numpy's copy of it does."""
        values = np.random.default_rng(17).standard_normal(30).astype("float32")
        data = np.lib.stride_tricks.sliding_window_view(values, 13)
        same(lambda p: p.sum("distance"), data)

    def test_broadcast_view(self):
        """A broadcast view, whose order numpy's kernels decide, is numpy's."""
        row = np.random.default_rng(3).standard_normal(300).astype("float32")
        row.flags.writeable = False
        for call in (lambda p: p.normalize("time"), lambda p: p.demean("time")):
            same(call, np.broadcast_to(row, (9, 300)))

    def test_signed_zeros(self):
        """Sums start from numpy's identity, +0."""
        data = np.full((2, 5), -0.0)
        for call in (
            lambda p: p.sum("time"),
            lambda p: p.mean("time"),
            lambda p: p.demean("time"),
        ):
            same(call, data)


class TestOverflow:
    """Samples an overflow made NaN are numpy's to treat."""

    def test_multi_axis_reduction(self):
        """NaN a first reduction made is skipped by the next, as numpy skips it."""
        data = np.zeros((2, 16))
        data[0] = [BIG64] * 4 + [-BIG64] * 4 + [BIG64] * 4 + [-BIG64] * 4
        for name in ("sum", "mean", "std"):
            same(lambda p, n=name: getattr(p, n)(("time", "distance")), data)

    def test_detrend_of_huge_values(self):
        """A detrend whose closed form overflows is scipy's."""
        same(lambda p: p.detrend("time"), np.full((1, 3), 1e308))

    def test_fused_chain_after_an_overflow(self, tmp_path):
        """A fused chain whose lane overflows runs the rest as numpy would."""
        data = np.array([[BIG32, -BIG32, BIG32]], dtype=np.float32)
        patch = patch_of(dasrust, data)
        patch.io.write(tmp_path / "big.h5", "dasdae")
        lazy = dasrust.spool(tmp_path / "big.h5")[0]

        def chain(p):
            return p.detrend("time").normalize("time", norm="max").demean("time")

        with np.errstate(all="ignore"):
            expected = np.asarray(chain(patch.set_backend("dasrust")).data)
            got = np.asarray(chain(lazy).data)
        np.testing.assert_array_equal(got, expected)


class TestBackendSubclass:
    """A subclass of dasrust's backend which reads its own way is asked."""

    def test_override_is_called(self, tmp_path):
        """Its from_source is handed the stored window, as dascore hands it."""
        from dasrust.backend import DasrustBackend  # noqa: PLC0415

        calls = []

        class Custom(DasrustBackend):
            def from_source(self, source):
                """Note the window, then read it as dasrust's backend does."""
                calls.append(source)
                return super().from_source(source)

        dasrust.get_example_patch().io.write(tmp_path / "one.h5", "dasdae")
        dasrust.spool(tmp_path / "one.h5").set_backend(Custom())[0]
        assert len(calls) == 1
