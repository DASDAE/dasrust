"""
dasrust's array: bytes in an Arrow buffer, read in place by numpy (the buffer
protocol) and by Arrow (the PyCapsule interface), with a namespace that
forwards to numpy and wraps what it makes.
"""

import pickle

import numpy as np
import pyarrow as pa
import pytest
from dascore.utils.array_api import array_namespace, backend_name, is_foreign

import dasrust


@pytest.fixture
def values():
    """A read-only float array of two axes, as patch data are."""
    out = np.arange(12.0).reshape(3, 4).copy()
    out.flags.writeable = False
    return out


class TestNumpyReads:
    """numpy reads the bytes where they are, never to write them."""

    def test_in_place(self, values):
        """The array numpy reads is the one it was made from."""
        array = dasrust.Array(values)
        assert np.shares_memory(np.asarray(array), values)
        assert np.shares_memory(np.asarray(memoryview(array)), values)

    def test_read_only(self, values):
        """Neither the array nor what numpy reads of it can be written."""
        array = dasrust.Array(values.copy())
        assert not np.asarray(array).flags.writeable
        with pytest.raises(TypeError, match="read-only"):
            memoryview(array).cast("B")[0] = 1
        with pytest.raises(ValueError, match="read-only"):
            array[0, 0] = 1.0

    @pytest.mark.parametrize(
        "dtype", ["f4", "f8", ">f8", "i2", "u1", "?", "c16", "f2", "M8[ns]", "m8[s]"]
    )
    def test_dtypes(self, dtype):
        """Every dtype a reader makes reads back as it was."""
        given = np.arange(6).astype(dtype).reshape(2, 3)
        out = np.asarray(dasrust.Array(given))
        assert out.dtype == given.dtype
        np.testing.assert_array_equal(out, given)

    def test_record_dtype(self):
        """A record array reads back as it was, through numpy's own route."""
        given = np.zeros(3, dtype=[("x", "<i4"), ("y", "<f8")])
        out = np.asarray(dasrust.Array(given))
        assert out.dtype == given.dtype

    def test_views_keep_their_strides(self, values):
        """A transposed or stepped view is shared, not copied."""
        for view in (values.T, values[:, ::2], values[::-1]):
            array = dasrust.Array(view)
            out = np.asarray(array)
            assert np.shares_memory(out, values)
            np.testing.assert_array_equal(out, view)

    def test_objects_refused(self):
        """An object array holds references, which the engine does not own."""
        with pytest.raises(TypeError, match="objects"):
            dasrust.Array(np.array([None, 1], dtype=object))

    def test_pickle(self, values):
        """An array pickles as its values."""
        out = pickle.loads(pickle.dumps(dasrust.Array(values)))
        assert type(out) is dasrust.Array
        np.testing.assert_array_equal(np.asarray(out), values)


class TestArrowReads:
    """Arrow reads the bytes through the PyCapsule interface."""

    def test_one_axis(self):
        """One axis is a primitive array."""
        given = np.arange(5, dtype=np.int16)
        out = pa.array(dasrust.Array(given))
        assert out.type == pa.int16()
        np.testing.assert_array_equal(out.to_numpy(), given)

    def test_axes_are_a_tensor(self, values):
        """More axes are a tensor of the others per sample of the first."""
        out = pa.array(dasrust.Array(values))
        assert isinstance(out, pa.FixedShapeTensorArray)
        assert out.type.shape == [4]
        np.testing.assert_array_equal(out.to_numpy_ndarray(), values)

    def test_shared(self):
        """Native C-ordered values are Arrow's without a copy."""
        given = np.arange(8.0)
        out = pa.array(dasrust.Array(given))
        address = out.buffers()[1].address
        assert address == given.__array_interface__["data"][0]

    @pytest.mark.parametrize(
        "view", [lambda x: x.T, lambda x: x[:, ::2], lambda x: x.astype(">f8")]
    )
    def test_laid_out_for_arrow(self, values, view):
        """Strided or byte-swapped values are copied into Arrow's layout."""
        given = view(values)
        out = pa.array(dasrust.Array(given)).to_numpy_ndarray()
        np.testing.assert_array_equal(out, given)

    def test_booleans_and_times(self):
        """Booleans are packed into bits; datetimes are timestamps."""
        flags = np.array([True, False, True])
        assert pa.array(dasrust.Array(flags)).to_pylist() == [True, False, True]
        times = np.array(["2020-01-01", "2020-01-02"], dtype="M8[ns]")
        out = pa.array(dasrust.Array(times))
        assert out.type == pa.timestamp("ns")

    def test_no_complex(self):
        """Arrow has no complex type, so complex values are refused."""
        with pytest.raises(TypeError, match="complex128"):
            pa.array(dasrust.Array(np.ones(3, dtype=complex)))


class TestNamespace:
    """The namespace dascore's processing calls through."""

    def test_named_dasrust(self, values):
        """The backend is named after the namespace's package, as dascore names it."""
        array = dasrust.Array(values)
        assert backend_name(array) == "dasrust"
        assert is_foreign(array)
        assert array_namespace(array) is array_namespace(dasrust.Array(values))

    def test_functions_wrap(self, values):
        """Functions are numpy's, run on views, and what they make is dasrust's."""
        array = dasrust.Array(values)
        xp = array_namespace(array)
        out = xp.mean(array, axis=0)
        assert type(out) is dasrust.Array
        np.testing.assert_array_equal(np.asarray(out), values.mean(axis=0))
        assert type(xp.fft.rfft(array)) is dasrust.Array
        parts = xp.split(array, 2, axis=1)
        assert all(type(x) is dasrust.Array for x in parts)
        assert xp.isdtype(array.dtype, "real floating")
        assert xp.float32 is np.float32

    def test_operators_wrap(self, values):
        """Arithmetic, comparison and indexing are numpy's, wrapped."""
        array = dasrust.Array(values)
        for out, expected in (
            (array + 1, values + 1),
            (2 - array, 2 - values),
            (array**2, values**2),
            (-array, -values),
            (array > 3, values > 3),
            (array[1:, ::2], values[1:, ::2]),
            (array.T, values.T),
        ):
            assert type(out) is dasrust.Array
            np.testing.assert_array_equal(np.asarray(out), expected)

    def test_numpy_methods(self, values):
        """The array answers numpy's methods, their arrays wrapped."""
        array = dasrust.Array(values)
        assert type(array.astype(np.float32)) is dasrust.Array
        assert array.sum() == values.sum()
        assert array.tolist() == values.tolist()
        assert array.device == "cpu" and array.to_device("cpu") is array
