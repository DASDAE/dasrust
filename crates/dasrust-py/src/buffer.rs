//! Engine bytes and numpy arrays: a read-only array viewing an engine
//! buffer in place, with an object holding the buffer as its base, and the
//! layout of an array the engine reads.

use std::ffi::{c_int, c_void};
use std::ptr;

use dasrust_core::kernels::dense::reach;
use dasrust_core::values::store::Buffer;
use numpy::npyffi::{
    _PyArray_GET_ITEM_DATA, NPY_ARRAY_WRITEABLE, NpyTypes, PY_ARRAY_API, get_type_object,
};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// One engine buffer, kept alive as the base of the arrays viewing it.
#[pyclass(frozen, module = "dasrust._engine")]
pub struct Bytes {
    _held: Buffer,
}

/// Whether an object holds bytes the engine owns, which nothing writes: an
/// engine buffer, or a dasrust array.
pub fn engine_owned(owner: &Bound<'_, PyAny>) -> bool {
    owner.is_instance_of::<Bytes>() || owner.is_instance_of::<crate::array::Array>()
}

/// Whether an array's bytes are the engine's own: read-only numpy arrays
/// down to an engine buffer (a view numpy cannot make writable). A dasrust
/// array is no proof: its bytes may be a caller's (`Array::of_numpy`).
pub fn of_engine(array: &Bound<'_, PyAny>) -> PyResult<bool> {
    let mut base = array.getattr("base")?;
    while base.cast::<PyUntypedArray>().is_ok() {
        if base.getattr("flags")?.getattr("writeable")?.is_truthy()? {
            return Ok(false);
        }
        base = base.getattr("base")?;
    }
    Ok(base.is_instance_of::<Bytes>())
}

/// A read-only array of `descr` over a buffer's bytes, its first element
/// `offset` bytes in, with this shape and these byte strides; refused
/// where an element would lie outside the buffer.
pub fn view<'py>(
    py: Python<'py>,
    buffer: &Buffer,
    descr: Bound<'py, PyArrayDescr>,
    offset: usize,
    shape: &[usize],
    strides: &[isize],
) -> PyResult<Bound<'py, PyAny>> {
    let bytes = buffer.bytes();
    let reached = reach(descr.itemsize(), shape, strides);
    let inside = reached.is_some_and(|(low, high)| {
        low == high
            || (offset as isize + low >= 0 && offset as isize + high <= bytes.len() as isize)
    });
    if !inside {
        return Err(PyValueError::new_err(
            "an engine view reaches past its buffer",
        ));
    }
    let owner = Bound::new(
        py,
        Bytes {
            _held: buffer.clone(),
        },
    )?;
    let mut dims: Vec<isize> = shape.iter().map(|n| *n as isize).collect();
    let mut steps = strides.to_vec();
    // SAFETY: the elements lie inside the buffer (checked above), which the
    // array's base keeps alive and the engine never writes; the array is
    // made read-only. NewFromDescr takes the descriptor's reference and
    // SetBaseObject the owner's.
    unsafe {
        let data = bytes.as_ptr().wrapping_add(offset) as *mut c_void;
        let subtype = get_type_object(py, NpyTypes::PyArray_Type);
        let array = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            subtype,
            descr.into_dtype_ptr(),
            dims.len() as c_int,
            dims.as_mut_ptr(),
            steps.as_mut_ptr(),
            data,
            0,
            ptr::null_mut(),
        );
        let array = Bound::from_owned_ptr_or_err(py, array)?;
        if PY_ARRAY_API.PyArray_SetBaseObject(py, array.as_ptr().cast(), owner.into_ptr()) < 0 {
            return Err(PyErr::fetch(py));
        }
        Ok(array)
    }
}

/// An array's first element, shape, byte strides and whether it is
/// writable, as numpy holds them.
pub fn layout(array: &Bound<'_, PyAny>) -> PyResult<(usize, Vec<usize>, Vec<isize>, bool)> {
    let array = array.cast::<PyUntypedArray>()?;
    // SAFETY: the array is numpy's, read while attached.
    let fields = unsafe { &*_PyArray_GET_ITEM_DATA(array.as_array_ptr()) };
    let writeable = fields.flags & NPY_ARRAY_WRITEABLE != 0;
    let (shape, strides) = (array.shape().to_vec(), array.strides().to_vec());
    Ok((fields.data as usize, shape, strides, writeable))
}

/// The bytes the engine holds in buffers of its own right now.
#[pyfunction]
pub fn owned_bytes() -> usize {
    dasrust_core::values::column::owned_bytes()
}
