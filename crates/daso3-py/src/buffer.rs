//! Engine bytes exported to numpy through the buffer protocol: the array
//! numpy makes reads them in place, with this object as its base keeping
//! the engine's buffer alive.

use std::ffi::{c_int, c_void};

use daso3_core::values::store::Buffer;
use pyo3::ffi;
use pyo3::prelude::*;

/// One engine buffer's bytes, read-only.
#[pyclass(frozen, module = "daso3._engine")]
pub struct Bytes {
    buffer: Buffer,
}

impl Bytes {
    pub fn new(buffer: Buffer) -> Bytes {
        Bytes { buffer }
    }
}

#[pymethods]
impl Bytes {
    /// # Safety
    /// `view` is the `Py_buffer` Python asks this object to fill.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let bytes = slf.get().buffer.bytes();
        let (data, len) = (
            bytes.as_ptr() as *mut c_void,
            bytes.len() as ffi::Py_ssize_t,
        );
        // SAFETY: Python hands a view to fill; the bytes live as long as this
        // object, which the view keeps a reference to. A writable view is
        // refused.
        let filled = unsafe { ffi::PyBuffer_FillInfo(view, slf.as_ptr(), data, len, 1, flags) };
        if filled != 0 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }
}

/// The bytes the engine holds in buffers of its own right now.
#[pyfunction]
pub fn owned_bytes() -> usize {
    daso3_core::values::column::owned_bytes()
}
