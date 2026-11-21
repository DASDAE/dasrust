//! A kernel's patches as daso3 `PatchMeta` objects, as its dascore reader's
//! `get_metadata` gives them, whichever kernel reads the file.

use std::collections::HashSet;

use daso3_core::io::h5::File;
use daso3_core::io::kernels::{self, Kernel};
use pyo3::prelude::*;

use super::dasdae;

/// The patches of a file the reader `io` stands for, of `keys` only where
/// the reader reads by key, or None where the kernel declines the file.
pub fn metadata<'py>(
    py: Python<'py>,
    io: &Bound<'py, PyAny>,
    file: &File,
    keys: Option<&HashSet<String>>,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let format: String = io.getattr("name")?.extract()?;
    let version: String = io.getattr("version")?.extract()?;
    match kernels::kernel(&format, &version) {
        Some(k) if k.name() == kernels::dasdae::DASDAE.name() => {
            dasdae::metadata(py, file, keys, snap)
        }
        _ => Ok(None),
    }
}
