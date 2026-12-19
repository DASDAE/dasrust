//! `scan` and `scan_to_df`: dascore's, the engine answering for the
//! built-in readers it stands for (`provider`), so the walk, hints,
//! reports and ids are dascore's and the engine reads the files. The bar
//! a scan draws is stopped where it raises (`progress::stopped`).

use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::progress::stopped;
use super::provider::natively;
use crate::py::Maybe;

/// Scan a potential patch source and return its patch summaries.
/// See <https://dascore.org/api/dascore/io/core/scan.html>.
#[pyfunction]
#[pyo3(signature = (path, file_format=None, file_version=None, ext=None, timestamp=None, progress=Maybe::Omitted, snap=None, on_error=Maybe::Omitted))]
#[expect(clippy::too_many_arguments)]
pub fn scan<'py>(
    py: Python<'py>,
    path: Bound<'py, PyAny>,
    file_format: Option<Bound<'py, PyAny>>,
    file_version: Option<Bound<'py, PyAny>>,
    ext: Option<Bound<'py, PyAny>>,
    timestamp: Option<Bound<'py, PyAny>>,
    progress: Maybe<'py>,
    snap: Option<Bound<'py, PyAny>>,
    on_error: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("file_format", file_format)?;
    kwargs.set_item("file_version", file_version)?;
    kwargs.set_item("ext", ext)?;
    kwargs.set_item("timestamp", timestamp)?;
    kwargs.set_item(
        "progress",
        progress.or("standard".into_pyobject(py)?.into_any()),
    )?;
    kwargs.set_item("snap", snap)?;
    kwargs.set_item(
        "on_error",
        on_error.or("warn".into_pyobject(py)?.into_any()),
    )?;
    let scan = || python!(py, "dascore", "scan")?.call((path,), Some(&kwargs));
    natively(py, || stopped(py, scan))
}

/// Scan a path, returning a frame of its contents.
/// See <https://dascore.org/api/dascore/io/core/scan_to_df.html>.
#[pyfunction]
#[pyo3(signature = (path, file_format=None, file_version=None, ext=None, timestamp=None, progress=Maybe::Omitted, exclude=Maybe::Omitted))]
#[expect(clippy::too_many_arguments)]
pub fn scan_to_df<'py>(
    py: Python<'py>,
    path: Bound<'py, PyAny>,
    file_format: Option<Bound<'py, PyAny>>,
    file_version: Option<Bound<'py, PyAny>>,
    ext: Option<Bound<'py, PyAny>>,
    timestamp: Option<Bound<'py, PyAny>>,
    progress: Maybe<'py>,
    exclude: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("file_format", file_format)?;
    kwargs.set_item("file_version", file_version)?;
    kwargs.set_item("ext", ext)?;
    kwargs.set_item("timestamp", timestamp)?;
    kwargs.set_item(
        "progress",
        progress.or("standard".into_pyobject(py)?.into_any()),
    )?;
    kwargs.set_item(
        "exclude",
        exclude.or(("history",).into_pyobject(py)?.into_any()),
    )?;
    let scan = || python!(py, "dascore", "scan_to_df")?.call((path,), Some(&kwargs));
    natively(py, || stopped(py, scan))
}
