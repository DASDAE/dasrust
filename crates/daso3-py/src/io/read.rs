//! `read`: dascore's `read`, the engine answering for the built-in readers
//! it stands for (`provider`), the format found natively where it can be;
//! the patches as daso3's.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::format::{Detected, detect, local_file, open, unknown};
use super::provider::natively;

/// A dascore spool as a daso3 memory spool of its patches converted.
pub fn converted<'py>(py: Python<'py>, spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let ours = python!(py, "daso3.core.patch", "Patch")?;
    let patches = spool
        .try_iter()?
        .map(|p| {
            let p = p?;
            match p.is_exact_instance(ours) {
                true => Ok(p),
                false => crate::patch::from_dascore(&p),
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    python!(py, "daso3", "spool")?.call1((PyList::new(py, patches)?,))
}

/// Read a fiber file: natively where a kernel reads it, else by dascore.
/// See <https://dascore.org/api/dascore/io/core/read.html>.
#[pyfunction]
#[pyo3(signature = (path, file_format=None, file_version=None, time=None, distance=None, snap=None, **kwargs))]
#[expect(clippy::too_many_arguments)]
pub fn read<'py>(
    py: Python<'py>,
    path: Bound<'py, PyAny>,
    file_format: Option<Bound<'py, PyAny>>,
    file_version: Option<Bound<'py, PyAny>>,
    time: Option<Bound<'py, PyAny>>,
    distance: Option<Bound<'py, PyAny>>,
    snap: Option<Bound<'py, PyAny>>,
    kwargs: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let none = || py.None().into_bound(py);
    let all = kwargs.unwrap_or_else(|| PyDict::new(py)).copy()?;
    all.set_item("time", time.unwrap_or_else(none))?;
    all.set_item("distance", distance.unwrap_or_else(none))?;
    all.set_item("snap", snap.unwrap_or_else(none))?;
    let (format, version) = format_of(
        py,
        &path,
        file_format.unwrap_or_else(none),
        file_version.unwrap_or_else(none),
    )?;
    let spool = natively(py, || {
        python!(py, "dascore", "read")?.call((&path, format, version), Some(&all))
    })?;
    converted(py, &spool)
}

/// The format and version to read a path as: those given, else those
/// native detection finds, else none, for dascore to find.
fn format_of<'py>(
    py: Python<'py>,
    path: &Bound<'py, PyAny>,
    format: Bound<'py, PyAny>,
    version: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    if !super::switch::enabled(py)? || (format.is_truthy()? && version.is_truthy()?) {
        return Ok((format, version));
    }
    let source = python!(py, "dascore.utils.downloader", "resolve_example_uri")?.call1((path,))?;
    let Some(local) = local_file(&source)? else {
        return Ok((format, version));
    };
    let Some(file) = open(py, &local) else {
        return Ok((format, version));
    };
    let none = py.None().into_bound(py);
    Ok(match detect(py, &file, &local, &format, &version, &none)? {
        Detected::Format(f, v) => (
            f.into_pyobject(py)?.into_any(),
            v.into_pyobject(py)?.into_any(),
        ),
        Detected::Unknown => return Err(unknown(&source)?),
        Detected::Dascore => (format, version),
    })
}
