//! `get_format`: dascore's detection order, answered by the engine's
//! detectors where every reader tried before the answer is one it judges,
//! else dascore's `get_format` itself, so its answers, errors and warnings
//! are dascore's.

use std::path::PathBuf;
use std::sync::Arc;

use dasrust_core::io::detect::steps::{Found, Step, walk};
use dasrust_core::io::h5::File;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::{eligible, switch};

/// The local path a path names, after an examples:// name resolves; None
/// for a remote path or an open resource.
pub fn local_path(path: &Bound<'_, PyAny>) -> PyResult<Option<PathBuf>> {
    let py = path.py();
    let text = py.import("builtins")?.getattr("str")?;
    let path_like = path.is_instance(&text)? || path.hasattr("__fspath__")?;
    if !path_like || !crate::helpers::is_local_path(path)? {
        return Ok(None);
    }
    Ok(Some(crate::helpers::coerce_to_local_path(path)?.extract()?))
}

/// The local regular file a path names; None for anything else (a
/// directory, a remote path, an open resource), which dascore reads.
pub fn local_file(path: &Bound<'_, PyAny>) -> PyResult<Option<PathBuf>> {
    Ok(local_path(path)?.filter(|local| local.is_file()))
}

/// A file opened natively, or None where it is dascore's to open: an HDF5
/// file past a userblock or declined, or one that cannot be opened. With
/// what a kernel parsed of it before, where it is unchanged.
pub fn open(py: Python<'_>, local: &std::path::Path) -> Option<Arc<File>> {
    let opened = py.detach(|| super::PARSES.open(local));
    opened.ok().flatten().map(Arc::new)
}

/// What native detection made of a file.
pub enum Detected {
    /// A reader claimed it: its name and version.
    Format(String, String),
    /// No reader claims it.
    Unknown,
    /// dascore's to detect.
    Dascore,
}

/// Walk dascore's detection order over an open file.
pub fn detect<'py>(
    py: Python<'py>,
    file: &File,
    local: &std::path::Path,
    file_format: &Bound<'py, PyAny>,
    file_version: &Bound<'py, PyAny>,
    hint: &Bound<'py, PyAny>,
) -> PyResult<Detected> {
    let ext = local
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty());
    let manager = python!(py, "dascore.io", "FiberIO")?.getattr("manager")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("extension", ext)?;
    kwargs.set_item("fiber_io_hint", hint)?;
    kwargs.set_item("input_type", "file")?;
    let order = manager.call_method("yield_fiberio", (file_format, file_version), Some(&kwargs));
    // a format or version dascore does not know is dascore's to report
    let Ok(order) = order else {
        return Ok(Detected::Dascore);
    };
    let Ok(order) = order.try_iter() else {
        return Ok(Detected::Dascore);
    };
    for io in order {
        let Ok(io) = io else {
            return Ok(Detected::Dascore);
        };
        let step = eligible::step(&io)?;
        let found = py.detach(|| walk(file, std::slice::from_ref(&step)));
        match found {
            Found::Format(name, version) => return Ok(Detected::Format(name, version)),
            Found::Unknown => continue,
            Found::Dascore(_) => return Ok(Detected::Dascore),
        }
    }
    Ok(Detected::Unknown)
}

/// The engine's steps of dascore's detection order for files, asked of
/// dascore once per extension and hint rather than once per file.
#[derive(Default)]
pub struct Orders {
    known: Vec<Order>,
}

/// A file extension, the reader hinted, and the steps of the order; None
/// where the order is dascore's to walk.
type Order = (Option<String>, Option<Py<PyAny>>, Option<Vec<Step>>);

/// A file's extension, as detection orders know it.
pub fn extension(local: &std::path::Path) -> Option<String> {
    local
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
        .map(String::from)
}

/// Walk detection steps over an open file, the interpreter not needed.
pub fn walked(file: &File, steps: &[Step]) -> Detected {
    match walk(file, steps) {
        Found::Format(name, version) => Detected::Format(name, version),
        Found::Unknown => Detected::Unknown,
        Found::Dascore(_) => Detected::Dascore,
    }
}

impl Orders {
    /// Walk the detection order of a file of a scan, `hint` the readers its
    /// earlier files chose.
    pub fn detect(
        &mut self,
        py: Python<'_>,
        file: &File,
        local: &std::path::Path,
        hint: &Bound<'_, PyDict>,
    ) -> PyResult<Detected> {
        let found = match self.steps(py, extension(local), hint)? {
            Some(steps) => py.detach(|| walked(file, steps)),
            None => Detected::Dascore,
        };
        Ok(found)
    }

    /// The steps of the detection order of files of an extension, `hint`
    /// the readers a scan's earlier files chose; None where the order is
    /// dascore's to walk.
    pub fn steps(
        &mut self,
        py: Python<'_>,
        ext: Option<String>,
        hint: &Bound<'_, PyDict>,
    ) -> PyResult<Option<&[Step]>> {
        let hinted = hint.get_item("file")?;
        let same = |h: &Option<Py<PyAny>>| match (h, &hinted) {
            (None, None) => true,
            (Some(a), Some(b)) => a.is(b),
            _ => false,
        };
        let at = match self.known.iter().position(|(e, h, _)| *e == ext && same(h)) {
            Some(at) => at,
            None => {
                let steps = steps(py, ext.as_deref(), hint)?;
                let hinted = hinted.map(Bound::unbind);
                self.known.push((ext, hinted, steps));
                self.known.len() - 1
            }
        };
        Ok(self.known[at].2.as_deref())
    }
}

/// The engine's step for each reader of dascore's detection order for a
/// file, None where dascore cannot give the order.
fn steps(
    py: Python<'_>,
    ext: Option<&str>,
    hint: &Bound<'_, PyDict>,
) -> PyResult<Option<Vec<Step>>> {
    let manager = python!(py, "dascore.io", "FiberIO")?.getattr("manager")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("extension", ext)?;
    kwargs.set_item("fiber_io_hint", hint)?;
    kwargs.set_item("input_type", "file")?;
    let none = py.None();
    let order = manager.call_method("yield_fiberio", (&none, &none), Some(&kwargs));
    let Ok(order) = order.and_then(|o| o.try_iter()) else {
        return Ok(None);
    };
    let mut out = vec![];
    for io in order {
        let Ok(io) = io else {
            return Ok(None);
        };
        out.push(eligible::step(&io)?);
    }
    Ok(Some(out))
}

/// dascore's message for a file no reader claims, as `UnknownFiberFormatError`.
pub fn unknown(path: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    let py = path.py();
    let msg = format!("Could not determine file format of {}", path.str()?);
    Ok(crate::errors::dascore(py, "UnknownFiberFormatError", msg))
}

/// The file's format and version, as dascore's `get_format` gives them.
/// See <https://dascore.org/api/dascore/io/core/get_format.html>.
#[pyfunction]
#[pyo3(signature = (path, file_format=None, file_version=None, fiber_io_hint=None, **kwargs))]
pub fn get_format<'py>(
    py: Python<'py>,
    path: Bound<'py, PyAny>,
    file_format: Option<Bound<'py, PyAny>>,
    file_version: Option<Bound<'py, PyAny>>,
    fiber_io_hint: Option<Bound<'py, PyAny>>,
    kwargs: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let none = || crate::py::none(py);
    let (file_format, file_version) = (
        file_format.unwrap_or_else(none),
        file_version.unwrap_or_else(none),
    );
    let hint = fiber_io_hint.unwrap_or_else(none);
    let dascore = |path: &Bound<'py, PyAny>| {
        python!(py, "dascore", "get_format")?
            .call((path, &file_format, &file_version, &hint), kwargs.as_ref())
    };
    if !switch::enabled(py)? {
        return dascore(&path);
    }
    let path = python!(py, "dasrust._borrowed", "resolve_example_uri")?.call1((&path,))?;
    let Some(local) = local_file(&path)? else {
        return dascore(&path);
    };
    let Some(file) = open(py, &local) else {
        return dascore(&path);
    };
    match detect(py, &file, &local, &file_format, &file_version, &hint)? {
        Detected::Format(name, version) => Ok(PyTuple::new(py, [name, version])?.into_any()),
        Detected::Unknown => Err(unknown(&path)?),
        Detected::Dascore => dascore(&path),
    }
}

/// For the tests: what native detection makes of a path, without asking
/// dascore: `(name, version)`, `"unknown"`, or None where it is dascore's.
#[pyfunction]
#[pyo3(signature = (path, file_format=None, file_version=None, fiber_io_hint=None))]
pub fn native_format<'py>(
    py: Python<'py>,
    path: Bound<'py, PyAny>,
    file_format: Option<Bound<'py, PyAny>>,
    file_version: Option<Bound<'py, PyAny>>,
    fiber_io_hint: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let none = || crate::py::none(py);
    let Some(local) = local_file(&path)? else {
        return Ok(none());
    };
    let Some(file) = open(py, &local) else {
        return Ok(none());
    };
    let (f, v, h) = (
        file_format.unwrap_or_else(none),
        file_version.unwrap_or_else(none),
        fiber_io_hint.unwrap_or_else(none),
    );
    Ok(match detect(py, &file, &local, &f, &v, &h)? {
        Detected::Format(name, version) => PyTuple::new(py, [name, version])?.into_any(),
        Detected::Unknown => "unknown".into_pyobject(py)?.into_any(),
        Detected::Dascore => none(),
    })
}

/// For the tests: the names each detector checks, by the dascore constant
/// that states them.
#[pyfunction]
pub fn detector_names() -> std::collections::HashMap<String, Vec<(String, Vec<String>)>> {
    dasrust_core::io::detect::Detector::ALL
        .iter()
        .map(|d| {
            let names = d
                .names()
                .into_iter()
                .map(|(c, n)| (c.to_string(), n.iter().map(|x| x.to_string()).collect()))
                .collect();
            (format!("{d:?}"), names)
        })
        .collect()
}
