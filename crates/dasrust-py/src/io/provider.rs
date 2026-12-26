//! The engine's answers for dascore's built-in readers, through dascore's
//! `Readers`: a kernel's format check of a file, and its metadata and
//! arrays where `FiberIO.read` prepares a read and `FiberIO.scan` reads the
//! metadata. dascore's own `read`, `scan` and spool reads run under them, so
//! their walk, selection, validation, ids and errors are dascore's and the
//! engine reads the files.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use dasrust_core::io::detect::steps::{Found, walk};
use dasrust_core::io::h5::File;
use dasrust_core::lazy::recipe::Recipe;
use dasrust_core::lazy::source::{OnChange, Source, Stored};
use dasrust_core::pool::locked;
use dasrust_core::values::CoordDType;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::format::{Detected, Orders, detect, local_file, local_path, open, unknown};
use super::{eligible, kernel_io, meta, natives, switch};
use crate::convert::dtype_in;

/// The file the last manager asked about holds, by the manager and the
/// path, opened natively once while dascore asks each reader in turn and
/// then reads it.
static OPENED: Mutex<Option<Opened>> = Mutex::new(None);

type Opened = (Py<PyAny>, Option<PathBuf>, Option<Arc<File>>);

/// The local file a resource manager holds a path of; None for an open
/// resource, which is dascore's to read as it is.
fn path_of(manager: &Bound<'_, PyAny>) -> PyResult<Option<PathBuf>> {
    local_file(&source_of(manager)?)
}

fn source_of<'py>(manager: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let source = manager.getattr("source")?;
    python!(manager.py(), "dasrust._borrowed", "resolve_example_uri")?.call1((source,))
}

/// The file a manager holds, opened natively once for every question
/// about it.
fn file_of(manager: &Bound<'_, PyAny>) -> PyResult<Option<Arc<File>>> {
    let py = manager.py();
    if let Some((held, _, file)) = locked(&OPENED).as_ref()
        && held.is(manager)
    {
        return Ok(file.clone());
    }
    let path = path_of(manager)?;
    let known = match locked(&OPENED).as_ref() {
        Some((_, held, file)) if path.is_some() && *held == path => Some(file.clone()),
        _ => None,
    };
    let file = match (known, &path) {
        (Some(file), _) => file,
        (None, Some(local)) => open(py, local),
        (None, None) => None,
    };
    // what it replaces is dropped with the lock released: dropping a manager
    // runs Python, which may read again
    let replaced = locked(&OPENED).replace((manager.clone().unbind(), path, file.clone()));
    drop(replaced);
    Ok(file)
}

/// Detection orders, asked of dascore once per extension and hint while
/// the engine answers.
static ORDERS: Mutex<Option<Orders>> = Mutex::new(None);

/// The format and version of what a manager holds, as `get_format` finds
/// them, walking dascore's detection order natively; None where the walk
/// is dascore's.
#[pyfunction]
#[pyo3(signature = (manager, file_format=None, file_version=None, fiber_io_hint=None))]
fn reader_format<'py>(
    manager: &Bound<'py, PyAny>,
    file_format: Option<Bound<'py, PyAny>>,
    file_version: Option<Bound<'py, PyAny>>,
    fiber_io_hint: Option<Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let py = manager.py();
    let (Some(path), Some(file)) = (path_of(manager)?, file_of(manager)?) else {
        return Ok(None);
    };
    let none = || crate::py::none(py);
    let hint = match fiber_io_hint.filter(|h| !h.is_none()) {
        Some(h) => h.cast_into::<PyDict>()?,
        None => PyDict::new(py),
    };
    let detected = match (file_format.filter(|x| !x.is_none()), file_version) {
        (None, version) if version.as_ref().is_none_or(|v| v.is_none()) => {
            // taken while dascore is asked, so no lock is held over Python
            let mut orders = locked(&ORDERS).take().unwrap_or_default();
            let found = orders.detect(py, &file, &path, &hint);
            let replaced = locked(&ORDERS).replace(orders);
            drop(replaced);
            found?
        }
        (format, version) => detect(
            py,
            &file,
            &path,
            &format.unwrap_or_else(none),
            &version.unwrap_or_else(none),
            hint.as_any(),
        )?,
    };
    match detected {
        Detected::Format(name, version) => Ok(Some(PyTuple::new(py, [name, version])?)),
        Detected::Unknown => Err(unknown(&manager.getattr("source")?)?),
        Detected::Dascore => Ok(None),
    }
}

/// Whether the engine reads what a manager holds as this reader would:
/// the reader's kernel is the engine's and its detector claims the file.
#[pyfunction]
fn reader_reads(fiber_io: &Bound<'_, PyAny>, manager: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = fiber_io.py();
    if !kernel_io(fiber_io)? {
        return Ok(false);
    }
    let Some(file) = file_of(manager)? else {
        return Ok(false);
    };
    let step = eligible::step(fiber_io)?;
    let found = py.detach(|| walk(&file, std::slice::from_ref(&step)));
    Ok(matches!(found, Found::Format(..)))
}

/// What `FiberIO._prepare_read` gives for a file a kernel reads: its
/// patches' metadata (of `keys` only, where given) and a loader of their
/// arrays; None where it is the reader's own to read.
#[pyfunction]
fn reader_prepare<'py>(
    fiber_io: &Bound<'py, PyAny>,
    manager: &Bound<'py, PyAny>,
    snap: &Bound<'py, PyAny>,
    keys: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let py = fiber_io.py();
    if !kernel_io(fiber_io)? {
        return Ok(None);
    }
    let Some(file) = file_of(manager)? else {
        // dascore's miniSEED reader asks for pymseed before it opens the file
        if fiber_io.getattr("name")?.extract::<String>()? != "MSEED" {
            return Ok(None);
        }
        return match local_path(&source_of(manager)?)? {
            Some(path) if matches!(path.try_exists(), Ok(false)) => {
                let why = (2, "No such file or directory", path);
                Err(pyo3::exceptions::PyFileNotFoundError::new_err(why))
            }
            _ => Ok(None),
        };
    };
    let keys: HashSet<String> = keys
        .try_iter()?
        .map(|k| k?.extract())
        .collect::<PyResult<_>>()?;
    let wanted = (!keys.is_empty()).then_some(&keys);
    let Some(patches) = meta::metadata(py, fiber_io, &file, wanted, snap)? else {
        return Ok(None);
    };
    let reader: (String, String) = (
        fiber_io.getattr("name")?.extract()?,
        fiber_io.getattr("version")?.extract()?,
    );
    let mut arrays = vec![];
    let count = patches.len();
    for (index, patch) in patches.iter().enumerate() {
        let source = patch.getattr("_source")?;
        let (mut key, mut extent) = (String::new(), vec![]);
        if !source.is_none() {
            key = source.getattr("key")?.extract()?;
            extent = source.getattr("extent")?.extract()?;
        }
        if key.is_empty() && count > 1 {
            key = index.to_string();
        }
        if extent.is_empty() {
            extent = patch.getattr("shape")?.extract()?;
        }
        let np = crate::convert::numpy(py)?;
        let dtype = dtype_in(&np.getattr("dtype")?.call1((patch.getattr("dtype")?,))?)?;
        arrays.push((key, dtype, extent));
    }
    let loader = Loader {
        file,
        reader,
        arrays,
    };
    let patches = PyList::new(py, patches)?;
    Ok(Some(PyTuple::new(
        py,
        [patches.into_any(), Bound::new(py, loader)?.into_any()],
    )?))
}

/// The loader of a file's arrays `FiberIO.read` asks for by window and
/// key, each filled by the engine as it is asked for.
#[pyclass(frozen, module = "dasrust._engine")]
struct Loader {
    file: Arc<File>,
    reader: (String, String),
    /// Each array's key, dtype and stored extent.
    arrays: Vec<(String, CoordDType, Vec<i64>)>,
}

#[pymethods]
impl Loader {
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        requests: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let readers = natives(py, [(&*self.reader.0, &*self.reader.1)])?;
        readers.hold(self.file.clone());
        let mut out = vec![];
        for request in requests.try_iter()? {
            let request = request?;
            let key: String = request.get_item(1)?.extract()?;
            let Some((_, dtype, extent)) = self.arrays.iter().find(|a| a.0 == key) else {
                let msg = format!("no array of key {key:?} in {}", self.file.path.display());
                return Err(pyo3::exceptions::PyKeyError::new_err(msg));
            };
            let given: Vec<Option<(i64, i64)>> = request.get_item(0)?.extract()?;
            let windows: Vec<(i64, i64)> = extent
                .iter()
                .enumerate()
                .map(|(axis, &n)| given.get(axis).copied().flatten().unwrap_or((0, n)))
                .collect();
            let stored = Stored {
                path: self.file.path.to_string_lossy().as_ref().into(),
                format: self.reader.0.as_str().into(),
                version: self.reader.1.as_str().into(),
                key: key.as_str().into(),
                origin_id: "".into(),
                dtype: dtype.clone(),
                layout: None,
                stat: Some(self.file.stat),
                on_change: OnChange::Refuse,
                plain: None,
            };
            let recipe = Recipe::of_source(
                Source::Stored(stored),
                windows.iter().map(|(a, z)| z - a).collect(),
                windows.iter().map(|w| w.0).collect(),
                extent.clone(),
            );
            out.push(crate::lazy::filled_with(py, &recipe, &readers)?);
        }
        Ok(out)
    }
}

/// dascore's `Readers` of the engine's answers, made once.
fn readers(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static READERS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let made = READERS.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        let format = wrap_pyfunction!(reader_format, py)?;
        let prepare = wrap_pyfunction!(reader_prepare, py)?;
        let reads = wrap_pyfunction!(reader_reads, py)?;
        Ok(python!(py, "dascore.extensions", "Readers")?
            .call1((format, prepare, reads))?
            .unbind())
    })?;
    Ok(made.bind(py))
}

/// `body` run with the engine answering for dascore's built-in readers,
/// unless native readers are switched off.
pub fn natively<'py, T>(py: Python<'py>, body: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    if !switch::enabled(py)? {
        return body();
    }
    let context = python!(py, "dascore.extensions", "reading_with")?.call1((readers(py)?,))?;
    let out = crate::py::within(&context, |_| body());
    // nothing is held past the reads asked of it
    let (opened, orders) = (locked(&OPENED).take(), locked(&ORDERS).take());
    drop((opened, orders));
    out
}
