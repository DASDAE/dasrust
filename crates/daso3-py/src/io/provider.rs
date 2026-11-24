//! The engine's answers for dascore's built-in readers, through dascore's
//! `Readers` hook: a kernel's format check of a file, its metadata and
//! arrays where `FiberIO.read` prepares a read and `FiberIO.scan` reads the
//! metadata, and the ids and sources `_stamp_source_ids` stamps on them.
//! dascore's own `read`, `scan` and spool reads run under it, so their
//! walk, selection, validation and errors are dascore's and the engine
//! reads the files.

use std::cell::RefCell;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use daso3_core::coords::numeric::CoordDType;
use daso3_core::io::detect::steps::{Found, walk};
use daso3_core::io::h5::File;
use daso3_core::io::kernels::found::Named;
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::{OnChange, Source, Stored};
use daso3_core::pool::locked;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};

use super::format::{Detected, Orders, detect, local_file, open, unknown};
use super::{eligible, ingest, kernel_io, meta, natives, stamp, switch};
use crate::convert::dtype_in;

/// The file the last manager asked about holds, by the manager and the
/// path, opened natively once while dascore asks each reader in turn and
/// then reads it.
static OPENED: Mutex<Option<Opened>> = Mutex::new(None);

type Opened = (Py<PyAny>, Option<PathBuf>, Option<Arc<File>>);

/// The local file a resource manager holds a path of; None for an open
/// resource, which is dascore's to read as it is.
fn path_of(manager: &Bound<'_, PyAny>) -> PyResult<Option<PathBuf>> {
    let py = manager.py();
    let source = manager.getattr("source")?;
    let source =
        python!(py, "dascore.utils.downloader", "resolve_example_uri")?.call1((source,))?;
    local_file(&source)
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

thread_local! {
    /// The patches the engine prepared last on this thread, for their
    /// stamp: each with what names its data, the source their manager held,
    /// the file and the reader.
    static PREPARED: RefCell<Option<Prepared>> = const { RefCell::new(None) };
}

struct Prepared {
    patches: Vec<(Py<PyAny>, Named)>,
    source: Py<PyAny>,
    file: Arc<File>,
    reader: (String, String),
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
    let none = || py.None().into_bound(py);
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
        return Ok(None);
    };
    let keys: HashSet<String> = keys
        .try_iter()?
        .map(|k| k?.extract())
        .collect::<PyResult<_>>()?;
    let wanted = (!keys.is_empty()).then_some(&keys);
    let Some(made) = meta::metadata(py, fiber_io, &file, wanted, snap)? else {
        return Ok(None);
    };
    let reader: (String, String) = (
        fiber_io.getattr("name")?.extract()?,
        fiber_io.getattr("version")?.extract()?,
    );
    let prepared = Prepared {
        patches: made
            .iter()
            .map(|(p, s)| (p.clone().unbind(), s.clone()))
            .collect(),
        source: manager.getattr("source")?.unbind(),
        file: file.clone(),
        reader: reader.clone(),
    };
    // what it replaces is dropped after the borrow, as dropping runs Python
    let replaced = PREPARED.with_borrow_mut(|held| held.replace(prepared));
    drop(replaced);
    let patches: Vec<_> = made.into_iter().map(|(p, _)| p).collect();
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
#[pyclass(frozen, module = "daso3._engine")]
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

/// What `_stamp_source_ids` makes of the patches the engine prepared last,
/// with the stat it took opening their file: the ids an update stamps, the
/// attrs validated as there and the source of each whole stored array;
/// None for any other patches, which are dascore's to stamp.
#[pyfunction]
#[expect(clippy::too_many_arguments)]
fn reader_stamp<'py>(
    patches: Vec<Bound<'py, PyAny>>,
    file_format: &str,
    file_version: &str,
    source: &Bound<'py, PyAny>,
    indices: Vec<usize>,
    describe: bool,
    snap: &Bound<'py, PyAny>,
    default_snap: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let py = source.py();
    let Some(prepared) = PREPARED.with_borrow_mut(Option::take) else {
        return Ok(None);
    };
    let file = &prepared.file;
    let reader = (prepared.reader.0.as_str(), prepared.reader.1.as_str());
    let ours = describe
        && reader == (file_format, file_version)
        && prepared.source.bind(py).is(source)
        && patches.len() == prepared.patches.len()
        && patches
            .iter()
            .zip(&prepared.patches)
            .all(|(a, (b, _))| a.is(b));
    let reload = python!(py, "dascore.io.core", "_get_reloadable_source_path")?;
    let path = match ours {
        true => reload.call1((source,))?.str()?.to_string(),
        false => String::new(),
    };
    if path.is_empty() {
        return Ok(None);
    }
    let ids_kept = python!(py, "dascore.utils.identity", "ids_enabled")?
        .call0()?
        .is_truthy()?;
    let default = ingest::snap_names(default_snap)?;
    let snap = match snap.is_none() {
        true => default.clone(),
        false => ingest::snap_names(snap)?,
    };
    let max_shift = meta::max_shift(py)?.0;
    let class = python!(py, "daso3.core.patch", "PatchMeta")?;
    let mut out = vec![];
    for index in indices {
        let (patch, named) = (&patches[index], &prepared.patches[index].1);
        let attrs = patch.getattr("attrs")?;
        let stated = stamp::Stated::of(&attrs)?;
        let ids = match ids_kept {
            true => {
                let at = (index, (&snap, &default), max_shift);
                Some(stamp::ids(
                    &stamp::Place::of(file),
                    reader,
                    named.key(),
                    &stated,
                    at,
                ))
            }
            false => None,
        };
        let attrs = stamp::attrs(attrs, ids.as_ref(), &stated)?;
        let data_id = ids.map_or(String::new(), |x| x.data_id);
        let (shape, dtype): (Vec<i64>, _) =
            (patch.getattr("shape")?.extract()?, patch.getattr("dtype")?);
        let at = (index, patches.len());
        let source = stamp::source(
            py,
            (file, reader),
            &path,
            named,
            at,
            (&shape, &dtype),
            &data_id,
        )?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("coords", patch.getattr("coords")?)?;
        kwargs.set_item("attrs", attrs)?;
        kwargs.set_item("dtype", dtype)?;
        kwargs.set_item("source", source)?;
        out.push(class.call((), Some(&kwargs))?);
    }
    Ok(Some(out))
}

/// The snap a native built-in class reads with unless told otherwise, as
/// its own metadata method states it, whatever replaces the method, in a
/// 1-tuple; None for any other class.
#[pyfunction]
fn reader_default_snap<'py>(cls: &Bound<'py, PyType>) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let py = cls.py();
    match eligible::native_snap(cls)? {
        Some(snap) => Ok(Some(PyTuple::new(py, [eligible::snap_object(py, snap)?])?)),
        None => Ok(None),
    }
}

/// dascore's `Readers` of the engine's answers, made once.
fn readers(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static READERS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let made = READERS.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        let format = wrap_pyfunction!(reader_format, py)?;
        let prepare = wrap_pyfunction!(reader_prepare, py)?;
        let snap = wrap_pyfunction!(reader_default_snap, py)?;
        let reads = wrap_pyfunction!(reader_reads, py)?;
        let stamp = wrap_pyfunction!(reader_stamp, py)?;
        Ok(python!(py, "dascore.core.provider", "Readers")?
            .call1((format, prepare, snap, reads, stamp))?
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
    let context = python!(py, "dascore.core.provider", "reading_with")?.call1((readers(py)?,))?;
    let out = crate::py::within(&context, |_| body());
    // nothing is held past the reads asked of it
    let (opened, orders) = (locked(&OPENED).take(), locked(&ORDERS).take());
    let prepared = PREPARED.with_borrow_mut(Option::take);
    drop((opened, orders, prepared));
    out
}
