//! `Spool.indexer`: what keeps a directory spool's index current, over
//! daso3's index.

use std::sync::Arc;

use daso3_core::index::base::Directory;
use pyo3::prelude::*;

use super::{Source, directory, host, state};
use crate::errors::to_py;
use crate::py::Maybe;

/// A directory's index as its spools share it: where the index and the
/// files are, the decode it reads them under, and its update.
///
/// See <https://dascore.org/api/dascore/io/index/indexer/DBDirectoryIndexer.html>.
#[pyclass(frozen, module = "daso3._engine")]
pub struct DirectoryIndexer {
    dir: Arc<Directory>,
}

#[pymethods]
impl DirectoryIndexer {
    /// The indexed directory.
    #[getter]
    fn path<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        python!(py, "pathlib", "Path")?.call1((&self.dir.root,))
    }

    /// The index file.
    #[getter]
    fn index_path<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        python!(py, "pathlib", "Path")?.call1((self.dir.path(),))
    }

    /// The dimensions the files are read on a grid, as `read` takes them.
    #[getter]
    fn snap<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        host::snap_of(py, &self.dir)
    }

    /// The `max_shift` the files are read under.
    #[getter]
    fn max_shift(&self) -> f64 {
        self.dir.decode.1
    }

    /// Update the index: scan new and changed files, drop removed ones.
    #[pyo3(signature = (paths = None, progress = Maybe::Omitted, *, client = None, retry_unreadable = false, on_error = Maybe::Omitted))]
    fn update<'py>(
        slf: &Bound<'py, Self>,
        paths: Option<Bound<'py, PyAny>>,
        progress: Maybe<'py>,
        client: Option<Bound<'py, PyAny>>,
        retry_unreadable: bool,
        on_error: Maybe<'py>,
    ) -> PyResult<Bound<'py, Self>> {
        let dir = &slf.get().dir;
        directory::update_index(
            slf.py(),
            dir,
            paths,
            progress,
            client,
            retry_unreadable,
            on_error,
        )?;
        Ok(slf.clone())
    }

    /// Run the first update where it never ran; true where it ran.
    fn ensure_updated(&self, py: Python<'_>) -> PyResult<bool> {
        directory::ensure(py, &self.dir)
    }

    /// Close the index file; the spools of it then refuse to read it.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.dir.close().map_err(|e| to_py(py, e, None))
    }

    /// A deep copy is the indexer itself, as views share its index.
    fn __deepcopy__<'py>(slf: &Bound<'py, Self>, _memo: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf.clone()
    }

    /// Another indexer of the same index.
    fn __copy__(&self) -> DirectoryIndexer {
        DirectoryIndexer {
            dir: self.dir.clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!("DirectoryIndexer managing: {}", self.dir.root.display())
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

/// The indexer of a directory spool and its views; None for any other.
#[pyfunction]
pub fn spool_indexer<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = spool.py();
    let s = state(spool)?;
    let s = s.get();
    let Source::Directory(dir) = &s.source else {
        return Ok(None);
    };
    if dir.file.is_some() || dir.read_only() {
        return Ok(None);
    }
    if let Some(made) = s.indexer.get() {
        return Ok(Some(made.bind(py).clone()));
    }
    let made = Py::new(py, DirectoryIndexer { dir: dir.clone() })?.into_any();
    Ok(Some(s.indexer.get_or_init(|| made).bind(py).clone()))
}
