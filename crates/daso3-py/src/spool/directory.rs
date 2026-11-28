//! Spools of a directory and of one file, and `update`: the engine walks,
//! diffs and writes, and the host scans through dascore's readers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use daso3_core::catalog::view::{Spec, View};
use daso3_core::index::base::{Directory, Standing};
use daso3_core::index::conn::Fresh;
use daso3_core::index::records::Source as Record;
use daso3_core::index::schema::INDEX_NAME;
use daso3_core::index::update::{self, Update};
use daso3_core::index::{ingest, order, write};
use daso3_core::values::text::py_float;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use super::host::{PyHost, record};
use super::{Source, State, spool_of, state};
use crate::errors::{dascore, to_py};
use crate::py::Maybe;

/// dascore's `max_shift` setting.
fn max_shift(py: Python<'_>) -> PyResult<f64> {
    python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("max_shift")?
        .extract()
}

/// The index file of a directory, by dascore's rules.
pub(super) fn index_path(py: Python<'_>, root: &Path) -> PyResult<PathBuf> {
    let expected = root.join(INDEX_NAME);
    let unit = python!(py, "dascore.io.index.indexer", "is_directory_format")?
        .call1((root,))?
        .is_truthy()?;
    if !unit && expected.exists() {
        return Ok(expected);
    }
    let map_dir = python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("directory_index_map_dir")?;
    let mapped = python!(py, "dascore.io.index.indexer", "_get_mapped_index_path")?
        .call1((root, &map_dir))?;
    // a mapped index an older dascore kept in another format is replaced
    let foreign = python!(py, "dascore.io.index.indexer", "DBDirectoryIndexer")?
        .getattr("_is_legacy_or_foreign_index")?;
    if !mapped.is_none() && !foreign.call1((&mapped,))?.is_truthy()? {
        return mapped.extract();
    }
    let writable = python!(py, "dascore.utils.paths", "directory_writable")?
        .call1((root,))?
        .is_truthy()?;
    if unit || !writable {
        let digest: String = python!(py, "dascore.io.index.indexer", "_path_digest")?
            .call1((root,))?
            .extract()?;
        let map: PathBuf = map_dir.extract()?;
        std::fs::create_dir_all(&map)?;
        return Ok(map.join(format!("_dascore_index_{digest}.sqlite3")));
    }
    Ok(expected)
}

/// The JSON an index records a snap as (`snap_text`).
pub fn snap_text(snap: &Bound<'_, PyAny>) -> PyResult<String> {
    python!(snap.py(), "dascore.io.index.indexer", "snap_text")?
        .call1((snap,))?
        .extract()
}

/// A spool over a directory's index, kept at `index` where given (and
/// recorded in the index map, as dascore's indexer records a custom one),
/// its files read under `snap`; the index is brought up to date when its
/// rows are first read, as dascore's is.
pub fn directory_spool<'py>(
    cls: &Bound<'py, PyAny>,
    root: PathBuf,
    index: Option<&Bound<'py, PyAny>>,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let path = match index {
        Some(given) => {
            let given = python!(py, "pathlib", "Path")?
                .call1((given,))?
                .call_method0("absolute")?;
            let map_dir = python!(py, "dascore", "get_config")?
                .call0()?
                .getattr("directory_index_map_dir")?;
            python!(py, "dascore.io.index.indexer", "_set_mapped_index_path")?
                .call1((&root, &given, map_dir))?;
            given.extract()?
        }
        None => index_path(py, &root)?,
    };
    let version: String = python!(py, "dascore", "__version__")?.extract()?;
    let shift = max_shift(py)?;
    let text = snap_text(snap)?;
    let fresh = Fresh {
        version: &version,
        snap: &text,
        max_shift: shift,
    };
    let dir = py
        .detach(|| Directory::open(&root, &path, false, &fresh))
        .map_err(|e| to_py(py, e, None))?;
    let mut host = PyHost::new(py, shift);
    update::check_decode(&dir, &mut host).map_err(|e| to_py(py, e, None))?;
    let dir = Arc::new(dir);
    let view = View::new(dir.clone(), Spec::default());
    let state = State::new(
        view,
        Source::Directory(dir.clone()),
        PyTuple::empty(py).unbind(),
    );
    state.hold_resolver(py, &dir, snap)?;
    let out = spool_of_class(cls, state)?;
    // filled once, on opening, so removing it sticks
    out.setattr("_inventory", super::inventory::blessed(&out, false)?)?;
    Ok(out)
}

fn spool_of_class<'py>(cls: &Bound<'py, PyAny>, state: State) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let out = python!(py, "builtins", "object")?.call_method1("__new__", (cls,))?;
    out.setattr(pyo3::intern!(py, "_state"), Bound::new(py, state)?)?;
    Ok(out)
}

/// Bring a directory's index up to date where its first update never ran;
/// true where one ran. One thread runs it, and the others wait for it with
/// the interpreter released.
pub fn ensure(py: Python<'_>, dir: &Directory) -> PyResult<bool> {
    if dir.file.is_some() || dir.standing().initial_done {
        return Ok(false);
    }
    let _syncing = dir
        .syncing
        .lock_py_attached(py)
        .unwrap_or_else(|e| e.into_inner());
    let mut host = PyHost::of(py, dir)?;
    update::ensure_updated(dir, &mut host).map_err(|e| to_py(py, e, None))
}

/// The scopes an update names: each path, and how its object shows it.
/// An object that is no path is refused as joining it to one refuses it.
fn scopes<'py>(root: &Path, paths: Bound<'py, PyAny>) -> PyResult<Vec<(String, String)>> {
    let py = paths.py();
    let path_like = python!(py, "os", "PathLike")?;
    let single = paths.is_instance_of::<PyString>() || paths.is_instance(path_like)?;
    let items: Vec<Bound<'py, PyAny>> = if single {
        vec![paths]
    } else {
        paths.try_iter()?.collect::<PyResult<_>>()?
    };
    let base = python!(py, "pathlib", "Path")?.call1((root,))?;
    let fspath = python!(py, "os", "fspath")?;
    let text = python!(py, "builtins", "str")?;
    items
        .iter()
        .map(|one| {
            if !(one.is_instance_of::<PyString>() || one.is_instance(path_like)?) {
                base.div(one)?;
            }
            Ok((
                fspath.call1((one,))?.extract()?,
                text.call1((one,))?.extract()?,
            ))
        })
        .collect()
}

/// A spool over one file, scanned now into an index of its own in memory,
/// as the format and version `found` name it, its patches read under
/// `snap`.
pub fn file_spool<'py>(
    cls: &Bound<'py, PyAny>,
    path: &Bound<'py, PyAny>,
    found: (String, String),
    snap: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let exists = path.call_method0("exists")?.is_truthy()?;
    if !exists {
        return Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
            "{} does not exist",
            path.str()?
        )));
    }
    let (format, version) = found;
    let paths = py.import("dascore.utils.paths")?;
    // a remote file is named by its URI and read through dascore
    let remote = !paths
        .getattr("is_local_path")?
        .call1((path,))?
        .is_truthy()?;
    let local: PathBuf = match remote {
        true => PathBuf::from(path.str()?.extract::<String>()?),
        false => paths
            .getattr("coerce_to_local_path")?
            .call1((path,))?
            .extract()?,
    };
    // measured around the scan, so a source replaced meanwhile is left
    // unmeasured rather than promised
    let stats = python!(py, "dascore.io.index.indexer", "scan_unit_stats")?;
    let measure = |local: &PathBuf| -> PyResult<(Option<i64>, Option<i64>)> {
        match remote {
            true => Ok((None, None)),
            false => stats.call1((local,))?.extract(),
        }
    };
    let before = measure(&local)?;
    // a kernel reads a local file under its format's default snap
    let native = match snap.is_none() && !remote {
        true => crate::io::ingest::file_record(py, path, &local, &format, &version)?,
        false => None,
    };
    let summaries = match &native {
        Some(_) => None,
        None => {
            let kwargs = PyDict::new(py);
            kwargs.set_item("file_format", &format)?;
            kwargs.set_item("file_version", &version)?;
            kwargs.set_item("progress", py.None())?;
            kwargs.set_item("snap", snap)?;
            Some(python!(py, "dascore", "scan")?.call((path,), Some(&kwargs))?)
        }
    };
    let after = measure(&local)?;
    let measured = match before {
        (Some(m), Some(s)) if before == after => Some((m, s)),
        _ => None,
    };
    let records: Vec<Record> = match (native, &summaries) {
        (Some(mut made), _) => {
            (made.mtime_ns, made.size_bytes) = (measured.map(|x| x.0), measured.map(|x| x.1));
            vec![made]
        }
        (None, Some(summaries)) => {
            let mtimes = PyDict::new(py);
            let sizes = PyDict::new(py);
            if let Some((m, s)) = measured {
                let key = python!(py, "builtins", "str")?.call1((&local,))?;
                mtimes.set_item(&key, m)?;
                sizes.set_item(&key, s)?;
            }
            let kwargs = PyDict::new(py);
            kwargs.set_item("mtimes_ns", mtimes)?;
            kwargs.set_item("sizes_bytes", sizes)?;
            python!(py, "dascore.io.index.ingest", "summaries_to_records")?
                .call((summaries,), Some(&kwargs))?
                .try_iter()?
                .map(|r| record(&r?))
                .collect::<PyResult<_>>()?
        }
        (None, None) => unreachable!("scanned where not made natively"),
    };
    let shift = max_shift(py)?;
    let version_text: String = python!(py, "dascore", "__version__")?.extract()?;
    let text = snap_text(snap)?;
    let fresh = Fresh {
        version: &version_text,
        snap: &text,
        max_shift: shift,
    };
    let root = local.parent().map_or_else(PathBuf::new, Path::to_path_buf);
    let mut dir = Directory::open(&root, Path::new(":memory:"), false, &fresh)
        .map_err(|e| to_py(py, e, None))?;
    dir.file = Some((local.clone(), format.clone(), version.clone()));
    let mut host = PyHost::new(py, shift);
    let stored = dir
        .read(write::stored_units)
        .map_err(|e| to_py(py, e, None))?;
    let plan = ingest::plan_units(
        records
            .iter()
            .flat_map(|s| &s.patches)
            .flat_map(|p| &p.attrs),
        &stored,
        &mut host,
    )
    .map_err(|e| to_py(py, e, None))?;
    dir.write(|c| {
        write::write(c, &records, &plan, 0)?;
        order::renumber(c).map(|_| ())
    })
    .map_err(|e| to_py(py, e, None))?;
    dir.set_standing(Standing {
        initial_done: true,
        reset: false,
    });
    // each source read under the snap given, else its format's default
    let snaps = PyDict::new(py);
    for record in &records {
        let io = crate::io::fiberio(py, &record.format, &record.version)?;
        let read = match snap.is_none() {
            true => crate::io::eligible::default_snap(&io)?,
            false => snap.clone(),
        };
        snaps.set_item(&record.path, read)?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("snaps", snaps)?;
    if remote {
        // loads open the path given, its storage options with it, and the
        // file keeps it while it holds no patch
        let upaths = PyDict::new(py);
        upaths.set_item(local.to_string_lossy(), path)?;
        for record in &records {
            upaths.set_item(&record.path, path)?;
        }
        kwargs.set_item("upaths", upaths)?;
    }
    let resolver =
        python!(py, "dascore.io.index.catalog", "FileResolver")?.call((), Some(&kwargs))?;
    let dir = Arc::new(dir);
    let view = View::new(dir.clone(), Spec::default());
    let state = State::new(view, Source::Directory(dir), PyTuple::empty(py).unbind());
    let _ = state.resolver.set(resolver.unbind());
    spool_of_class(cls, state)
}

/// Get the files a directory spool's index walked but got no patches from.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#get_unread_sources>.
#[pyfunction]
pub fn spool_unread_sources<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let py = spool.py();
    let s = state(spool)?;
    let Source::Directory(dir) = &s.get().source else {
        return Ok(PyList::empty(py));
    };
    if dir.file.is_some() {
        return Ok(PyList::empty(py));
    }
    ensure(py, dir)?;
    let stored = dir.unread_sources().map_err(|e| to_py(py, e, None))?;
    // a read-only index's rows resolve against its root as a UPath
    let root = match dir.read_only() {
        true => python!(py, "dascore.utils.paths", "coerce_to_upath")?.call1((&dir.root,))?,
        false => python!(py, "pathlib", "Path")?.call1((&dir.root,))?,
    };
    let paths = stored.iter().map(|p| root.div(p.as_str()));
    PyList::new(py, paths.collect::<PyResult<Vec<_>>>()?)
}

/// A read-only spool over an index another update built, its rows read
/// from `root` (the index's folder by default) under `snap`, which with
/// dascore's `max_shift` must be what the index records.
pub fn read_only<'py>(
    cls: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
    root: Option<&Bound<'py, PyAny>>,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let paths = py.import("dascore.utils.paths")?;
    let index = paths.getattr("coerce_to_upath")?.call1((index,))?;
    let local = paths.getattr("is_local_path")?;
    let root = match root {
        Some(root) => root.clone(),
        None => index.getattr("parent")?,
    };
    if !(local.call1((&index,))?.is_truthy()? && local.call1((&root,))?.is_truthy()?) {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "daso3's spool does not open remote indexes.",
        ));
    }
    let to_local = paths.getattr("coerce_to_local_path")?;
    let root: PathBuf = to_local
        .call1((&root,))?
        .call_method0("absolute")?
        .extract()?;
    let index = to_local.call1((&index,))?.call_method0("absolute")?;
    let file: PathBuf = index.extract()?;
    if !file.is_file() {
        return Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
            "Spool index {} does not exist",
            index.str()?
        )));
    }
    let version: String = python!(py, "dascore", "__version__")?.extract()?;
    let (text, shift) = (snap_text(snap)?, max_shift(py)?);
    let fresh = Fresh {
        version: &version,
        snap: &text,
        max_shift: shift,
    };
    let dir = py
        .detach(|| Directory::open(&root, &file, true, &fresh))
        .map_err(|e| to_py(py, e, None))?;
    let meta = dir.metadata().map_err(|e| to_py(py, e, None))?;
    if meta.last_indexed_ns <= 0 {
        let msg = format!(
            "The read-only index {} has not completed its first update.",
            index.str()?
        );
        return Err(dascore(py, "InvalidIndexError", msg));
    }
    let same = meta.snap.as_deref() == Some(text.as_str()) && meta.max_shift == Some(shift);
    if !same {
        let msg = format!(
            "The read-only index {} was scanned with snap={} and max_shift={}, but was \
             opened with snap={text} and max_shift={}; open it with the values it records.",
            index.str()?,
            meta.snap.as_deref().unwrap_or("None"),
            meta.max_shift.map_or("None".to_string(), py_float),
            py_float(shift)
        );
        return Err(dascore(py, "ParameterError", msg));
    }
    dir.set_standing(Standing {
        initial_done: true,
        reset: false,
    });
    let dir = Arc::new(dir);
    let view = View::new(dir.clone(), Spec::default());
    let state = State::new(
        view,
        Source::Directory(dir.clone()),
        PyTuple::empty(py).unbind(),
    );
    state.hold_resolver(py, &dir, snap)?;
    spool_of_class(cls, state)
}

/// The refusal of an update of a spool an operation made.
const DERIVED: &str = "update() is only allowed on a root spool; this spool is the result of \
                       an operation (select/slice/sort/chunk/combine). Update the root spool \
                       and re-apply the operations, e.g. root = root.update(); view = \
                       root.select(...).";

/// Whether a spec composes anything over its base.
fn derived(spec: &Spec) -> bool {
    !spec.preds.is_empty() || !spec.log.is_empty() || spec.order.is_some() || spec.ids.is_some()
}

/// Updates the contents of the spool, return the updated spool.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#update>.
#[pyfunction]
#[pyo3(signature = (spool, progress = Maybe::Omitted, *, client = None, paths = None, retry_unreadable = false, on_error = Maybe::Omitted))]
pub fn spool_update<'py>(
    spool: &Bound<'py, PyAny>,
    progress: Maybe<'py>,
    client: Option<Bound<'py, PyAny>>,
    paths: Option<Bound<'py, PyAny>>,
    retry_unreadable: bool,
    on_error: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    let s = s.get();
    if matches!(&s.source, Source::Directory(dir) if dir.read_only()) {
        return Err(dascore(
            py,
            "InvalidSpoolError",
            "A read-only spool cannot update; update its index where the data is local, then \
             reopen it.",
        ));
    }
    if derived(&s.view.spec) {
        return Err(dascore(py, "InvalidSpoolError", DERIVED));
    }
    let dir = match &s.source {
        Source::Directory(dir) => dir,
        // in-memory contents are current; a union or a plan is computed
        Source::Live(_) => return Ok(spool.clone()),
        Source::Union(_) | Source::Plan(_) => {
            return Err(dascore(py, "InvalidSpoolError", DERIVED));
        }
    };
    if let Some((file, format, version)) = &dir.file {
        let io = crate::io::fiberio(py, format, version)?;
        let path = file_path(py, s, dir, file)?;
        if let Some(index) = io.getattr_opt("index")? {
            index.call1((&path,))?;
        }
        // sniffed again: the file may now hold another version
        let cls = spool.get_type();
        let found = crate::io::format::get_format(py, path.clone(), None, None, None, None)?;
        let snap = super::host::snap_of(py, dir)?;
        let fresh = file_spool(cls.as_any(), &path, found.extract()?, &snap)?;
        // a new spool of the file, which says again what goes undescribed
        let fresh = super::keep(spool, fresh)?;
        fresh.setattr("_warned_unresolved", false)?;
        return Ok(fresh);
    }
    update_index(py, dir, paths, progress, client, retry_unreadable, on_error)?;
    let view = View::new(s.view.base.clone(), Spec::default());
    let mut fresh = State::new(view, s.source.clone_ref(py), PyTuple::empty(py).unbind());
    let _ = s
        .resolver
        .get()
        .map(|r| fresh.resolver.set(r.clone_ref(py)));
    fresh.indexer = s.indexer.clone();
    spool_of(spool, fresh)
}

/// Bring a directory's index up to date: the update `Spool.update` and its
/// indexer's run.
pub fn update_index<'py>(
    py: Python<'py>,
    dir: &Directory,
    paths: Option<Bound<'py, PyAny>>,
    progress: Maybe<'py>,
    client: Option<Bound<'py, PyAny>>,
    retry_unreadable: bool,
    on_error: Maybe<'py>,
) -> PyResult<()> {
    let progress = progress.or(PyString::new(py, "standard").into_any());
    let progress =
        python!(py, "dascore.utils.progress", "validate_progress_level")?.call1((progress,))?;
    let on_error = on_error.or(PyString::new(py, "warn").into_any());
    let on_error: String = python!(py, "dascore.utils.misc", "validate_warn_level")?
        .call1((on_error, "on_error"))?
        .extract()?;
    let _syncing = dir
        .syncing
        .lock_py_attached(py)
        .unwrap_or_else(|e| e.into_inner());
    let paths = match paths.filter(|p| !p.is_none()) {
        None => None,
        Some(p) => Some(scopes(&dir.root, p)?),
    };
    let mut host = PyHost::of(py, dir)?;
    host.on_error = on_error;
    host.progress = progress;
    host.client = client.filter(|c| !c.is_none());
    let opts = Update {
        paths,
        retry: retry_unreadable,
        ext: None,
    };
    update::update(dir, &opts, &mut host).map_err(|e| to_py(py, e, None))
}

/// A file spool's path as Python names it: a URI as the UPath it was
/// opened from, its storage options with it, else a path.
pub fn file_path<'py>(
    py: Python<'py>,
    s: &State,
    dir: &Directory,
    file: &Path,
) -> PyResult<Bound<'py, PyAny>> {
    let text = file.to_string_lossy();
    match text.contains("://") {
        true => {
            let given = s
                .resolver(py, dir)?
                .call_method1("resolve_path", (&*text,))?;
            python!(py, "dascore.utils.paths", "coerce_to_upath")?.call1((given,))
        }
        false => python!(py, "pathlib", "Path")?.call1((file,)),
    }
}
