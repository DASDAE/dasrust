//! Spools of a directory and of one file, and `update`: the engine walks,
//! diffs and writes, and the host scans through dascore's readers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dasrust_core::catalog::residual::Residuals;
use dasrust_core::catalog::view::{Spec, View};
use dasrust_core::index::base::{Directory, Standing};
use dasrust_core::index::conn::{Fresh, outdated};
use dasrust_core::index::records::Source as Record;
use dasrust_core::index::schema::INDEX_NAME;
use dasrust_core::index::update::{self, Update};
use dasrust_core::index::{ingest, map, order, write};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

use super::host::{PyHost, readers, record};
use super::{Source, State, spool_of, state};
use crate::errors::{Raised, dascore};
use crate::py::Maybe;

/// dascore's `max_shift` setting.
fn max_shift(py: Python<'_>) -> PyResult<f64> {
    python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("max_shift")?
        .extract()
}

/// The public cache setting also controls dasrust's separate, hidden map.
fn map_dir(py: Python<'_>) -> PyResult<PathBuf> {
    let path: PathBuf = python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("directory_index_map_dir")?
        .extract()?;
    Ok(path.join(".dasrust"))
}

fn path_bytes(py: Python<'_>, path: &Path) -> PyResult<Vec<u8>> {
    python!(py, "os", "fsencode")?.call1((path,))?.extract()
}

/// The index file of a directory, in place or in our external map: one in
/// place of an earlier version, or scanned with other readers, is passed over where it cannot be built again.
pub(super) fn index_path(py: Python<'_>, root: &Path) -> PyResult<PathBuf> {
    let expected = root.join(INDEX_NAME);
    let unit = python!(py, "dasrust._borrowed", "core_is_directory_format")?
        .call1((root,))?
        .is_truthy()?;
    let writable = || crate::helpers::directory_writable(&crate::py::obj(py, root)?);
    if !unit && expected.exists() && !(outdated(&expected, readers(py)?) && !writable()?) {
        return Ok(expected);
    }
    let map_dir = map_dir(py)?;
    let key = path_bytes(py, root)?;
    if let Some(mapped) = map::location(&map_dir, &key, None).raised(py)? {
        return python!(py, "os", "fsdecode")?
            .call1((PyBytes::new(py, &mapped),))?
            .extract();
    }
    if unit || !writable()? {
        std::fs::create_dir_all(&map_dir)?;
        return Ok(map::fallback(&map_dir, &key));
    }
    Ok(expected)
}

/// The JSON an index records a snap as (`snap_text`).
pub fn snap_text(snap: &Bound<'_, PyAny>) -> PyResult<String> {
    python!(snap.py(), "dasrust._borrowed", "snap_text")?
        .call1((snap,))?
        .extract()
}

/// A spool over a directory's index, kept at `index` where given (and
/// recorded in the index map, as dascore's indexer records a custom one),
/// its files read under `snap`; where no index exists, one is built when
/// its rows are first read, as dascore's is, and one that exists is read
/// as it stands until `update()`.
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
            given.extract()?
        }
        None => index_path(py, &root)?,
    };
    let shift = max_shift(py)?;
    let text = snap_text(snap)?;
    let fresh = Fresh {
        snap: &text,
        max_shift: shift,
    };
    let dir = py
        .detach(|| Directory::open(&root, &path, false, &fresh))
        .raised(py)?;
    // every row as the index holds it, those the Rust API's scans left
    // provisional too, until an update here reads them again
    let mut host = PyHost::new(py, shift);
    update::check_decode(&dir, &mut host).raised(py)?;
    if index.is_some() {
        let map_dir = map_dir(py)?;
        let (root, path) = (path_bytes(py, &root)?, path_bytes(py, &path)?);
        py.detach(|| map::location(&map_dir, &root, Some(&path)))
            .raised(py)?;
    }
    let dir = Arc::new(dir);
    let view = View::new(dir.clone(), Spec::default());
    let state = State::new(view, Source::Directory(dir.clone()), Residuals::default());
    state.hold_resolver(py, &dir, snap, None)?;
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

/// Build a directory's index where none exists, as dascore's first read
/// does: one never made, or one whose first update was cut short; true
/// where it ran. An index either library's first update finished is read
/// as it stands, the sources the Rust API left provisional too, until
/// `update()` (`Standing::exists`). One thread runs it, and the others wait
/// for it with the interpreter released.
pub fn ensure(py: Python<'_>, dir: &Directory) -> PyResult<bool> {
    if dir.file.is_some() || dir.standing().exists() {
        return Ok(false);
    }
    let _syncing = dir
        .syncing
        .lock_py_attached(py)
        .unwrap_or_else(|e| e.into_inner());
    let mut host = PyHost::of(py, dir)?;
    update::ensure_updated(dir, &mut host).raised(py)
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
    // a remote file is named by its URI and read through dascore
    let remote = !crate::helpers::is_local_path(path)?;
    let local: PathBuf = match remote {
        true => PathBuf::from(path.str()?.extract::<String>()?),
        false => crate::helpers::coerce_to_local_path(path)?.extract()?,
    };
    // measured around the scan, so a source replaced meanwhile is left
    // unmeasured rather than promised
    let stats = python!(py, "dasrust._borrowed", "scan_unit_stats")?;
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
            python!(py, "dasrust._borrowed", "summaries_to_records")?
                .call((summaries,), Some(&kwargs))?
                .try_iter()?
                .map(|r| record(&r?))
                .collect::<PyResult<_>>()?
        }
        (None, None) => unreachable!("scanned where not made natively"),
    };
    let shift = max_shift(py)?;
    let text = snap_text(snap)?;
    let fresh = Fresh {
        snap: &text,
        max_shift: shift,
    };
    let root = local.parent().map_or_else(PathBuf::new, Path::to_path_buf);
    let mut dir = Directory::open(&root, Path::new(":memory:"), false, &fresh).raised(py)?;
    dir.file = Some((local.clone(), format.clone(), version.clone()));
    let mut host = PyHost::new(py, shift);
    let stored = dir.read(write::stored_units).raised(py)?;
    let plan = ingest::plan_units(
        records
            .iter()
            .flat_map(|s| &s.patches)
            .flat_map(|p| &p.attrs),
        &stored,
        &mut host,
    )
    .raised(py)?;
    dir.write(|c| {
        write::write(c, &records, &plan)?;
        order::renumber(c).map(|_| ())
    })
    .raised(py)?;
    dir.set_standing(Standing {
        initial_done: true,
        reset: false,
        ..Standing::default()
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
    let resolver = python!(py, "dasrust._borrowed", "FileResolver")?.call((), Some(&kwargs))?;
    let dir = Arc::new(dir);
    let view = View::new(dir.clone(), Spec::default());
    let state = State::new(view, Source::Directory(dir), Residuals::default());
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
    let stored = dir.unread_sources().raised(py)?;
    // a read-only index's rows resolve against its root as a UPath
    let root = match dir.read_only() {
        true => crate::helpers::coerce_to_upath(&crate::py::obj(py, &dir.root)?)?,
        false => python!(py, "pathlib", "Path")?.call1((&dir.root,))?,
    };
    let paths = stored.iter().map(|p| root.div(p.as_str()));
    PyList::new(py, paths.collect::<PyResult<Vec<_>>>()?)
}

/// A read-only spool over an index another update built, its rows read
/// from `root` (the index's folder by default) under `snap`, which with
/// dascore's `max_shift` and the readers must be what the index records.
pub fn read_only<'py>(
    cls: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
    root: Option<&Bound<'py, PyAny>>,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let index = crate::helpers::coerce_to_upath(index)?;
    let root = match root {
        Some(root) => root.clone(),
        None => index.getattr("parent")?,
    };
    if !(crate::helpers::is_local_path(&index)? && crate::helpers::is_local_path(&root)?) {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "dasrust's spool does not open remote indexes.",
        ));
    }
    let resolver_root = crate::helpers::coerce_to_local_path(&root)?.call_method0("absolute")?;
    let root: PathBuf = resolver_root.extract()?;
    let index = crate::helpers::coerce_to_local_path(&index)?.call_method0("absolute")?;
    let file: PathBuf = index.extract()?;
    if !file.is_file() {
        return Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
            "Spool index {} does not exist",
            index.str()?
        )));
    }
    let (text, shift) = (snap_text(snap)?, max_shift(py)?);
    let fresh = Fresh {
        snap: &text,
        max_shift: shift,
    };
    let dir = py
        .detach(|| Directory::open(&root, &file, true, &fresh))
        .raised(py)?;
    let meta = dir.metadata().raised(py)?;
    // the Rust API's first update finishes an index as dascore's does
    if meta.last_indexed_ns <= 0 && meta.native_indexed_ns <= 0 {
        let msg = format!(
            "The read-only index {} has not completed its first update.",
            index.str()?
        );
        return Err(dascore(py, "InvalidIndexError", msg));
    }
    let ours = readers(py)?;
    let other = meta.readers != ours;
    if other || !update::same_decode(&dir, &meta) {
        let msg = format!(
            "The read-only index {} was scanned with {}, but was opened with {}; open it with \
             the values it records.",
            index.str()?,
            update::stated(
                meta.snap.as_deref(),
                meta.max_shift,
                other.then_some(meta.readers.as_str())
            ),
            update::stated(Some(&text), Some(shift), other.then_some(ours)),
        );
        return Err(dascore(py, "ParameterError", msg));
    }
    dir.set_standing(Standing {
        initial_done: true,
        reset: false,
        ..Standing::default()
    });
    let dir = Arc::new(dir);
    let view = View::new(dir.clone(), Spec::default());
    let state = State::new(view, Source::Directory(dir.clone()), Residuals::default());
    state.hold_resolver(py, &dir, snap, Some(&resolver_root))?;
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
    let mut fresh = State::new(view, s.source.clone_ref(py), Residuals::default());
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
        python!(py, "dasrust._borrowed", "validate_progress_level")?.call1((progress,))?;
    let on_error = on_error.or(PyString::new(py, "warn").into_any());
    let on_error: String = crate::helpers::validate_warn_level(&on_error, "on_error")?.extract()?;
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
    update::update(dir, &opts, &mut host).raised(py)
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
            crate::helpers::coerce_to_upath(&given)
        }
        false => python!(py, "pathlib", "Path")?.call1((file,)),
    }
}
