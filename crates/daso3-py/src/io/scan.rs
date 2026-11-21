//! `scan` and `scan_to_df`: dascore's scan loop (its walk, hints, reports
//! and errors), each file a kernel reads scanned natively, detected by the
//! engine where it can be, every other file by its dascore reader.

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::format::{Detected, detect, local_file, open};
use super::{dasdae, kernel_io, switch};
use crate::py::Maybe;

/// Whether an error is an instance of a dascore exception class.
fn is(py: Python<'_>, e: &PyErr, name: &str) -> PyResult<bool> {
    let class = py.import("dascore.exceptions")?.getattr(name)?;
    e.value(py).is_instance(&class)
}

/// One scan, as `_iter_scan_results` runs it.
struct Scan<'py> {
    py: Python<'py>,
    core: Bound<'py, PyModule>,
    on_error: Bound<'py, PyAny>,
    snap: Bound<'py, PyAny>,
    file_version: Bound<'py, PyAny>,
    timestamp: Bound<'py, PyAny>,
    hint: Bound<'py, PyDict>,
    missing: HashMap<String, usize>,
    out: Vec<Bound<'py, PyAny>>,
}

impl<'py> Scan<'py> {
    fn report(&self, msg: String, cause: &PyErr) -> PyResult<()> {
        python!(self.py, "dascore.utils.misc", "report_skipped_source")?.call1((
            msg,
            &self.on_error,
            cause.value(self.py),
        ))?;
        Ok(())
    }

    /// The reader of one candidate, as `_get_fiber_io_and_req_type` finds it:
    /// detected natively where the engine can, else by dascore.
    fn reader(
        &self,
        manager: &Bound<'py, PyAny>,
        candidate: &Bound<'py, PyAny>,
        format: &Bound<'py, PyAny>,
        version: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = self.py;
        let fiber = self.core.getattr("FiberIO")?.getattr("manager")?;
        let given = |f: &Bound<'py, PyAny>, v: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
            let kw = PyDict::new(py);
            kw.set_item("format", f)?;
            kw.set_item("version", v)?;
            fiber.call_method("get_fiberio", (), Some(&kw))
        };
        if format.is_truthy()? && version.is_truthy()? {
            return given(format, version).map(Some);
        }
        if let Some(local) = local_file(candidate)? {
            if let Some(file) = open(py, &local) {
                match detect(py, &file, &local, format, version, &self.hint)? {
                    Detected::Format(f, v) => {
                        let (f, v) = (f.into_pyobject(py)?, v.into_pyobject(py)?);
                        return given(f.as_any(), v.as_any()).map(Some);
                    }
                    Detected::Unknown => return Ok(None),
                    Detected::Dascore => {}
                }
            }
        }
        let kw = PyDict::new(py);
        kw.set_item("path", manager)?;
        kw.set_item("file_format", format)?;
        kw.set_item("file_version", version)?;
        kw.set_item("fiber_io_hint", &self.hint)?;
        let found = fiber.call_method("_get_format", (), Some(&kw))?;
        given(&found.get_item(0)?, &found.get_item(1)?).map(Some)
    }

    /// Scan one candidate, adding its patches' summaries.
    fn one(
        &mut self,
        candidate: &Bound<'py, PyAny>,
        format: &Bound<'py, PyAny>,
        version: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let py = self.py;
        let resource_manager = python!(py, "dascore.utils.io", "IOResourceManager")?;
        let manager = resource_manager.call1((candidate,))?;
        manager.call_method0("__enter__")?;
        let out = self.within(&manager, candidate, format, version);
        let none = py.None();
        match &out {
            Ok(()) => manager.call_method1("__exit__", (&none, &none, &none))?,
            Err(e) => {
                manager.call_method1("__exit__", (e.get_type(py), e.value(py), e.traceback(py)))?
            }
        };
        out
    }

    fn within(
        &mut self,
        manager: &Bound<'py, PyAny>,
        candidate: &Bound<'py, PyAny>,
        format: &Bound<'py, PyAny>,
        version: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let py = self.py;
        let shown = candidate.str()?.to_string();
        let found = self
            .reader(manager, candidate, format, version)
            .and_then(|io| {
                let Some(io) = io else { return Ok(None) };
                // the resource is made where dascore makes it, under the same handlers
                let resource = if kernel_io(&io)? {
                    None
                } else {
                    let kind = self
                        .core
                        .getattr("_required_resource_type")?
                        .call1((io.getattr("get_metadata")?,))?;
                    Some(manager.call_method1("get_resource", (kind,))?)
                };
                Ok(Some((io, resource)))
            });
        let (io, resource) = match found {
            Ok(Some(x)) => x,
            Ok(None) => return Ok(()),
            Err(e) => return self.unread(manager, candidate, e),
        };
        if !io.getattr("fallback")?.is_truthy()? {
            self.hint.set_item(io.getattr("input_type")?, &io)?;
        }
        let source = manager.getattr("source")?;
        let identity = self.core.getattr("source_identity")?.call1((&source,))?;
        let members = match &resource {
            None => match self.native(&io, candidate)? {
                Some(members) => members,
                None => {
                    let kind = self
                        .core
                        .getattr("_required_resource_type")?
                        .call1((io.getattr("get_metadata")?,))?;
                    let resource = match manager.call_method1("get_resource", (kind,)) {
                        Ok(r) => r,
                        Err(e) => return self.unread(manager, candidate, e),
                    };
                    match self.dascore_scan(&io, &resource, &shown)? {
                        Some(members) => members,
                        None => return Ok(()),
                    }
                }
            },
            Some(resource) => match self.dascore_scan(&io, resource, &shown)? {
                Some(members) => members,
                None => return Ok(()),
            },
        };
        let members = members
            .iter()
            .map(|m| self.core.getattr("_validate_metadata")?.call1((m,)))
            .collect::<PyResult<Vec<_>>>()?;
        let directory = io.getattr("input_type")?.extract::<String>()? == "directory";
        // a directory's members can change without its mtime moving
        let mut indices = py.None().into_bound(py);
        if directory && !self.timestamp.is_none() {
            let kept = PyList::empty(py);
            for (index, member) in members.iter().enumerate() {
                let path = member.getattr("_source")?;
                let path = if path.is_none() {
                    py.None().into_bound(py)
                } else {
                    path.getattr("path")?
                };
                let path = if path.is_truthy()? {
                    path
                } else {
                    resource.clone().unwrap_or_else(|| candidate.clone())
                };
                match io.call_method1("_updated_after", (path, &self.timestamp)) {
                    Ok(after) if after.is_truthy()? => kept.append(index)?,
                    Ok(_) => {}
                    Err(e) if e.is_instance_of::<pyo3::exceptions::PyPermissionError>(py) => {
                        return self.denied(candidate, &e);
                    }
                    Err(e) => return Err(e),
                }
            }
            indices = kept.into_any();
        }
        let kw = PyDict::new(py);
        kw.set_item("indices", indices)?;
        kw.set_item("describe", !directory)?;
        kw.set_item("snap", &self.snap)?;
        let default = self
            .core
            .getattr("_default_snap")?
            .call1((io.get_type(),))?;
        kw.set_item("default_snap", default)?;
        kw.set_item("identity", identity)?;
        let stamped = self.core.getattr("_stamp_source_ids")?.call(
            (
                PyList::new(py, members)?,
                io.getattr("name")?,
                io.getattr("version")?,
                &source,
            ),
            Some(&kw),
        )?;
        for patch in stamped.try_iter()? {
            self.out.push(patch?.getattr("summary")?);
        }
        Ok(())
    }

    /// A candidate whose reader or resource could not be had, reported as
    /// `_iter_scan_results` reports it.
    fn unread(
        &self,
        manager: &Bound<'py, PyAny>,
        candidate: &Bound<'py, PyAny>,
        e: PyErr,
    ) -> PyResult<()> {
        let py = self.py;
        let shown = candidate.str()?.to_string();
        if is(py, &e, "PickleFormatDisabledError")? {
            return self.report(format!("Skipping {shown}: {}", e.value(py).str()?), &e);
        }
        if is(py, &e, "UnknownFiberVersionError")? {
            if self.file_version.is_none() {
                self.report(format!("Skipping {shown}: {}", e.value(py).str()?), &e)?;
            }
            return Ok(());
        }
        if is(py, &e, "UnknownFiberFormatError")? {
            self.core.getattr("_report_if_damaged_hdf5")?.call1((
                manager,
                candidate,
                &self.on_error,
            ))?;
            return Ok(());
        }
        if e.is_instance_of::<pyo3::exceptions::PyPermissionError>(py) {
            return self.denied(candidate, &e);
        }
        Err(e)
    }

    fn denied(&self, candidate: &Bound<'py, PyAny>, e: &PyErr) -> PyResult<()> {
        self.core.getattr("_report_permission_denied")?.call1((
            candidate,
            &self.on_error,
            e.value(self.py),
        ))?;
        Ok(())
    }

    /// The kernel's metadata of a file, as the reader's `scan` gives it, or
    /// None where the kernel declines.
    fn native(
        &self,
        io: &Bound<'py, PyAny>,
        candidate: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
        let py = self.py;
        let Some(local) = local_file(candidate)? else {
            return Ok(None);
        };
        let Some(file) = open(py, &local) else {
            return Ok(None);
        };
        let file = Arc::new(file);
        let snap = self
            .core
            .getattr("_resolve_snap")?
            .call1((io, &self.snap))?;
        let Some(patches) = dasdae::metadata(py, &file, None, &snap)? else {
            return Ok(None);
        };
        self.core
            .getattr("_check_snap_names")?
            .call1((PyList::new(py, &patches)?, &snap, io))?;
        Ok(Some(patches))
    }

    /// The reader's own scan of a resource, under `_iter_scan_results`'s
    /// handlers; None where the file is skipped.
    fn dascore_scan(
        &mut self,
        io: &Bound<'py, PyAny>,
        resource: &Bound<'py, PyAny>,
        shown: &str,
    ) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
        let py = self.py;
        let kw = PyDict::new(py);
        kw.set_item("_pre_cast", true)?;
        if !self.snap.is_none() {
            kw.set_item("snap", &self.snap)?;
        }
        let scanned = io.call_method("scan", (resource,), Some(&kw));
        let error = match scanned {
            Ok(found) => return found.try_iter()?.collect::<PyResult<Vec<_>>>().map(Some),
            Err(e) => e,
        };
        if is(py, &error, "MissingOptionalDependencyError")? {
            let name: String = self
                .core
                .getattr("_get_missing_install_name")?
                .call1((error.value(py),))?
                .extract()?;
            *self.missing.entry(name).or_default() += 1;
            return Ok(None);
        }
        if is(py, &error, "DependencyError")? {
            self.report(error.value(py).str()?.to_string(), &error)?;
            return Ok(None);
        }
        let raised = ["RemoteCacheError", "DASDAEUnpickleError", "ParameterError"]
            .iter()
            .map(|n| is(py, &error, n))
            .collect::<PyResult<Vec<_>>>()?;
        let warning = error.is_instance_of::<pyo3::exceptions::PyWarning>(py);
        let memory = error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py);
        if raised.iter().any(|x| *x) || warning || memory {
            return Err(error);
        }
        if error.is_instance_of::<pyo3::exceptions::PyPermissionError>(py) {
            self.core.getattr("_report_permission_denied")?.call1((
                shown,
                &self.on_error,
                error.value(py),
            ))?;
            return Ok(None);
        }
        if !error.is_instance_of::<pyo3::exceptions::PyException>(py) {
            return Err(error);
        }
        let kind = error.get_type(py).name()?;
        let msg = format!("Failed to scan {shown}: {kind}: {}", error.value(py).str()?);
        self.report(msg, &error)?;
        Ok(None)
    }
}

/// Scan a potential patch source and return its patch summaries.
/// See <https://dascore.org/api/dascore/io/core/scan.html>.
#[pyfunction]
#[pyo3(signature = (path, file_format=None, file_version=None, ext=None, timestamp=None, progress=Maybe::Omitted, snap=None, on_error=Maybe::Omitted))]
#[allow(clippy::too_many_arguments)]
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
    let none = || py.None().into_bound(py);
    let progress = progress.or("standard".into_pyobject(py)?.into_any());
    let on_error = on_error.or("warn".into_pyobject(py)?.into_any());
    let (file_format, file_version) = (
        file_format.unwrap_or_else(none),
        file_version.unwrap_or_else(none),
    );
    let (ext, timestamp, snap) = (
        ext.unwrap_or_else(none),
        timestamp.unwrap_or_else(none),
        snap.unwrap_or_else(none),
    );
    if !switch::enabled(py)? {
        let kw = PyDict::new(py);
        for (k, v) in [
            ("file_format", &file_format),
            ("file_version", &file_version),
            ("ext", &ext),
            ("timestamp", &timestamp),
            ("progress", &progress),
            ("snap", &snap),
            ("on_error", &on_error),
        ] {
            kw.set_item(k, v)?;
        }
        return python!(py, "dascore", "scan")?.call((path,), Some(&kw));
    }
    let on_error =
        python!(py, "dascore.utils.misc", "validate_warn_level")?.call1((on_error, "on_error"))?;
    let core = py.import("dascore.io.core")?;
    let scope =
        python!(py, "dascore.utils.remote_io", "remote_cache_scope")?.call1(("metadata",))?;
    scope.call_method0("__enter__")?;
    let mut state = Scan {
        py,
        core: core.clone(),
        on_error: on_error.clone(),
        snap,
        file_version: file_version.clone(),
        timestamp: timestamp.clone(),
        hint: PyDict::new(py),
        missing: HashMap::new(),
        out: vec![],
    };
    let mut run = || -> PyResult<()> {
        let candidates = core.getattr("_scan_candidates")?.call1((
            &path,
            &file_format,
            &file_version,
            &ext,
            &timestamp,
            &state.hint,
            &on_error,
        ))?;
        let shown = if path.is_instance(&py.import("builtins")?.getattr("str")?)?
            || path.hasattr("__fspath__")?
        {
            path.str()?.to_string()
        } else {
            String::new()
        };
        let kw = PyDict::new(py);
        kw.set_item("progress", &progress)?;
        kw.set_item("length", candidates.len()?)?;
        kw.set_item("min_length", 20)?;
        let tracker = python!(py, "dascore.utils.progress", "track")?
            .call((&candidates, format!("scan {shown}")), Some(&kw))?;
        let meta = python!(py, "dascore", "PatchMeta")?;
        let patch = python!(py, "dascore", "Patch")?;
        for item in tracker.try_iter()? {
            let item = item?;
            let candidate = item.get_item(0)?;
            let found = item.get_item(1)?;
            if candidate.is_instance(meta)? {
                let given = if candidate.is_instance(patch)? {
                    candidate.call_method0("drop_data")?
                } else {
                    candidate
                };
                state.out.push(given.getattr("summary")?);
                continue;
            }
            state.one(&candidate, &found.get_item(0)?, &found.get_item(1)?)?;
        }
        Ok(())
    };
    let out = run();
    let none = py.None();
    scope.call_method1("__exit__", (&none, &none, &none))?;
    if let Err(e) = out {
        if e.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
            if let Ok(stop) = progress.getattr("stop") {
                stop.call0()?;
            }
        }
        return Err(e);
    }
    if !state.missing.is_empty() {
        let missing = PyDict::new(py);
        for (k, v) in &state.missing {
            missing.set_item(k, v)?;
        }
        core.getattr("_handle_missing_optionals")?
            .call1((state.out.len(), missing))?;
    }
    Ok(PyList::new(py, state.out)?.into_any())
}

/// Scan a path, returning a frame of its contents.
/// See <https://dascore.org/api/dascore/io/core/scan_to_df.html>.
#[pyfunction]
#[pyo3(signature = (path, file_format=None, file_version=None, ext=None, timestamp=None, progress=Maybe::Omitted, exclude=Maybe::Omitted))]
#[allow(clippy::too_many_arguments)]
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
    let pd = py.import("pandas")?;
    if path.is_instance(&pd.getattr("DataFrame")?)? {
        return Ok(path);
    }
    if path.is_instance(python!(py, "dascore", "BaseSpool")?)? {
        return path.call_method0("get_contents");
    }
    let exclude = exclude.or(PyTuple::new(py, ["history"])?.into_any());
    let info = scan(
        py,
        path,
        file_format,
        file_version,
        ext,
        timestamp,
        progress,
        None,
        Maybe::Omitted,
    )?;
    let kw = PyDict::new(py);
    kw.set_item("exclude", exclude)?;
    let records = info
        .try_iter()?
        .map(|s| s?.call_method("flat_dump", (), Some(&kw)))
        .collect::<PyResult<Vec<_>>>()?;
    let df = pd
        .getattr("DataFrame")?
        .call1((PyList::new(py, records)?,))?;
    if df.getattr("columns")?.contains("dims")? {
        let dims = df.get_item("dims")?.call_method1("astype", ("str",))?;
        df.set_item("dims", dims)?;
    }
    Ok(df)
}
