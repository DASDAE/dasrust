//! The update's host: dascore's readers scan the units that changed and
//! their summaries become the engine's records, dascore's unit registry
//! judges whether attr units convert, its inventory rules judge acquisition
//! keys, and what the walk could not read is reported as dascore reports it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dasrust_core::coords::float_grid::{FloatTerms, Linspace};
use dasrust_core::error::{Category, Result};
use dasrust_core::index::fetch::bounds_of;
use dasrust_core::index::host::{Host, Scan, Unit};
use dasrust_core::index::records::{Attr, Coord, Patch, Source as Record, Value};
use dasrust_core::index::walk::Problem;
use dasrust_core::relation::defs::{Def, RunRow};
use dasrust_core::relation::{Family, Kind};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList, PyTuple};

use crate::errors::host;
use crate::py::{kwarg, none};

/// The snap a directory's files are read under, from the decode its index
/// records it as; None for each format's default.
pub fn snap_of<'py>(
    py: Python<'py>,
    dir: &dasrust_core::index::base::Directory,
) -> PyResult<Bound<'py, PyAny>> {
    python!(py, "json", "loads")?.call1((&dir.decode.0,))
}

/// The update's caller side, in Python.
pub struct PyHost<'py> {
    py: Python<'py>,
    /// What a source no reader can read gets: "warn", "raise" or "ignore".
    pub on_error: String,
    pub progress: Bound<'py, PyAny>,
    steps: Option<Bound<'py, PyIterator>>,
    /// The executor scanning batches, if the caller gave one.
    pub client: Option<Bound<'py, PyAny>>,
    max_shift: f64,
    /// The snap the files are scanned under; None for each format's default.
    snap: Bound<'py, PyAny>,
    /// The client's batches of the update's changed units, as it scans them.
    scanning: Option<Bound<'py, PyIterator>>,
    /// The missing-dependency errors of the update's own batches, judged
    /// once they are all scanned.
    missing: std::cell::RefCell<Vec<PyErr>>,
    /// The attrs the update's hive paths override, each with the first
    /// path naming it, for one warning once its batches are written.
    overridden: std::cell::RefCell<Vec<(String, String)>>,
    /// The scan of a batch has met a patch.
    met: std::cell::Cell<bool>,
}

impl<'py> PyHost<'py> {
    pub fn new(py: Python<'py>, max_shift: f64) -> PyHost<'py> {
        PyHost {
            py,
            on_error: "warn".into(),
            progress: none(py),
            steps: None,
            client: None,
            max_shift,
            snap: none(py),
            scanning: None,
            missing: Default::default(),
            overridden: Default::default(),
            met: Default::default(),
        }
    }

    /// The host of a directory's updates, scanning under its decode.
    pub fn of(
        py: Python<'py>,
        dir: &dasrust_core::index::base::Directory,
    ) -> PyResult<PyHost<'py>> {
        let mut out = PyHost::new(py, dir.decode.1);
        out.snap = snap_of(py, dir)?;
        Ok(out)
    }

    fn unit(&self, dir: &Path) -> PyResult<Unit> {
        let py = self.py;
        let check = python!(py, "dasrust._borrowed", "core_is_directory_format")?.call1((dir,));
        match check {
            Ok(answer) if answer.is_truthy()? => {}
            Ok(_) => return Ok(Unit::No),
            // a folder the check cannot open is not a unit
            Err(e) if e.is_instance_of::<PyOSError>(py) => return Ok(Unit::No),
            Err(e) => return Err(e),
        }
        let stats: (Option<i64>, Option<i64>) =
            python!(py, "dasrust._borrowed", "scan_unit_stats")?
                .call1((dir,))?
                .extract()?;
        Ok(match stats {
            (Some(m), Some(s)) => Unit::Stats(m, s),
            _ => Unit::Unmeasured,
        })
    }

    fn scanned(&self, root: &Path, units: &[Scan]) -> PyResult<Vec<Record>> {
        let py = self.py;
        let config = python!(py, "dascore.config", "config_context")?;
        let context = config.call((), Some(&kwarg(py, "max_shift", self.max_shift)?))?;
        let native = self.snap.is_none();
        self.met.set(false);
        crate::py::within(&context, |_| match &self.client {
            // the files a native kernel reads become records natively
            None => crate::io::ingest::records(
                py,
                root,
                units,
                native,
                self.steps.as_ref(),
                &|paths, progress| {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("progress", progress)?;
                    kwargs.set_item("snap", &self.snap)?;
                    kwargs.set_item("on_error", &self.on_error)?;
                    let missing =
                        python!(py, "dascore.exceptions", "MissingOptionalDependencyError")?;
                    match python!(py, "dascore", "scan")?.call((paths,), Some(&kwargs)) {
                        // judged over the whole update, as one scan of it
                        // would judge it
                        Err(e) if e.is_instance(py, missing) => {
                            self.missing.borrow_mut().push(e);
                            Ok(PyList::empty(py).into_any())
                        }
                        out => out,
                    }
                },
                &mut self.overridden.borrow_mut(),
                &self.met,
            ),
            Some(_) => self.client_scanned(root, units),
        })
    }

    /// The client's batches of `units`, their sizes as dascore's indexer
    /// cuts them, scanned as the update asks for each.
    fn client_batches(
        &mut self,
        client: &Bound<'py, PyAny>,
        units: &[Scan],
    ) -> PyResult<Vec<usize>> {
        let py = self.py;
        let workers =
            python!(py, "builtins", "getattr")?.call1((client, "_max_workers", none(py)))?;
        let workers = match workers.extract::<i64>() {
            Ok(n) if workers.is_instance_of::<pyo3::types::PyInt>() && n >= 1 => n as usize,
            _ => python!(py, "os", "cpu_count")?
                .call0()?
                .extract::<Option<usize>>()?
                .unwrap_or(1)
                .max(1),
        };
        let n = units.len();
        let size = n
            .div_ceil(4 * workers)
            .clamp(1, dasrust_core::index::update::BATCH);
        // as paths, which the client's batches hold, as dascore's indexer gives them
        let path = python!(py, "pathlib", "Path")?;
        let paths = units
            .iter()
            .map(|u| path.call1((u.abs.as_os_str(),)))
            .collect::<PyResult<Vec<_>>>()?;
        let batches = python!(py, "dasrust._borrowed", "_scan_with_client")?.call1((
            PyList::new(py, paths)?,
            client,
            &self.progress,
            &self.snap,
            &self.on_error,
        ))?;
        self.scanning = Some(batches.try_iter()?);
        Ok((0..n).step_by(size).map(|k| size.min(n - k)).collect())
    }

    /// The records of the client's next batch, which holds `units`.
    fn client_scanned(&self, root: &Path, units: &[Scan]) -> PyResult<Vec<Record>> {
        let py = self.py;
        let next = self
            .scanning
            .as_ref()
            .and_then(|b| b.clone().next())
            .transpose()?;
        let Some(next) = next else {
            return Err(PyValueError::new_err(
                "the client gave fewer batches than asked for",
            ));
        };
        let (paths, summaries): (Bound<'py, PyList>, Bound<'py, PyAny>) = next.extract()?;
        if paths.len() != units.len() {
            return Err(PyValueError::new_err(
                "the client gave a batch of another size",
            ));
        }
        let mtimes = PyDict::new(py);
        let sizes = PyDict::new(py);
        let text = python!(py, "builtins", "str")?;
        for (unit, path) in units.iter().zip(paths.iter()) {
            let key = text.call1((path,))?;
            mtimes.set_item(&key, unit.mtime_ns)?;
            sizes.set_item(&key, unit.size_bytes)?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("relative_to", text.call1((root,))?)?;
        kwargs.set_item("mtimes_ns", mtimes)?;
        kwargs.set_item("sizes_bytes", sizes)?;
        // the attrs hive paths override, warned of once for the update
        let overrides = PyDict::new(py);
        kwargs.set_item("overridden", &overrides)?;
        let records = python!(py, "dasrust._borrowed", "summaries_to_records")?
            .call((summaries,), Some(&kwargs))?;
        let records = records.try_iter()?.map(|r| record(&r?)).collect();
        let mut overridden = self.overridden.borrow_mut();
        for (name, path) in overrides.iter() {
            let name: String = name.extract()?;
            if !overridden.iter().any(|(n, _)| *n == name) {
                overridden.push((name, path.extract()?));
            }
        }
        records
    }

    fn reported(&self, problem: &Problem, path: &Path) -> PyResult<()> {
        let py = self.py;
        let shown = path.display();
        let (msg, cause) = match problem {
            Problem::Permission => (
                format!("Permission denied; skipping {shown}"),
                python!(py, "builtins", "PermissionError")?.call1((
                    13,
                    "Permission denied",
                    path,
                ))?,
            ),
            Problem::Loop => (format!("Symlink loop; skipping {shown}"), {
                let code = python!(py, "errno", "ELOOP")?;
                let text = python!(py, "os", "strerror")?.call1((code,))?;
                python!(py, "builtins", "OSError")?.call1((code, text, path))?
            }),
            Problem::NotUtf8 => (
                format!("Name is not valid UTF-8; skipping {shown}"),
                none(py),
            ),
            Problem::Fatal(code, text) => {
                return Err(PyOSError::new_err((
                    *code,
                    text.clone(),
                    path.to_path_buf(),
                )));
            }
        };
        python!(py, "dasrust._borrowed", "report_skipped_source")?.call1((
            msg,
            &self.on_error,
            cause,
        ))?;
        Ok(())
    }
}

impl Host for PyHost<'_> {
    fn index_map_dir(&mut self) -> Result<Option<PathBuf>> {
        let py = self.py;
        (|| -> PyResult<Option<PathBuf>> {
            let map = python!(py, "dascore", "get_config")?
                .call0()?
                .getattr("directory_index_map_dir")?;
            python!(py, "os.path", "abspath")?
                .call1((map,))?
                .extract()
                .map(Some)
        })()
        .map_err(host)
    }
    fn start_scan(&mut self, total: usize) -> Result<()> {
        let py = self.py;
        let started = (|| -> PyResult<()> {
            if self.progress.is_none()
                || total < 20
                || self.client.is_some()
                || python!(py, "dascore", "get_config")?
                    .call0()?
                    .getattr("debug")?
                    .is_truthy()?
            {
                return Ok(());
            }
            let sequence = python!(py, "builtins", "range")?.call1((total,))?;
            let steps = python!(py, "dasrust._borrowed", "track")?
                .call1((sequence, "scan ", &self.progress, total, 20))?
                .try_iter()?;
            crate::io::ingest::advance(&steps, 1)?;
            self.steps = Some(steps);
            Ok(())
        })();
        started.map_err(host)
    }

    fn end_scan(&mut self) -> Result<()> {
        // the client's display and queued work end with its batches
        if let Some(batches) = self.scanning.take() {
            batches.call_method0("close").map_err(host)?;
        }
        if let Some(steps) = self.steps.take() {
            steps.call_method0("close").map_err(host)?;
        }
        Ok(())
    }

    fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
        let out: PyResult<Vec<Unit>> = dirs.iter().map(|d| self.unit(d)).collect();
        out.map_err(host)
    }

    fn key_problem(&mut self, value: &str) -> Result<Option<String>> {
        let py = self.py;
        let out = (|| -> PyResult<Option<String>> {
            let refused = python!(py, "dascore.exceptions", "InvalidInventoryError")?;
            match python!(py, "dasrust._borrowed", "validate_acquisition_key")?.call1((value,)) {
                Ok(_) => Ok(None),
                Err(e) if e.value(py).is_instance(refused)? => {
                    Ok(Some(e.value(py).str()?.extract()?))
                }
                Err(e) => Err(e),
            }
        })();
        out.map_err(host)
    }

    fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool> {
        let py = self.py;
        let out = super::report::convertible(py, to, from);
        out.map_err(host)
    }

    fn scan(&mut self, root: &Path, units: &[Scan]) -> Result<Vec<Record>> {
        let out = self.scanned(root, units);
        out.map_err(host)
    }

    fn met_a_patch(&mut self) -> bool {
        // dascore's scan of the rest says nothing of what it met before
        // failing (docs/deviations.md)
        self.met.get()
    }

    fn batches(&mut self, units: &[Scan]) -> Result<Option<Vec<usize>>> {
        let Some(client) = self.client.clone() else {
            return Ok(None);
        };
        let out = self.client_batches(&client, units);
        out.map(Some).map_err(host)
    }

    fn scanned_all(&mut self, found: bool) -> Result<()> {
        let mut held = std::mem::take(self.missing.get_mut()).into_iter();
        // a scan finding no patch raises its error; one finding some warns
        if !found && let Some(e) = held.next() {
            return Err(host(e));
        }
        for e in held {
            let message = e.value(self.py).str().map_err(host)?;
            self.warn(Category::User, &message.to_string_lossy())?;
        }
        Ok(())
    }

    fn wrote_all(&mut self) -> Result<()> {
        // the client's batches run out, so its bar finishes
        if let Some(batches) = self.scanning.take()
            && batches.clone().next().transpose().map_err(host)?.is_some()
        {
            let msg = "the client gave more batches than asked for";
            return Err(host(PyValueError::new_err(msg)));
        }
        let overridden = std::mem::take(self.overridden.get_mut());
        let out = crate::io::ingest::warn_overridden(self.py, overridden);
        out.map_err(host)
    }

    fn warn(&mut self, category: Category, message: &str) -> Result<()> {
        let py = self.py;
        let out = (|| -> PyResult<()> {
            let class = crate::errors::category(py, category)?;
            PyErr::warn(py, &class, &std::ffi::CString::new(message)?, 2)
        })();
        out.map_err(host)
    }

    fn report(&mut self, problem: &Problem, path: &Path) -> Result<()> {
        let out = self.reported(problem, path);
        out.map_err(host)
    }

    fn interrupted(&mut self) -> Result<()> {
        let out = self.py.check_signals();
        out.map_err(host)
    }

    fn detached(&mut self, work: &mut (dyn FnMut() -> Result<()> + Send)) -> Result<()> {
        self.py.detach(work)
    }
}

fn kind_of(name: &str) -> PyResult<Kind> {
    Kind::parse(name).ok_or_else(|| PyValueError::new_err(format!("an attr kind: {name}")))
}

fn opt<'py, T: for<'a> FromPyObject<'a, 'py, Error = PyErr>>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<T>> {
    let v = obj.getattr(name)?;
    if v.is_none() {
        return Ok(None);
    }
    Ok(Some(v.extract()?))
}

/// A dascore `SourceRecord` as the engine's.
pub fn record(r: &Bound<'_, PyAny>) -> PyResult<Record> {
    let path_attrs = r.getattr("path_attrs")?;
    let path_attrs = if path_attrs.is_none() {
        None
    } else {
        let dict = path_attrs.cast::<PyDict>()?;
        Some(
            dict.iter()
                .map(|(k, v)| Ok((k.extract()?, v.extract()?)))
                .collect::<PyResult<Vec<(String, String)>>>()?,
        )
    };
    let patches = r
        .getattr("patches")?
        .try_iter()?
        .map(|p| patch(&p?))
        .collect::<PyResult<_>>()?;
    Ok(Record {
        path: r.getattr("source_path")?.extract()?,
        format: r.getattr("source_format")?.extract()?,
        version: r.getattr("format_version")?.extract()?,
        mtime_ns: opt(r, "mtime_ns")?,
        size_bytes: opt(r, "size_bytes")?,
        path_attrs,
        patches,
    })
}

fn patch(p: &Bound<'_, PyAny>) -> PyResult<Patch> {
    let attrs = p.getattr("attrs")?;
    let attrs = attrs
        .cast::<PyDict>()?
        .iter()
        .map(|(name, typed)| attr(name.extract()?, &typed))
        .collect::<PyResult<_>>()?;
    let coords = p
        .getattr("coords")?
        .try_iter()?
        .map(|c| coord(&c?))
        .collect::<PyResult<_>>()?;
    Ok(Patch {
        key: p.getattr("source_patch_key")?.extract()?,
        dims: p.getattr("dims")?.extract()?,
        dtype: p.getattr("dtype")?.extract()?,
        data_size: opt(p, "data_size")?,
        attrs,
        coords,
        attrs_complete: p.getattr("attrs_complete")?.is_truthy()?,
        attr_dtypes: opt(p, "attr_dtypes")?,
        attr_defaults: opt(p, "attr_defaults")?,
        data_offsets: opt(p, "data_offsets")?,
        data_chunk_rows: opt(p, "data_chunk_rows")?,
    })
}

fn attr(name: String, typed: &Bound<'_, PyAny>) -> PyResult<Attr> {
    let kind = kind_of(&typed.getattr("kind")?.extract::<String>()?)?;
    let v = typed.getattr("value")?;
    let value = match kind {
        Kind::Num => Value::Num(v.extract()?),
        Kind::Str => Value::Str(v.extract()?),
        Kind::Bool => Value::Bool(v.is_truthy()?),
        Kind::Time | Kind::Dur => Value::Ticks(v.extract()?),
    };
    Ok(Attr {
        name,
        kind,
        value,
        units: opt(typed, "units")?,
    })
}

fn flag(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<bool>> {
    let v = obj.getattr(name)?;
    if v.is_none() {
        return Ok(None);
    }
    Ok(Some(v.is_truthy()?))
}

pub(super) fn coord(c: &Bound<'_, PyAny>) -> PyResult<Coord> {
    let kind: String = c.getattr("value_kind")?.extract()?;
    let family = Family::of(&kind, flag(c, "is_relative")?)
        .ok_or_else(|| PyValueError::new_err(format!("a value kind: {kind}")))?;
    // the envelope's float, int and text fields, read as the index reads them
    let float = |name| opt::<f64>(c, name);
    let int = |name| opt::<i64>(c, name);
    let text = |name| Ok::<_, PyErr>(opt::<String>(c, name)?.map(Arc::from));
    let [min, max, step] = bounds_of(
        family,
        [
            float("min_float")?,
            float("max_float")?,
            float("step_float")?,
        ],
        [int("min_int")?, int("max_int")?, int("step_int")?],
        [text("min_str")?, text("max_str")?],
    );
    let runs = c
        .getattr("runs")?
        .try_iter()?
        .map(|r| {
            let r = r?;
            let r = r.cast::<PyTuple>()?;
            let item = |i: usize| -> PyResult<Option<Bound<'_, PyAny>>> {
                let x = r.get_item(i)?;
                Ok((!x.is_none()).then_some(x))
            };
            let float = |i| item(i)?.map(|x| x.extract::<f64>()).transpose();
            let int = |i| item(i)?.map(|x| x.extract::<i64>()).transpose();
            let floats = [float(1)?, float(2)?, float(3)?];
            let [min, max, step] =
                bounds_of(family, floats, [int(4)?, int(5)?, int(6)?], [None, None]);
            Ok(RunRow {
                count: r.get_item(0)?.extract()?,
                min,
                max,
                step,
            })
        })
        .collect::<PyResult<_>>()?;
    let terms = match (
        int("step_numerator")?,
        int("step_denominator")?,
        int("origin_offset")?,
    ) {
        (Some(n), Some(d), Some(o)) => Some((n, d, o)),
        _ => None,
    };
    let float = match (
        float("grid_origin")?,
        float("grid_step")?,
        int("grid_count")?,
        int("grid_first")?,
        int("grid_stride")?,
    ) {
        (Some(origin), Some(step), Some(count), Some(first), Some(stride)) => Some(FloatTerms {
            grid: Linspace {
                origin,
                step,
                count,
            },
            first,
            stride,
        }),
        _ => None,
    };
    let dtype: String = c.getattr("dtype")?.extract()?;
    Ok(Coord {
        name: c.getattr("coord_name")?.extract()?,
        dims: c.getattr("coord_dims")?.extract()?,
        dtype: dtype.clone(),
        def: Def {
            key: Arc::from(c.getattr("def_key")?.extract::<String>()?),
            family,
            dtype: Some(Arc::from(dtype)),
            len: opt(c, "length")?,
            units: text("units")?,
            exact: c.getattr("is_exact")?.is_truthy()?,
            min,
            max,
            step,
            terms,
            float,
            run_count: opt(c, "run_count")?,
            direction: opt(c, "direction")?,
            runs,
        },
    })
}
