//! The update's host: dascore's readers scan the units that changed and
//! their summaries become the engine's records, dascore's unit registry
//! judges whether attr units convert, its inventory rules judge acquisition
//! keys, and what the walk could not read is reported as dascore reports it.

use std::path::{Path, PathBuf};

use daso3_core::index::error::Error as IndexError;
use daso3_core::index::host::{Category, Host, Scan, Unit};
use daso3_core::index::records::{Attr, Coord, Def, Patch, Run, Source as Record, Value};
use daso3_core::index::walk::Problem;
use daso3_core::relation::Kind;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::index_error;

/// The update's caller side, in Python.
pub struct PyHost<'py> {
    py: Python<'py>,
    /// What a source no reader can read gets: "warn", "raise" or "ignore".
    pub on_error: String,
    pub progress: Bound<'py, PyAny>,
    /// The executor scanning batches, if the caller gave one.
    pub client: Option<Bound<'py, PyAny>>,
    max_shift: f64,
    /// The error a call met, which the update hands back.
    failed: Option<PyErr>,
}

impl<'py> PyHost<'py> {
    pub fn new(py: Python<'py>, max_shift: f64) -> PyHost<'py> {
        PyHost {
            py,
            on_error: "warn".into(),
            progress: py.None().into_bound(py),
            client: None,
            max_shift,
            failed: None,
        }
    }

    fn keep<T>(&mut self, out: PyResult<T>) -> Result<T, IndexError> {
        out.map_err(|e| {
            self.failed = Some(e);
            IndexError::Host
        })
    }

    /// An engine failure as Python raises it, the host's own where it had
    /// one.
    pub fn error(&mut self, e: IndexError) -> PyErr {
        match e {
            IndexError::Host => self
                .failed
                .take()
                .unwrap_or_else(|| PyValueError::new_err("the update stopped")),
            IndexError::Value(m) => PyValueError::new_err(m),
            other => index_error(self.py, other),
        }
    }

    fn unit(&self, dir: &Path) -> PyResult<Unit> {
        let py = self.py;
        let check = python!(py, "dascore.io.core", "is_directory_format")?.call1((dir,));
        match check {
            Ok(answer) if answer.is_truthy()? => {}
            Ok(_) => return Ok(Unit::No),
            // a folder the check cannot open is not a unit
            Err(e) if e.is_instance_of::<PyOSError>(py) => return Ok(Unit::No),
            Err(e) => return Err(e),
        }
        let stats: (Option<i64>, Option<i64>) =
            python!(py, "dascore.io.index.indexer", "scan_unit_stats")?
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
        let kwargs = PyDict::new(py);
        kwargs.set_item("max_shift", self.max_shift)?;
        let context = config.call((), Some(&kwargs))?;
        context.call_method0("__enter__")?;
        let out = match &self.client {
            // the files a native kernel reads become records natively
            None => crate::io::ingest::records(py, root, units, &|paths| {
                let kwargs = PyDict::new(py);
                kwargs.set_item("progress", &self.progress)?;
                kwargs.set_item("snap", py.None())?;
                kwargs.set_item("on_error", &self.on_error)?;
                python!(py, "dascore", "scan")?.call((paths,), Some(&kwargs))
            }),
            Some(client) => self.client_scanned(root, units, client),
        };
        let none = py.None();
        context.call_method1("__exit__", (&none, &none, &none))?;
        out
    }

    fn client_scanned(
        &self,
        root: &Path,
        units: &[Scan],
        client: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<Record>> {
        let py = self.py;
        let paths = PyList::new(py, units.iter().map(|u| u.abs.as_os_str()))?;
        let summaries = python!(py, "dascore.io.index.indexer", "_scan_with_client")?.call1((
            &paths,
            client,
            &self.progress,
            py.None(),
            &self.on_error,
        ))?;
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
        let records = python!(py, "dascore.io.index.ingest", "summaries_to_records")?
            .call((summaries,), Some(&kwargs))?;
        records.try_iter()?.map(|r| record(&r?)).collect()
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
                py.None().into_bound(py),
            ),
            Problem::Fatal(code, text) => {
                return Err(PyOSError::new_err((
                    *code,
                    text.clone(),
                    path.to_path_buf(),
                )));
            }
        };
        python!(py, "dascore.utils.misc", "report_skipped_source")?.call1((
            msg,
            &self.on_error,
            cause,
        ))?;
        Ok(())
    }
}

impl Host for PyHost<'_> {
    fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>, IndexError> {
        let out = dirs.iter().map(|d| self.unit(d)).collect();
        self.keep(out)
    }

    fn key_problem(&mut self, value: &str) -> Result<Option<String>, IndexError> {
        let py = self.py;
        let out = (|| -> PyResult<Option<String>> {
            let refused = python!(py, "dascore.exceptions", "InvalidInventoryError")?;
            match python!(py, "dascore.utils.misc", "validate_acquisition_key")?.call1((value,)) {
                Ok(_) => Ok(None),
                Err(e) if e.value(py).is_instance(refused)? => {
                    Ok(Some(e.value(py).str()?.extract()?))
                }
                Err(e) => Err(e),
            }
        })();
        self.keep(out)
    }

    fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool, IndexError> {
        let py = self.py;
        let out = (|| -> PyResult<bool> {
            let kwargs = PyDict::new(py);
            kwargs.set_item("to_units", to)?;
            kwargs.set_item("from_units", from)?;
            let refused = python!(py, "dascore.exceptions", "UnitError")?;
            match python!(py, "dascore.units", "convert_units")?.call((1.0,), Some(&kwargs)) {
                Ok(_) => Ok(true),
                Err(e) if e.value(py).is_instance(refused)? => Ok(false),
                Err(e) => Err(e),
            }
        })();
        self.keep(out)
    }

    fn scan(&mut self, root: &Path, units: &[Scan]) -> Result<Vec<Record>, IndexError> {
        let out = self.scanned(root, units);
        self.keep(out)
    }

    fn warn(&mut self, category: Category, message: &str) -> Result<(), IndexError> {
        let py = self.py;
        let out = (|| -> PyResult<()> {
            let class = match category {
                Category::User => py.get_type::<pyo3::exceptions::PyUserWarning>().into_any(),
                Category::Dascore => python!(py, "dascore.warnings", "DASCoreWarning")?.clone(),
            };
            let class = class.cast_into::<pyo3::types::PyType>()?;
            PyErr::warn(py, &class, &std::ffi::CString::new(message)?, 2)
        })();
        self.keep(out)
    }

    fn report(&mut self, problem: &Problem, path: &Path) -> Result<(), IndexError> {
        let out = self.reported(problem, path);
        self.keep(out)
    }

    fn interrupted(&mut self) -> Result<(), IndexError> {
        let out = self.py.check_signals();
        self.keep(out)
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

fn coord(c: &Bound<'_, PyAny>) -> PyResult<Coord> {
    let runs = c
        .getattr("runs")?
        .try_iter()?
        .map(|r| {
            let r = r?;
            let r = r.cast::<PyTuple>()?;
            let num = |i: usize| -> PyResult<Option<f64>> {
                let x = r.get_item(i)?;
                if x.is_none() {
                    Ok(None)
                } else {
                    x.extract().map(Some)
                }
            };
            let int = |i: usize| -> PyResult<Option<i64>> {
                let x = r.get_item(i)?;
                if x.is_none() {
                    Ok(None)
                } else {
                    x.extract().map(Some)
                }
            };
            Ok(Run {
                count: r.get_item(0)?.extract()?,
                min_float: num(1)?,
                max_float: num(2)?,
                step_float: num(3)?,
                min_int: int(4)?,
                max_int: int(5)?,
                step_int: int(6)?,
            })
        })
        .collect::<PyResult<_>>()?;
    let dtype: String = c.getattr("dtype")?.extract()?;
    Ok(Coord {
        name: c.getattr("coord_name")?.extract()?,
        dims: c.getattr("coord_dims")?.extract()?,
        dtype: dtype.clone(),
        def: Def {
            key: c.getattr("def_key")?.extract()?,
            value_kind: c.getattr("value_kind")?.extract()?,
            dtype,
            length: opt(c, "length")?,
            units: opt(c, "units")?,
            is_exact: c.getattr("is_exact")?.is_truthy()?,
            min_float: opt(c, "min_float")?,
            max_float: opt(c, "max_float")?,
            step_float: opt(c, "step_float")?,
            min_int: opt(c, "min_int")?,
            max_int: opt(c, "max_int")?,
            step_int: opt(c, "step_int")?,
            min_str: opt(c, "min_str")?,
            max_str: opt(c, "max_str")?,
            is_relative: flag(c, "is_relative")?,
            step_numerator: opt(c, "step_numerator")?,
            step_denominator: opt(c, "step_denominator")?,
            origin_offset: opt(c, "origin_offset")?,
            run_count: opt(c, "run_count")?,
            runs,
        },
    })
}
