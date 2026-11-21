//! Engine errors raised as dascore's exception classes, and engine warnings
//! issued as dascore issues them.

use daso3_core::coords::error::{Arg, Error, Kind, WarningKind, take_warnings};
use pyo3::exceptions::{
    PyAssertionError, PyIndexError, PyNotImplementedError, PyOverflowError, PyTypeError,
    PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PySet, PyString, PyTuple};

use crate::convert::{dtype_out, num_out};
use daso3_core::coords::numeric::CoordDType;

static PREFIXES: PyOnceLock<Py<PyTuple>> = PyOnceLock::new();

/// The packages a warning is never attributed to.
fn prefixes(py: Python<'_>) -> PyResult<&Bound<'_, PyTuple>> {
    let tuple = PREFIXES.get_or_try_init(py, || {
        let dir = |name: &str| -> PyResult<String> {
            let file: String = py.import(name)?.getattr("__file__")?.extract()?;
            let parent = std::path::Path::new(&file)
                .parent()
                .map(|p| p.display().to_string());
            Ok(parent.unwrap_or(file))
        };
        Ok::<_, PyErr>(PyTuple::new(py, [dir("daso3")?, dir("dascore")?])?.unbind())
    })?;
    Ok(tuple.bind(py))
}

/// A message's arguments as Python objects; `this` stands for the
/// coordinate the call was made on.
fn args<'py>(
    py: Python<'py>,
    args: &[Arg],
    this: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut out: Vec<Bound<'py, PyAny>> = vec![];
    for arg in args {
        out.push(match arg {
            Arg::Num(n) => num_out(py, *n)?.into_bound(py),
            Arg::Int(i) => i.into_pyobject(py)?.into_any(),
            Arg::Float(f) => f.into_pyobject(py)?.into_any(),
            Arg::Str(s) => PyString::new(py, s).into_any(),
            Arg::DType(d) => dtype_out(py, &CoordDType::native(d.clone()))?,
            Arg::DTypeSet(ds) => {
                let items = ds
                    .iter()
                    .map(|d| dtype_out(py, &CoordDType::native(d.clone())))
                    .collect::<PyResult<Vec<_>>>()?;
                PySet::new(py, items)?.into_any()
            }
            // the engine object, shown as the public coordinate it stands for
            Arg::This | Arg::Input(_) => match this {
                Some(obj) => py
                    .import("daso3.core._edge")?
                    .getattr("wrap")?
                    .call1((obj,))?,
                None => PyString::new(py, "<coordinate>").into_any(),
            },
        });
    }
    PyTuple::new(py, out)
}

fn format<'py>(
    py: Python<'py>,
    template: &str,
    a: &[Arg],
    this: Option<&Bound<'py, PyAny>>,
) -> PyResult<String> {
    if a.is_empty() {
        return Ok(template.replace("{{", "{").replace("}}", "}"));
    }
    PyString::new(py, template)
        .call_method1("format", args(py, a, this)?)?
        .extract()
}

/// The exception an engine error is raised as.
pub fn to_py(py: Python<'_>, error: Error, this: Option<&Bound<'_, PyAny>>) -> PyErr {
    let message = match format(py, &error.template, &error.args, this) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let dascore = |name: &str| -> PyErr {
        match py
            .import("dascore.exceptions")
            .and_then(|m| m.getattr(name))
        {
            Ok(class) => match class.call1((message.clone(),)) {
                Ok(exc) => PyErr::from_value(exc),
                Err(e) => e,
            },
            Err(e) => e,
        }
    };
    match error.kind {
        Kind::Coord => dascore("CoordError"),
        Kind::Parameter => dascore("ParameterError"),
        Kind::CoordSort => dascore("CoordSortError"),
        Kind::CoordData => dascore("CoordDataError"),
        Kind::PatchBroadcast => dascore("PatchBroadcastError"),
        Kind::TimeOverflow => dascore("TimeOverflowError"),
        Kind::Value => PyValueError::new_err(message),
        Kind::Index => PyIndexError::new_err(message),
        Kind::Type => PyTypeError::new_err(message),
        Kind::Overflow => PyOverflowError::new_err(message),
        Kind::ZeroDivision => PyZeroDivisionError::new_err(message),
        Kind::NotImplemented => PyNotImplementedError::new_err(message),
        Kind::Assertion => PyAssertionError::new_err(message),
    }
}

/// Issue the warnings an engine call held, in order.
pub fn issue_warnings(py: Python<'_>, this: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let held = take_warnings();
    if held.is_empty() {
        return Ok(());
    }
    let warn = py.import("warnings")?.getattr("warn")?;
    for w in held {
        let category = match w.kind {
            WarningKind::DasCore => py.import("dascore.warnings")?.getattr("DASCoreWarning")?,
            WarningKind::User => py.get_type::<pyo3::exceptions::PyUserWarning>().into_any(),
            WarningKind::Runtime => py
                .get_type::<pyo3::exceptions::PyRuntimeWarning>()
                .into_any(),
        };
        let message = format(py, &w.template, &w.args, this)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("skip_file_prefixes", prefixes(py)?)?;
        warn.call((message, category), Some(&kwargs))?;
    }
    Ok(())
}

/// Run an engine call: issue its warnings, then raise its error as dascore would.
pub fn engine<T>(
    py: Python<'_>,
    this: Option<&Bound<'_, PyAny>>,
    call: impl FnOnce() -> daso3_core::coords::error::Result<T>,
) -> PyResult<T> {
    let out = call();
    issue_warnings(py, this)?;
    out.map_err(|e| to_py(py, e, this))
}
