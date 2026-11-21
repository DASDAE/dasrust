//! Engine errors raised as dascore's exception classes, and engine warnings
//! issued as dascore issues them.

use daso3_core::coords::error::{Arg, Error, Kind, WarningKind, take_warnings};
use pyo3::exceptions::{
    PyAssertionError, PyIndexError, PyKeyError, PyMemoryError, PyNotImplementedError,
    PyOverflowError, PyTypeError, PyValueError, PyZeroDivisionError,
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
/// coordinate the call was made on and `inputs` for the call's arguments.
fn args<'py>(
    py: Python<'py>,
    args: &[Arg],
    this: Option<&Bound<'py, PyAny>>,
    inputs: &[Bound<'py, PyAny>],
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
            Arg::NumSet(ns) => {
                let items = ns
                    .iter()
                    .map(|n| num_out(py, *n))
                    .collect::<PyResult<Vec<_>>>()?;
                PySet::new(py, items)?.into_any()
            }
            Arg::StrSet(names) => PySet::new(py, names)?.into_any(),
            Arg::CoordDTypes(ds) => {
                let items = ds
                    .iter()
                    .map(|d| dtype_out(py, d))
                    .collect::<PyResult<Vec<_>>>()?;
                PySet::new(py, items)?.into_any()
            }
            // the engine object, shown as the public coordinate it stands for
            Arg::This => match this {
                Some(obj) => py
                    .import("daso3.core._edge")?
                    .getattr("wrap")?
                    .call1((obj,))?,
                None => PyString::new(py, "<coordinate>").into_any(),
            },
            Arg::Coord(c) => crate::manager::public(py, &crate::manager::engine_object(py, c)?)?,
            Arg::Given(_) => PyString::new(py, "").into_any(),
            Arg::Input(i) => inputs
                .get(*i)
                .cloned()
                .unwrap_or_else(|| PyString::new(py, "?").into_any()),
            Arg::Column(c) => {
                crate::convert::column_out(py, c, &CoordDType::native(c.dtype()), &[c.len()])?
            }
        });
    }
    PyTuple::new(py, out)
}

fn format<'py>(
    py: Python<'py>,
    template: &str,
    a: &[Arg],
    this: Option<&Bound<'py, PyAny>>,
    inputs: &[Bound<'py, PyAny>],
) -> PyResult<String> {
    if a.is_empty() {
        return Ok(template.replace("{{", "{").replace("}}", "}"));
    }
    PyString::new(py, template)
        .call_method1("format", args(py, a, this, inputs)?)?
        .extract()
}

/// The exception an engine error is raised as.
pub fn to_py(py: Python<'_>, error: Error, this: Option<&Bound<'_, PyAny>>) -> PyErr {
    to_py_with(py, error, this, &[])
}

thread_local! {
    static DEFERRED: std::cell::RefCell<Vec<PyErr>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Hold an exception a conversion raised, to raise where it is read.
pub fn defer(error: PyErr) -> usize {
    DEFERRED.with(|d| {
        let mut held = d.borrow_mut();
        held.push(error);
        held.len() - 1
    })
}

/// The held exception an error stands for, if it is still held.
fn deferred(py: Python<'_>, error: &Error) -> Option<PyErr> {
    let at = error.args.iter().find_map(|a| match a {
        Arg::Given(i) => Some(*i),
        _ => None,
    })?;
    DEFERRED.with(|d| d.borrow().get(at).map(|e| e.clone_ref(py)))
}

/// The exception an engine error is raised as, its message formatted with
/// the call's own arguments.
pub fn to_py_with<'py>(
    py: Python<'py>,
    error: Error,
    this: Option<&Bound<'py, PyAny>>,
    inputs: &[Bound<'py, PyAny>],
) -> PyErr {
    if let Some(given) = deferred(py, &error) {
        return given;
    }
    let message = match format(py, &error.template, &error.args, this, inputs) {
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
    let err = match error.kind {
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
        Kind::Key => PyKeyError::new_err(message),
        Kind::Memory => PyMemoryError::new_err(message),
    };
    if let Some(model) = error.validated {
        return validation_error(py, err, model).unwrap_or_else(|e| e);
    }
    err
}

/// The pydantic `ValidationError` dascore's constructor raises around an
/// error; the input it shows is not reproduced.
fn validation_error(py: Python<'_>, inner: PyErr, model: &str) -> PyResult<PyErr> {
    let kind = if inner.is_instance_of::<PyAssertionError>(py) {
        "assertion_error"
    } else {
        "value_error"
    };
    let line = PyDict::new(py);
    line.set_item("type", kind)?;
    line.set_item("loc", PyTuple::empty(py))?;
    line.set_item("input", py.None())?;
    let context = PyDict::new(py);
    context.set_item("error", inner.value(py))?;
    line.set_item("ctx", context)?;
    let class = py.import("pydantic_core")?.getattr("ValidationError")?;
    let out = class.call_method1("from_exception_data", (model, [line]))?;
    Ok(PyErr::from_value(out))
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
        };
        let message = format(py, &w.template, &w.args, this, &[])?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("skip_file_prefixes", prefixes(py)?)?;
        warn.call((message, category), Some(&kwargs))?;
    }
    Ok(())
}

/// Labels past which an engine call runs detached from the interpreter.
pub const DETACHED: usize = 1 << 16;

/// Run an engine call over `samples` labels: detached from the interpreter
/// past `DETACHED` of them, then its warnings issued and its error raised as
/// dascore would.
pub fn engine<T: Send>(
    py: Python<'_>,
    this: Option<&Bound<'_, PyAny>>,
    samples: usize,
    call: impl FnOnce() -> daso3_core::coords::error::Result<T> + Send,
) -> PyResult<T> {
    engine_with(py, this, &[], samples, call)
}

/// `engine`, with the call's arguments for its messages.
pub fn engine_with<'py, T: Send>(
    py: Python<'py>,
    this: Option<&Bound<'py, PyAny>>,
    inputs: &[Bound<'py, PyAny>],
    samples: usize,
    call: impl FnOnce() -> daso3_core::coords::error::Result<T> + Send,
) -> PyResult<T> {
    let out = if samples >= DETACHED {
        py.detach(call)
    } else {
        call()
    };
    issue_warnings(py, this)?;
    let out = out.map_err(|e| to_py_with(py, e, this, inputs));
    DEFERRED.with(|d| d.borrow_mut().clear());
    out
}
