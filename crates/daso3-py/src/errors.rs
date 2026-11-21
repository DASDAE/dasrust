//! Engine errors raised as dascore's exception classes, and engine warnings
//! issued as dascore issues them.

use daso3_core::coords::error::{Arg, Error, Kind, WarningKind, take_warnings};
use pyo3::exceptions::{
    PyAssertionError, PyIndexError, PyNotImplementedError, PyOverflowError, PyTypeError,
    PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PySet, PyString, PyTuple};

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

/// The exception an engine error is raised as, its message formatted with
/// the call's own arguments.
pub fn to_py_with<'py>(
    py: Python<'py>,
    error: Error,
    this: Option<&Bound<'py, PyAny>>,
    inputs: &[Bound<'py, PyAny>],
) -> PyErr {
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
    let validator = error.validator.clone();
    let err = match error.kind {
        Kind::UFunc => numpy_refusal(py, &error).unwrap_or_else(|e| e),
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
    };
    match validator {
        Some(v) => validation_error(py, err, &v).unwrap_or_else(|e| e),
        None => err,
    }
}

/// numpy's own exception for a ufunc it has no loop for, raised by asking
/// numpy to run it on zeros of the operand dtypes.
fn numpy_refusal(py: Python<'_>, error: &Error) -> PyResult<PyErr> {
    let (Some(Arg::Str(op)), Some(Arg::DType(a)), Some(Arg::DType(b))) =
        (error.args.first(), error.args.get(1), error.args.get(2))
    else {
        return Ok(PyTypeError::new_err(error.template.clone()));
    };
    let np = crate::convert::numpy(py)?;
    let zero = |d: &daso3_core::values::DType| {
        np.getattr("zeros")?
            .call1(((), dtype_out(py, &CoordDType::native(d.clone()))?))
    };
    match np.getattr(op.as_str())?.call1((zero(a)?, zero(b)?)) {
        Err(e) => Ok(e),
        Ok(_) => Ok(PyTypeError::new_err(format!(
            "ufunc '{op}' cannot use operands with types {a} and {b}"
        ))),
    }
}

/// The pydantic `ValidationError` dascore's constructor raises around an
/// error, its input rebuilt as the call site passed it.
fn validation_error(
    py: Python<'_>,
    inner: PyErr,
    v: &daso3_core::coords::error::Validator,
) -> PyResult<PyErr> {
    use daso3_core::coords::error::Site;
    use daso3_core::coords::run::Run;
    let site = match v.site {
        Site::Range => "range",
        Site::Blank => "blank",
        Site::Labels => "labels",
        Site::WithRuns => "with_runs",
        Site::Concat => "concat",
        Site::Units => "units",
        Site::Runs => "runs",
    };
    let sources = PyDict::new(py);
    let mut runs = vec![];
    for run in &v.runs {
        if let Run::Labels(w) = run {
            let array = crate::convert::store_array(py, &w.store)?;
            sources.set_item(w.store.id().to_string(), &array)?;
            if v.arrays {
                runs.push(crate::convert::window_view(
                    py, &array, w.offset, w.count, w.stride,
                )?);
                continue;
            }
        }
        runs.push(crate::coord::run_out(py, run)?.into_any());
    }
    let dtype = match &v.dtype {
        Some(d) => dtype_out(py, d)?,
        None => py.None().into_bound(py),
    };
    let step = match v.step {
        Some(s) => num_out(py, s)?.into_bound(py),
        None => py.None().into_bound(py),
    };
    let build = py.import("daso3.core._view")?.getattr("validation_error")?;
    let error = inner.value(py).clone();
    let out = build.call1((
        site,
        PyList::new(py, runs)?,
        sources,
        v.units.as_deref(),
        dtype,
        step,
        error,
    ))?;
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
            WarningKind::Runtime => py
                .get_type::<pyo3::exceptions::PyRuntimeWarning>()
                .into_any(),
        };
        let message = format(py, &w.template, &w.args, this, &[])?;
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

/// `engine`, with the call's arguments for its messages.
pub fn engine_with<'py, T>(
    py: Python<'py>,
    this: Option<&Bound<'py, PyAny>>,
    inputs: &[Bound<'py, PyAny>],
    call: impl FnOnce() -> daso3_core::coords::error::Result<T>,
) -> PyResult<T> {
    let out = call();
    issue_warnings(py, this)?;
    out.map_err(|e| to_py_with(py, e, this, inputs))
}
