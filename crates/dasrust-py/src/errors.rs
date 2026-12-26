//! Engine errors raised as dascore's exception classes, and engine warnings
//! issued as dascore issues them.

use dasrust_core::error::{Arg, Category, Error, Given, Kind, Warning, take_warnings};
use pyo3::exceptions::{
    PyAssertionError, PyIndexError, PyKeyError, PyMemoryError, PyNotImplementedError, PyOSError,
    PyOverflowError, PyTypeError, PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PySet, PyString, PyTuple, PyType};

use crate::convert::{dtype_out, num_out};
use crate::py::obj;
use dasrust_core::values::CoordDType;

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
        Ok::<_, PyErr>(PyTuple::new(py, [dir("dasrust")?, dir("dascore")?])?.unbind())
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
    let set = |items: PyResult<Vec<Bound<'py, PyAny>>>| {
        Ok::<_, PyErr>(PySet::new(py, items?)?.into_any())
    };
    let text = |s: &str| PyString::new(py, s).into_any();
    let mut out: Vec<Bound<'py, PyAny>> = vec![];
    for arg in args {
        out.push(match arg {
            Arg::Num(n) => num_out(py, *n)?,
            Arg::Int(i) => obj(py, i)?,
            Arg::Float(f) => obj(py, f)?,
            Arg::Str(s) => text(s),
            Arg::DType(d) => dtype_out(py, &CoordDType::native(d.clone()))?,
            Arg::NumSet(ns) => set(ns.iter().map(|n| num_out(py, *n)).collect())?,
            Arg::CoordDTypes(ds) => set(ds.iter().map(|d| dtype_out(py, d)).collect())?,
            Arg::Difference(first, second) => {
                PySet::new(py, first)?.sub(PySet::new(py, second)?)?
            }
            Arg::This => this.cloned().unwrap_or_else(|| text("the coordinate")),
            Arg::Coord(c) => {
                let c = c
                    .downcast_ref::<dasrust_core::coords::Coord>()
                    .expect("an error's coordinate is a Coord, the one type the core puts there");
                crate::public::coord_out(py, c.clone())?.into_bound(py)
            }
            Arg::Given(_) => text(""),
            Arg::Input(i) => inputs.get(*i).cloned().unwrap_or_else(|| text("?")),
            Arg::Column(c) => crate::convert::flat_out(py, c)?,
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

/// A dascore exception, by class name, with a message.
pub fn dascore<'py>(py: Python<'py>, class: &str, message: impl IntoPyObject<'py>) -> PyErr {
    let exceptions = py.import("dascore.exceptions");
    match exceptions.and_then(|m| m.getattr(class)?.call1((message,))) {
        Ok(exc) => PyErr::from_value(exc),
        Err(e) => e,
    }
}

/// The exception an engine error is raised as.
pub fn to_py(py: Python<'_>, error: Error, this: Option<&Bound<'_, PyAny>>) -> PyErr {
    to_py_with(py, error, this, &[])
}

/// An engine result as Python's: its error raised as `to_py` raises it.
pub trait Raised<T> {
    fn raised(self, py: Python<'_>) -> PyResult<T>;
}

impl<T> Raised<T> for dasrust_core::error::Result<T> {
    fn raised(self, py: Python<'_>) -> PyResult<T> {
        self.map_err(|e| to_py(py, e, None))
    }
}

/// An exception a conversion raised, carried by the error that stands for
/// it to where dispatch reads the argument.
pub fn defer(error: PyErr) -> Arg {
    Arg::Given(Given(std::sync::Arc::new(error)))
}

/// An exception a callback the engine made raised, carried back through it.
pub fn host(error: PyErr) -> Error {
    Error::host(Given(std::sync::Arc::new(error)))
}

/// The exception an error stands for, if a conversion or a callback raised
/// one.
pub fn deferred(py: Python<'_>, error: &Error) -> Option<PyErr> {
    error.args.iter().find_map(|a| match a {
        Arg::Given(Given(held)) => held.downcast_ref::<PyErr>().map(|e| e.clone_ref(py)),
        _ => None,
    })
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
    let dascore = |name: &str| dascore(py, name, message.clone());
    let err = match error.kind {
        Kind::Coord => dascore("CoordError"),
        Kind::Parameter => dascore("ParameterError"),
        Kind::CoordSort => dascore("CoordSortError"),
        Kind::CoordData => dascore("CoordDataError"),
        Kind::CoordMerge => dascore("CoordMergeError"),
        Kind::AttributeMerge => dascore("AttributeMergeError"),
        Kind::PatchBroadcast => dascore("PatchBroadcastError"),
        Kind::PatchCoordinate => dascore("PatchCoordinateError"),
        Kind::Patch => dascore("PatchError"),
        Kind::MissingPatch => dascore("MissingPatchError"),
        Kind::TimeOverflow => dascore("TimeOverflowError"),
        Kind::Chunk => dascore("ChunkError"),
        Kind::NoOutput => match python!(py, "dasrust._borrowed", "_NoOutputError")
            .and_then(|class| class.call1((message,)))
        {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        },
        Kind::Unit => dascore("UnitError"),
        Kind::FilterValue => dascore("FilterValueError"),
        Kind::InvalidSpoolQuery => dascore("InvalidSpoolQueryError"),
        Kind::InvalidSpool => dascore("InvalidSpoolError"),
        Kind::InvalidIndex => dascore("InvalidIndexError"),
        Kind::InvalidIndexVersion => dascore("InvalidIndexVersionError"),
        Kind::Os => PyOSError::new_err(message),
        Kind::Axis => match crate::convert::numpy(py).and_then(|np| {
            np.getattr("exceptions")?
                .getattr("AxisError")?
                .call1((message,))
        }) {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        },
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
pub fn validation_error(py: Python<'_>, inner: PyErr, model: &str) -> PyResult<PyErr> {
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

/// The Python class a warning is issued as.
pub fn category(py: Python<'_>, category: Category) -> PyResult<Bound<'_, PyType>> {
    let class = match category {
        Category::User => py.get_type::<pyo3::exceptions::PyUserWarning>().into_any(),
        Category::DasCore => python!(py, "dascore.warnings", "DASCoreWarning")?.clone(),
    };
    Ok(class.cast_into::<PyType>()?)
}

/// Issue a warning from the first frame outside dasrust and dascore, its
/// message formatted with the call's own arguments.
pub fn warn_with(py: Python<'_>, warning: &Warning, inputs: &[Bound<'_, PyAny>]) -> PyResult<()> {
    let message = format(py, &warning.template, &warning.args, None, inputs)?;
    let class = category(py, warning.category)?;
    let message = std::ffi::CString::new(message)?;
    PyErr::warn(py, &class, &message, user_level(py)?)
}

/// How many Python frames, from the innermost, lie inside dasrust and
/// dascore, plus one: the stack level of the caller's frame.
fn user_level(py: Python<'_>) -> PyResult<i32> {
    let prefixes: Vec<String> = prefixes(py)?.extract()?;
    let mut frame = py.import("sys")?.call_method1("_getframe", (0,))?;
    let mut level = 1;
    loop {
        let file: String = frame.getattr("f_code")?.getattr("co_filename")?.extract()?;
        let back = frame.getattr("f_back")?;
        if back.is_none() || !prefixes.iter().any(|p| file.starts_with(p)) {
            return Ok(level);
        }
        (frame, level) = (back, level + 1);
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
        let category = category(py, w.category)?;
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
    call: impl FnOnce() -> dasrust_core::error::Result<T> + Send,
) -> PyResult<T> {
    engine_with(py, this, &[], samples, call)
}

/// `engine`, with the call's arguments for its messages.
pub fn engine_with<'py, T: Send>(
    py: Python<'py>,
    this: Option<&Bound<'py, PyAny>>,
    inputs: &[Bound<'py, PyAny>],
    samples: usize,
    call: impl FnOnce() -> dasrust_core::error::Result<T> + Send,
) -> PyResult<T> {
    let out = if samples >= DETACHED {
        py.detach(call)
    } else {
        call()
    };
    issue_warnings(py, this)?;
    out.map_err(|e| to_py_with(py, e, this, inputs))
}
