//! Python objects the bindings call: dascore's helpers, numpy, pint.

/// The Python object `module.name`, imported once per call site.
macro_rules! python {
    ($py:expr, $module:literal, $name:literal) => {{
        static CELL: pyo3::sync::PyOnceLock<pyo3::Py<pyo3::PyAny>> = pyo3::sync::PyOnceLock::new();
        CELL.import($py, $module, $name)
    }};
}

use pyo3::IntoPyObjectExt;
use pyo3::call::PyCallArgs;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `func(*args, **kwargs)` with keywords given as pairs.
pub fn call_kw<'py>(
    func: &Bound<'py, PyAny>,
    args: impl PyCallArgs<'py>,
    kwargs: &[(&str, Bound<'py, PyAny>)],
) -> PyResult<Bound<'py, PyAny>> {
    let dict = PyDict::new(func.py());
    for (key, value) in kwargs {
        dict.set_item(key, value)?;
    }
    func.call(args, Some(&dict))
}

/// A Python value from a Rust one.
pub fn obj<'py, T: IntoPyObject<'py>>(py: Python<'py>, value: T) -> PyResult<Bound<'py, PyAny>> {
    value.into_bound_py_any(py)
}

/// dascore's `max_index_runs` setting.
pub fn max_index_runs(py: Python<'_>) -> PyResult<usize> {
    python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("max_index_runs")?
        .extract()
}

/// dascore's `dtype_time_like` of a dtype or array.
pub fn time_like(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    python!(value.py(), "dascore.utils.time", "dtype_time_like")?
        .call1((value,))?
        .is_truthy()
}

/// A flag read as Python reads one: by its truth.
pub struct Truth(pub bool);

impl<'a, 'py> FromPyObject<'a, 'py> for Truth {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Truth> {
        obj.is_truthy().map(Truth)
    }
}

/// An argument left out, told apart from one given (as None, say).
pub enum Maybe<'py> {
    Omitted,
    Given(Bound<'py, PyAny>),
}

impl<'a, 'py> FromPyObject<'a, 'py> for Maybe<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Maybe<'py>> {
        Ok(Maybe::Given(obj.to_owned()))
    }
}

impl<'py> Maybe<'py> {
    /// The value given, or this default where it was left out.
    pub fn or(self, default: Bound<'py, PyAny>) -> Bound<'py, PyAny> {
        match self {
            Maybe::Given(value) => value,
            Maybe::Omitted => default,
        }
    }
}
