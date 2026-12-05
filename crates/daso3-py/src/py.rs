//! Python objects the bindings call (dascore's helpers, numpy, pint), and
//! the small Python values they build and read.

/// The Python object `module.name`, imported once per call site.
macro_rules! python {
    ($py:expr, $module:literal, $name:literal) => {{
        static CELL: pyo3::sync::PyOnceLock<pyo3::Py<pyo3::PyAny>> = pyo3::sync::PyOnceLock::new();
        CELL.import($py, $module, $name)
    }};
}

use daso3_core::coords::index::Slice;
use pyo3::IntoPyObjectExt;
use pyo3::call::PyCallArgs;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PySlice, PyTuple};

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

/// A dict of one keyword argument, as a call takes it.
pub fn kwarg<'py>(
    py: Python<'py>,
    key: impl IntoPyObject<'py>,
    value: impl IntoPyObject<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item(key, value)?;
    Ok(out)
}

/// None.
pub fn none(py: Python<'_>) -> Bound<'_, PyAny> {
    py.None().into_bound(py)
}

/// dascore's `max_index_runs` setting.
pub fn max_index_runs(py: Python<'_>) -> PyResult<usize> {
    python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("max_index_runs")?
        .extract()
}

/// Whether the public provenance setting keeps ids.
pub fn ids_enabled(py: Python<'_>) -> PyResult<bool> {
    python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("patch_provenance")?
        .ne("disabled")
}

/// dascore's `dtype_time_like` of a dtype or array.
pub fn time_like(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    python!(value.py(), "dascore.utils.time", "dtype_time_like")?
        .call1((value,))?
        .is_truthy()
}

/// Whether a value is an int, Python's or numpy's.
pub fn is_int(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let integer = python!(value.py(), "numpy", "integer")?;
    Ok(value.is_instance_of::<PyInt>() || value.is_instance(integer)?)
}

/// dascore's `iterate`: None as nothing, a string as one, else its items.
pub fn iterate<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    python!(value.py(), "daso3._borrowed", "iterate")?
        .call1((value,))?
        .try_iter()?
        .collect()
}

/// Names from an iterable.
pub fn strings(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    value.try_iter()?.map(|x| x?.extract()).collect()
}

/// A Python slice of an engine one.
pub fn slice_out(py: Python<'_>, s: Slice) -> PyResult<Bound<'_, PyAny>> {
    py.get_type::<PySlice>().call1((s.start, s.stop, s.step))
}

/// `slice(None)`.
pub fn slice_all(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    slice_out(py, Slice::ALL)
}

/// A Python int as a position, held within an i64 past it: no length
/// reaches the limit, so a slice clips either alike.
pub fn held_index(int: &Bound<'_, PyAny>) -> PyResult<i64> {
    match int.extract() {
        Ok(v) => Ok(v),
        Err(_) if int.lt(0)? => Ok(i64::MIN + 1),
        Err(_) => Ok(i64::MAX),
    }
}

/// A Python slice's ends as positions (`operator.index` of each, held
/// within an i64): None is open, and `...` too where `dots`.
pub fn slice_in(value: &Bound<'_, PyAny>, dots: bool) -> PyResult<Slice> {
    let end = |name: &str| -> PyResult<Option<i64>> {
        let x = value.getattr(name)?;
        if x.is_none() || (dots && x.is(value.py().Ellipsis())) {
            return Ok(None);
        }
        let index = python!(value.py(), "operator", "index")?;
        held_index(&index.call1((x,))?).map(Some)
    };
    Ok(Slice {
        start: end("start")?,
        stop: end("stop")?,
        step: end("step")?,
    })
}

/// The key indexing one axis of `ndim` by `key`, and every other whole.
pub fn along<'py>(
    py: Python<'py>,
    ndim: usize,
    axis: usize,
    key: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let all = slice_all(py)?;
    let parts = (0..ndim).map(|i| if i == axis { key.clone() } else { all.clone() });
    PyTuple::new(py, parts)
}

/// The blocks of code the current context has open, innermost last, each
/// an `(owner, payload)` pair: a context variable, so a `with` object
/// shared by threads or tasks closes, in each, the block it opened there.
fn blocks(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static VAR: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    VAR.get_or_try_init(py, || {
        let kwargs = PyDict::new(py);
        kwargs.set_item("default", PyTuple::empty(py))?;
        python!(py, "contextvars", "ContextVar")?
            .call(("daso3_blocks",), Some(&kwargs))
            .map(Bound::unbind)
    })
    .map(|v| v.bind(py))
}

/// Note a block `owner` opened here, with what closing it needs.
pub fn open_block(owner: &Bound<'_, PyAny>, payload: Bound<'_, PyAny>) -> PyResult<()> {
    let py = owner.py();
    let var = blocks(py)?;
    let mut open: Vec<Bound<'_, PyAny>> = var
        .call_method0("get")?
        .try_iter()?
        .collect::<PyResult<_>>()?;
    open.push(PyTuple::new(py, [owner.clone(), payload])?.into_any());
    var.call_method1("set", (PyTuple::new(py, open)?,))?;
    Ok(())
}

/// The payload of the latest block `owner` opened here, which closes; None
/// where it has none open here.
pub fn close_block<'py>(owner: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = owner.py();
    let var = blocks(py)?;
    let mut open: Vec<Bound<'_, PyAny>> = var
        .call_method0("get")?
        .try_iter()?
        .collect::<PyResult<_>>()?;
    let mut at = None;
    for (k, entry) in open.iter().enumerate().rev() {
        if entry.get_item(0)?.is(owner) {
            at = Some(k);
            break;
        }
    }
    let Some(at) = at else {
        return Ok(None);
    };
    let entry = open.remove(at);
    var.call_method1("set", (PyTuple::new(py, open)?,))?;
    Ok(Some(entry.get_item(1)?))
}

/// `with context as entered: body(entered)`, for a context that never
/// suppresses an exception: it exits with the body's exception, which is
/// raised again.
pub fn within<'py, T>(
    context: &Bound<'py, PyAny>,
    body: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<T> {
    let py = context.py();
    let entered = context.call_method0("__enter__")?;
    match body(&entered) {
        Ok(out) => {
            context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
            Ok(out)
        }
        Err(error) => {
            let (kind, value) = (error.get_type(py), error.value(py));
            context.call_method1("__exit__", (kind, value, error.traceback(py)))?;
            Err(error)
        }
    }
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
#[derive(Default)]
pub enum Maybe<'py> {
    #[default]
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
