//! Reading a spool's patches in order: `iterate` with a read-ahead
//! window, `load` into a memory spool, `map` over them, and `stack` them.
//! The read-ahead, the mapping and the stacking are dascore's own helpers,
//! which take any spool.

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyString};

use super::state;
use crate::errors::dascore;
use crate::py::Maybe;

/// Yield patches in order while a background thread loads ahead.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#iterate>.
#[pyfunction]
#[pyo3(signature = (spool, *, max_in_flight = Maybe::Omitted))]
pub fn spool_iterate<'py>(
    spool: &Bound<'py, PyAny>,
    max_in_flight: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let window = max_in_flight.or(PyInt::new(py, 2).into_any());
    let integral = python!(py, "numbers", "Integral")?;
    if window.is_instance_of::<PyBool>() || !window.is_instance(integral)? || window.lt(0)? {
        let msg = "max_in_flight must be a non-negative integer.";
        return Err(dascore(py, "ParameterError", msg));
    }
    let window = python!(py, "builtins", "int")?.call1((window,))?;
    python!(py, "dasrust._borrowed", "_prefetch")?.call1((spool, window))
}

/// Read every patch into memory and return a spool holding them.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#load>.
#[pyfunction]
pub fn spool_load<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    s.get().check(py)?;
    let rel = s.get().framed_rows(py)?;
    // read at each call, so a test can stand in for psutil
    let available = python!(py, "dasrust._borrowed", "live")?
        .call1(("spool_available_memory",))?
        .call0()?;
    if !available.is_none() {
        let available: i64 = available.extract()?;
        let lazy = s.get().lazy_live(py)?;
        let needed = dasrust_core::catalog::size::bytes_to_load(&rel, &|p| lazy.contains(p));
        if needed > available {
            let format = python!(py, "rich.filesize", "decimal")?;
            let msg = format!(
                "Loading this spool needs about {} of memory but {} is available. Load a \
                 selection, or iterate the spool and keep only what each patch yields.",
                format.call1((needed,))?,
                format.call1((available,))?
            );
            return Err(dascore(py, "InsufficientMemoryError", msg));
        }
    }
    // everything is read, so a lazy backend's patches are read onto the
    // backend it computes on
    let mut reader = spool.clone();
    if let Some(on) = super::backend::of(spool)?
        && on.is_instance(python!(py, "dascore.extensions", "LazyBackend")?)?
    {
        reader = reader.call_method1("set_backend", (on.getattr("compute")?,))?;
    }
    let patches = PyList::empty(py);
    let mut seen = std::collections::HashSet::new();
    for patch in reader.try_iter()? {
        let patch = patch?.call_method0("load")?;
        let key: String = patch.getattr("_instance_id")?.str()?.extract()?;
        let patch = if seen.contains(&key) {
            patch.call_method0("new")?
        } else {
            patch
        };
        seen.insert(key);
        patches.append(patch)?;
    }
    super::inventory::loaded(spool, spool.get_type().call1((patches,))?)
}

/// Map a function of all the contents of the spool.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#map>.
#[pyfunction]
#[pyo3(signature = (spool, func, *, client = None, size = None, progress = Maybe::Omitted, **kwargs))]
pub fn spool_map<'py>(
    spool: &Bound<'py, PyAny>,
    func: &Bound<'py, PyAny>,
    client: Option<Bound<'py, PyAny>>,
    size: Option<Bound<'py, PyAny>>,
    progress: Maybe<'py>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let all = PyDict::new(py);
    if let Some(kwargs) = kwargs {
        all.update(kwargs.as_mapping())?;
    }
    all.set_item("client", client)?;
    all.set_item("size", size)?;
    all.set_item(
        "progress",
        progress.or(PyString::new(py, "standard").into_any()),
    )?;
    python!(py, "dasrust._borrowed", "_spool_map")?.call((spool, func), Some(&all))
}

/// Stack (add) all patches compatible with the first together.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#stack>.
#[pyfunction]
#[pyo3(signature = (spool, dim_vary = None, check_behavior = Maybe::Omitted))]
pub fn spool_stack<'py>(
    spool: &Bound<'py, PyAny>,
    dim_vary: Option<Bound<'py, PyAny>>,
    check_behavior: Maybe<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let check = check_behavior.or(PyString::new(py, "warn").into_any());
    let stack = python!(py, "dascore", "Spool")?.getattr("stack")?;
    // dascore's patch over the first one's coordinates, made dasrust's
    crate::patch::from_dascore(&stack.call1((spool, dim_vary, check))?)
}
