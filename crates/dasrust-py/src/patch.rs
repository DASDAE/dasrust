//! What dasrust's `Patch` adds to dascore's: data read once when asked for,
//! and the methods whose kernels are given lazy data unread, so the
//! windows, transposes and squeezes they take compose on the recipe.

use std::cell::Cell;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::lazy::LazyArray;
use crate::py::kwarg;

thread_local! {
    /// The patch whose data a `Lazily` method is running on, unread.
    static COMPOSING: Cell<usize> = const { Cell::new(0) };
}

/// The patch a method runs on, unread, until dropped.
struct Composing(usize);

impl Composing {
    fn enter(patch: &Bound<'_, PyAny>) -> Composing {
        Composing(COMPOSING.replace(patch.as_ptr() as usize))
    }
}

impl Drop for Composing {
    fn drop(&mut self) {
        COMPOSING.set(self.0);
    }
}

/// The lazy array a patch holds, if it holds one it has not read; metadata
/// holds none, and dascore's operation refuses it.
fn unread<'py>(patch: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, LazyArray>>> {
    let data = patch.getattr_opt(pyo3::intern!(patch.py(), "_data"))?;
    Ok(data
        .and_then(|x| x.cast_into::<LazyArray>().ok())
        .filter(|x| !x.get().is_filled(patch.py())))
}

/// Return the data contained in patch: lazy data are read once, then held
/// read-only.
///
/// See <https://dascore.org/api/dascore/core/patch/Patch.html#data>.
#[pyfunction]
pub fn patch_data<'py>(patch: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = patch.py();
    let data = patch.getattr(pyo3::intern!(py, "_data"))?;
    match data.cast::<LazyArray>() {
        Ok(lazy) if COMPOSING.get() != patch.as_ptr() as usize => lazy.get().data(py).cloned(),
        _ => Ok(data),
    }
}

/// Return the patch with its data read into memory, keeping its id.
///
/// See <https://dascore.org/api/dascore/core/patch/Patch.html#load>.
#[pyfunction]
pub fn patch_load<'py>(patch: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = patch.py();
    let data = patch.getattr(pyo3::intern!(py, "_data"))?;
    if let Ok(array) = data.cast::<crate::array::Array>()
        && array.get().origin().is_some()
    {
        // the chain run, its values held under the same id
        let me = array.get();
        let made = crate::array::Array::of_dense(me.dense(py)?.clone(), me.descr(py).clone());
        let kwargs = PyDict::new(py);
        kwargs.set_item("data", Bound::new(py, made)?)?;
        let context = python!(py, "dascore.extensions", "operation_context")?.call0()?;
        return crate::py::within(&context, |_| patch.call_method("update", (), Some(&kwargs)));
    }
    python!(py, "dascore", "Patch")?
        .getattr("load")?
        .call1((patch,))
}

/// Return this patch's metadata, without its data, as dasrust's PatchMeta.
/// A lazy backend's patch whose engine array is read when an operation
/// asks runs the kernels of the backend it computes on, as dascore's lazy
/// patch does when an operation reads it into memory.
///
/// See <https://dascore.org/api/dascore/core/patch/Patch.html#drop_data>.
#[pyfunction]
pub fn patch_drop_data<'py>(patch: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = patch.py();
    let kwargs = PyDict::new(py);
    for (key, name) in [
        ("coords", "coords"),
        ("attrs", "attrs"),
        ("dtype", "dtype"),
        ("source", "_source"),
    ] {
        kwargs.set_item(key, patch.getattr(name)?)?;
    }
    let out = python!(py, "dasrust.core.patch", "PatchMeta")?.call((), Some(&kwargs))?;
    out.setattr(
        pyo3::intern!(py, "_kernel_key"),
        patch.getattr(pyo3::intern!(py, "_kernel_key"))?,
    )?;
    let mut backend = patch.getattr(pyo3::intern!(py, "_backend"))?;
    let data = patch.getattr(pyo3::intern!(py, "_data"))?;
    if data.is_instance_of::<LazyArray>()
        && backend.is_instance(python!(py, "dascore.extensions", "LazyBackend")?)?
    {
        backend = backend.getattr("compute")?;
    }
    out.setattr(pyo3::intern!(py, "_backend"), backend)?;
    out.setattr(pyo3::intern!(py, "_patch_type"), patch.get_type())?;
    Ok(out)
}

/// `out` under `attrs`, holding this patch's data unchanged, as dascore's
/// `_reattach` gives an operation on metadata alone, and on the patch's own
/// backend: `drop_data` states the one a lazy backend computes on.
#[pyfunction]
pub fn patch_reattach<'py>(
    patch: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    attrs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = patch.py();
    let meta = out.call_method("update", (), Some(&kwarg(py, "attrs", attrs)?))?;
    meta.setattr(
        pyo3::intern!(py, "_backend"),
        patch.getattr(pyo3::intern!(py, "_backend"))?,
    )?;
    let new = meta.call_method1("to_patch", (patch.getattr(pyo3::intern!(py, "_data"))?,))?;
    new.setattr(
        pyo3::intern!(py, "_source"),
        out.getattr(pyo3::intern!(py, "_source"))?,
    )?;
    Ok(new)
}

/// A dascore patch method run with the patch's lazy data handed to its
/// kernel unread, so the step-1 windows, transposes, squeezes and new axes
/// of length 1 it takes compose on the recipe; anything else reads them.
/// Only the operation's own kernel is handed them: one registered for numpy
/// in its place gets the array read.
#[pyclass(frozen, dict, module = "dasrust.core")]
pub struct Lazily {
    method: Py<PyAny>,
    operation: Py<PyAny>,
}

impl Lazily {
    /// Whether the kernel the operation runs on numpy data is its own. Asked
    /// before the method's body builds the processor, so one registered
    /// whose `accepts` declines it still has the array read, and dascore's
    /// lookup passes it over then.
    fn own_kernel(&self, py: Python<'_>) -> PyResult<bool> {
        let operation = self.operation.bind(py);
        let found = operation.call_method1(pyo3::intern!(py, "kernel_for"), ("numpy",))?;
        Ok(found.is(operation.getattr(pyo3::intern!(py, "kernel"))?))
    }
}

#[pymethods]
impl Lazily {
    #[new]
    fn new<'py>(method: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Lazily>> {
        let py = method.py();
        let out = Bound::new(
            py,
            Lazily {
                method: method.clone().unbind(),
                operation: method.getattr("__processor__")?.unbind(),
            },
        )?;
        python!(py, "functools", "update_wrapper")?.call1((&out, method))?;
        Ok(out)
    }

    fn __get__(
        slf: &Bound<'_, Self>,
        patch: Option<&Bound<'_, PyAny>>,
        _owner: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        match patch.filter(|x| !x.is_none()) {
            Some(patch) => Ok(python!(py, "types", "MethodType")?
                .call1((slf, patch))?
                .unbind()),
            None => Ok(slf.clone().into_any().unbind()),
        }
    }

    #[pyo3(signature = (patch, *args, **kwargs))]
    fn __call__(
        &self,
        patch: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = patch.py();
        let composes = unread(patch)?.is_some() && self.own_kernel(py)?;
        let _unread = composes.then(|| Composing::enter(patch));
        let args: Vec<Bound<'_, PyAny>> = std::iter::once(patch.clone()).chain(args).collect();
        let args = PyTuple::new(py, args)?;
        let out = self.method.bind(py).call(args, kwargs)?;
        if composes {
            carried(patch, &out)?;
        }
        Ok(out.unbind())
    }
}

/// A patch composed on another's unread lazy array, on that patch's
/// backend: dascore settles an array a lazy backend does not own on no
/// backend, so a window of a lazy patch would lose its own.
fn carried(patch: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = patch.py();
    let name = pyo3::intern!(py, "_backend");
    let backend = patch.getattr(name)?;
    if backend.is_none() || unread(out)?.is_none() || !out.getattr(name)?.is_none() {
        return Ok(());
    }
    out.setattr(name, backend)
}

/// The dasrust patch of a dascore one: its data, attrs, source and identity
/// as they are, so a spool keys it as dascore's keys the patch given.
#[pyfunction]
pub fn from_dascore<'py>(patch: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let out = python!(patch.py(), "dasrust.core.patch", "Patch")?.call1((patch,))?;
    for name in ["_source", "_instance_id"] {
        out.setattr(name, patch.getattr(name)?)?;
    }
    Ok(out)
}

/// A dasrust patch made inside an operation's body, which leaves its ids
/// alone (`operation_context`).
pub fn new_patch<'py>(kwargs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    let py = kwargs.py();
    let context = python!(py, "dascore.extensions", "operation_context")?.call0()?;
    crate::py::within(&context, |_| {
        python!(py, "dasrust.core.patch", "Patch")?.call((), Some(kwargs))
    })
}
