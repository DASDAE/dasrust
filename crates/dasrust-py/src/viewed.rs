//! numpy's operators, ufuncs and functions on dasrust patches, and dascore's
//! own code that writes into numpy arrays (a fill onto a grid) or hands
//! them to writers and other libraries (`dc.write`, the `io` namespaces),
//! run as on numpy patches: each dasrust patch among the operands is handed
//! over as a patch of a numpy view of its array, no copy and of no backend,
//! so dascore takes its numpy path, with nothing converted to warn of and no
//! second array library to refuse; a result of a dasrust patch first among
//! them is put back on dasrust's backend, wrapped without a copy. dascore's
//! display of a patch is built over its engine array's values, as over a
//! numpy patch's.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};

use crate::array::Array;
use crate::lazy::LazyArray;
use crate::py::within;

/// The dascore patch methods run on numpy views of dasrust patches.
const METHODS: [&str; 30] = [
    "__add__",
    "__sub__",
    "__floordiv__",
    "__truediv__",
    "__mul__",
    "__pow__",
    "__mod__",
    "__gt__",
    "__ge__",
    "__lt__",
    "__le__",
    "__and__",
    "__or__",
    "__xor__",
    "__invert__",
    "__abs__",
    "__radd__",
    "__rsub__",
    "__rmul__",
    "__rpow__",
    "__rtruediv__",
    "__rfloordiv__",
    "__rmod__",
    "__rand__",
    "__ror__",
    "__rxor__",
    "__neg__",
    "__bool__",
    "__array_ufunc__",
    "__array_function__",
];

/// Whether a patch is dasrust's backend's.
fn on_dasrust(patch: &Bound<'_, PyAny>) -> PyResult<bool> {
    let backend = patch.getattr(pyo3::intern!(patch.py(), "_backend"))?;
    Ok(!backend.is_none() && backend.getattr("name")?.eq("dasrust")?)
}

/// The patch as numpy's: its dasrust array as a numpy view, no copy, of no
/// backend; a dasrust array as a numpy view; a dasrust spool handing its
/// patches out on numpy's backend, each as it is read; anything else as it
/// is.
#[pyfunction]
pub fn as_numpy<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if let Ok(array) = value.cast::<Array>() {
        return Array::view(array);
    }
    if !value.is_instance(python!(py, "dascore", "Patch")?)? {
        if value.is_instance(python!(py, "dasrust.core.spool", "Spool")?)? {
            return value.call_method1("set_backend", ("numpy",));
        }
        return Ok(value.clone());
    }
    let data = value.getattr(pyo3::intern!(py, "_data"))?;
    let Ok(array) = data.cast::<Array>() else {
        return Ok(value.clone());
    };
    let view = Array::view(array)?;
    let out = python!(py, "copy", "copy")?.call1((value,))?;
    let id = python!(py, "uuid", "uuid4")?.call0()?.getattr("hex")?;
    out.setattr(pyo3::intern!(py, "_instance_id"), id)?;
    out.setattr(pyo3::intern!(py, "_backend"), py.None())?;
    // inside an operation, so the attrs are taken to describe the array
    let context = python!(py, "dascore.extensions", "operation_context")?.call0()?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", view)?;
    let out = within(&context, |_| out.call_method("update", (), Some(&kwargs)))?;
    out.setattr(
        pyo3::intern!(py, "_source"),
        value.getattr(pyo3::intern!(py, "_source"))?,
    )?;
    Ok(out)
}

/// `out` on dasrust's backend where it is a patch, or each patch of a tuple
/// or list of them.
pub fn on_dasrust_again<'py>(out: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = out.py();
    if let Ok(t) = out.cast::<PyTuple>() {
        let items = t
            .iter()
            .map(on_dasrust_again)
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, items)?.into_any());
    }
    if let Ok(l) = out.cast::<PyList>() {
        let items = l
            .iter()
            .map(on_dasrust_again)
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyList::new(py, items)?.into_any());
    }
    if !out.is_instance(python!(py, "dascore", "Patch")?)? {
        return Ok(out);
    }
    let backend = python!(py, "dascore.extensions", "get_backend")?.call1(("dasrust",))?;
    crate::spool::backend::on(out, &backend)
}

/// A dascore patch method run on numpy views of the dasrust patches it is
/// given (`self`, operands, and the patches in a tuple, list or dict of
/// them).
#[pyclass(frozen, module = "dasrust.core")]
pub struct Viewed {
    method: Py<PyAny>,
    /// Whether the operands decide the result's backend (a ufunc's inputs,
    /// a function's arguments, a reflected operator's other operand, which
    /// comes first), else `self` does (an operator).
    operands: bool,
}

/// A value with each dasrust patch in it, a level of tuple, list or dict
/// deep, as numpy's.
fn viewed<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if let Ok(t) = value.cast::<PyTuple>() {
        let items = t
            .iter()
            .map(|x| as_numpy(&x))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, items)?.into_any());
    }
    if let Ok(l) = value.cast::<PyList>() {
        let items = l
            .iter()
            .map(|x| as_numpy(&x))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyList::new(py, items)?.into_any());
    }
    if let Ok(d) = value.cast::<PyDict>() {
        let out = PyDict::new(py);
        for (key, item) in d.iter() {
            out.set_item(key, as_numpy(&item)?)?;
        }
        return Ok(out.into_any());
    }
    as_numpy(value)
}

/// The first patch among values, a level of tuple, list or dict deep.
fn first_patch<'py>(values: &[Bound<'py, PyAny>]) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(py) = values.first().map(|v| v.py()) else {
        return Ok(None);
    };
    let patch = python!(py, "dascore", "Patch")?;
    for value in values {
        let items: Vec<Bound<'py, PyAny>> = if let Ok(t) = value.cast::<PyTuple>() {
            t.iter().collect()
        } else if let Ok(l) = value.cast::<PyList>() {
            l.iter().collect()
        } else if let Ok(d) = value.cast::<PyDict>() {
            d.values().iter().collect()
        } else {
            vec![value.clone()]
        };
        if let Some(found) = items
            .into_iter()
            .find(|x| x.is_instance(patch).unwrap_or(false))
        {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

#[pymethods]
impl Viewed {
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
    fn __call__<'py>(
        &self,
        patch: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = patch.py();
        // dascore gives a result the backend of the first patch it meets
        let given: Vec<Bound<'py, PyAny>> = args.iter().collect();
        let first = match self.operands {
            true => first_patch(&given)?.unwrap_or_else(|| patch.clone()),
            false => patch.clone(),
        };
        let back = on_dasrust(&first)?;
        let mut items = vec![as_numpy(patch)?];
        for value in &given {
            items.push(viewed(value)?);
        }
        let kwargs = kwargs.map(|k| viewed(k.as_any())).transpose()?;
        let kwargs = kwargs.as_ref().map(|k| k.cast::<PyDict>()).transpose()?;
        let out = self
            .method
            .bind(py)
            .call(PyTuple::new(py, items)?, kwargs)?;
        match back {
            true => on_dasrust_again(out),
            false => Ok(out),
        }
    }
}

/// Whether an operator is reflected: Python calls it with the other
/// operand on the left, which comes first where it is a patch.
fn is_reflected(name: &str) -> bool {
    name.starts_with("__r")
}

/// dasrust's namespace class `cls` (its `io`, a subclass of dascore's) with
/// each method it takes from dascore's class run on numpy views of the
/// dasrust patch or spool it hangs from, and its own methods as they are, as
/// a property of dasrust's class: a subclass of no name, so nothing is
/// registered.
#[pyfunction]
pub fn viewed_namespace<'py>(cls: &Bound<'py, PyType>) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let own = cls.getattr("__dict__")?;
    let ns = PyDict::new(py);
    ns.set_item("__module__", "dasrust.core")?;
    let callable = python!(py, "builtins", "callable")?;
    for item in cls
        .getattr("__base__")?
        .getattr("__dict__")?
        .call_method0("items")?
        .try_iter()?
    {
        let (key, value): (String, Bound<'_, PyAny>) = item?.extract()?;
        let skip = key.starts_with('_') || own.contains(&key)?;
        if skip || !callable.call1((&value,))?.is_truthy()? {
            continue;
        }
        // dascore's class holds each method wrapped to take the host
        let method = value.getattr_opt("__wrapped__")?.unwrap_or(value);
        let viewed = Viewed {
            method: method.unbind(),
            operands: false,
        };
        ns.set_item(key, Bound::new(py, viewed)?)?;
    }
    let kind =
        python!(py, "builtins", "type")?.call1((cls.name()?, PyTuple::new(py, [cls])?, ns))?;
    python!(py, "builtins", "property")?.call1((kind,))
}

/// Give dasrust's patch class dascore's operators, ufuncs and functions run
/// on numpy views of dasrust patches, and dascore's display of them.
#[pyfunction]
pub fn viewed_methods(cls: &Bound<'_, PyType>) -> PyResult<()> {
    let py = cls.py();
    let base = python!(py, "dascore", "Patch")?;
    for name in METHODS {
        let viewed = Viewed {
            method: base.getattr(name)?.unbind(),
            operands: name.starts_with("__array_") || is_reflected(name),
        };
        cls.setattr(name, Bound::new(py, viewed)?)?;
    }
    let shown = wrap_pyfunction!(repr_node, py)?.into_any();
    cls.setattr("_repr_node", crate::spool::method(py, shown)?)
}

/// dascore's display of a patch (`Patch._repr_node`, which its text, rich
/// and HTML forms render), of the values dascore's patch of the same source
/// holds: an engine array, and an engine lazy array whose values dascore's
/// patch holds in memory, are read, once, and their values shown at
/// dascore's display settings. Any other lazy array is described unread, as
/// dascore describes its lazy array.
#[pyfunction]
fn repr_node<'py>(patch: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = patch.py();
    let shown = python!(py, "dascore", "Patch")?.getattr("_repr_node")?;
    let data = patch.getattr(pyo3::intern!(py, "_data"))?;
    let values = if let Ok(array) = data.cast::<Array>() {
        Array::view(array)?
    } else if let Ok(lazy) = data.cast::<LazyArray>()
        && lazy.get().is_eager()
    {
        lazy.get().data(py)?.clone()
    } else {
        return shown.call1((patch,));
    };
    let held = python!(py, "copy", "copy")?.call1((patch,))?;
    held.setattr(pyo3::intern!(py, "_data"), values)?;
    shown.call1((held,))
}

/// Write a patch or a spool to a file, dascore's writer given numpy's
/// arrays: a dasrust patch as a numpy view of its array, a dasrust spool's
/// patches each handed out on numpy's backend as the writer reads it. A
/// pickle holds a dasrust spool as dascore's spool of its patches, as dascore's
/// reader finds the format by that class.
///
/// See <https://dascore.org/api/dascore/io/core/write.html>.
#[pyfunction]
#[pyo3(signature = (patch_or_spool, path, file_format, file_version = None, **kwargs))]
pub fn write<'py>(
    patch_or_spool: &Bound<'py, PyAny>,
    path: &Bound<'py, PyAny>,
    file_format: &Bound<'py, PyAny>,
    file_version: Option<&Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = path.py();
    let mut given = as_numpy(patch_or_spool)?;
    let format = file_format.extract::<String>().unwrap_or_default();
    if format.eq_ignore_ascii_case("pickle")
        && given.is_instance(python!(py, "dasrust.core.spool", "Spool")?)?
    {
        let patches = given.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        given = python!(py, "dascore", "spool")?.call1((patches,))?;
    }
    let write = python!(py, "dascore", "write")?;
    write.call((given, path, file_format, file_version), kwargs)
}
