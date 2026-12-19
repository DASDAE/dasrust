//! Patch operations of the Rust API on a dasrust patch's coordinates, data
//! and attrs: the patch rebuilt through `dasrust::Patch::new`, the operation
//! run, and the result given back as its dims, its data as numpy, each
//! coordinate's dims, values, units, step and id, read from the bindings'
//! coordinate of it, and its attrs. A refusal is raised as the bindings
//! raise the engine's errors.

use std::path::PathBuf;

use dasrust::{Attrs, Data, Element, End, Error, Patch, Query, Range, Samples, Value};
use dasrust_core::error::Error as CoreError;
use dasrust_core::values::{DType, FloatTy, IntTy};
use numpy::{Complex32, Complex64, PyArray, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple};

use crate::errors::to_py;
use crate::manager::Manager;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(select, m)?)?;
    m.add_function(wrap_pyfunction!(transpose, m)?)?;
    m.add_function(wrap_pyfunction!(update_attrs, m)?)?;
    m.add_function(wrap_pyfunction!(chain, m)?)?;
    Ok(())
}

/// `patch.select(samples=samples, **queries)`, each query read as dascore
/// reads it: a tuple a range (of samples, with `samples`), an int one
/// sample, a str with `*`, `?` or `[` a glob and any other str a label,
/// a list of labels.
#[pyfunction]
#[pyo3(signature = (patch, queries, samples=false))]
fn select<'py>(
    patch: &Bound<'py, PyAny>,
    queries: &Bound<'py, PyDict>,
    samples: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = selected(&patch_in(patch)?, queries, samples)?;
    answer(patch.py(), &out.map_err(|e| raised(patch.py(), e))?)
}

/// `patch.transpose(*dims)`, `...` among them.
#[pyfunction]
#[pyo3(signature = (patch, *dims))]
fn transpose<'py>(
    patch: &Bound<'py, PyAny>,
    dims: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = transposed(&patch_in(patch)?, dims)?;
    answer(patch.py(), &out.map_err(|e| raised(patch.py(), e))?)
}

/// `patch.update_attrs(**attrs)`.
#[pyfunction]
#[pyo3(signature = (patch, **attrs))]
fn update_attrs<'py>(
    patch: &Bound<'py, PyAny>,
    attrs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = updated(&patch_in(patch)?, attrs)?;
    answer(patch.py(), &out.map_err(|e| raised(patch.py(), e))?)
}

/// Patch `index` of a file the Rust API reads, or scans with `scan`, put
/// through `ops` in turn: each `("select", queries, samples)`,
/// `("transpose", dims)` or `("update_attrs", attrs)`, read as the hooks
/// of each read them.
#[pyfunction]
#[pyo3(signature = (path, index, ops, scan=false))]
fn chain<'py>(
    py: Python<'py>,
    path: PathBuf,
    index: usize,
    ops: &Bound<'py, PyList>,
    scan: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let read = if scan {
        dasrust::scan(&path)
    } else {
        dasrust::read(&path)
    };
    let mut patch = read.map_err(|e| raised(py, e))?.swap_remove(index);
    for op in ops.iter() {
        let op = op.cast::<PyTuple>()?;
        let args = op.get_slice(1, op.len());
        let out = match op.get_item(0)?.extract::<String>()?.as_str() {
            "select" => {
                let samples = args.len() > 1 && args.get_item(1)?.extract()?;
                selected(&patch, args.get_item(0)?.cast()?, samples)?
            }
            "transpose" => transposed(&patch, args.get_item(0)?.cast()?)?,
            "update_attrs" => updated(&patch, Some(args.get_item(0)?.cast()?))?,
            other => return Err(PyValueError::new_err(format!("no operation {other}"))),
        };
        patch = out.map_err(|e| raised(py, e))?;
    }
    answer(py, &patch)
}

/// `select` on a Rust patch: its queries read, then run.
fn selected(
    patch: &Patch,
    queries: &Bound<'_, PyDict>,
    samples: bool,
) -> PyResult<Result<Patch, Error>> {
    let mut names = vec![];
    for name in queries.keys() {
        names.push(name.extract::<String>()?);
    }
    Ok(if samples {
        let asked = (names.iter())
            .map(|n| Ok((n.as_str(), samples_in(&queries.as_any().get_item(n)?)?)))
            .collect::<PyResult<Vec<_>>>()?;
        patch.iselect(&asked)
    } else {
        let asked = (names.iter())
            .map(|n| Ok((n.as_str(), query_in(&queries.as_any().get_item(n)?)?)))
            .collect::<PyResult<Vec<_>>>()?;
        patch.select(&asked)
    })
}

/// `transpose` on a Rust patch, `...` read as the dimensions not named.
fn transposed(patch: &Patch, dims: &Bound<'_, PyTuple>) -> PyResult<Result<Patch, Error>> {
    let py = dims.py();
    let mut names = vec![];
    for d in dims.iter() {
        names.push(if d.is(py.Ellipsis()) {
            "...".to_string()
        } else {
            d.extract()?
        });
    }
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    Ok(patch.transpose(&names))
}

/// `update_attrs` on a Rust patch.
fn updated(patch: &Patch, attrs: Option<&Bound<'_, PyDict>>) -> PyResult<Result<Patch, Error>> {
    let mut changes = vec![];
    for (name, value) in attrs.map(|a| a.iter()).into_iter().flatten() {
        let value = value_in(&value)?
            .ok_or_else(|| PyTypeError::new_err("an attr the Rust API cannot hold"))?;
        changes.push((name.extract::<String>()?, value));
    }
    Ok(patch.update_attrs(changes))
}

/// The Rust patch of a dasrust patch: its manager's engine coordinates, a
/// copy of its data, and the attrs the Rust API can hold.
pub(super) fn patch_in(patch: &Bound<'_, PyAny>) -> PyResult<Patch> {
    let py = patch.py();
    let coords = patch.getattr("coords")?;
    let coords = (*coords.cast::<Manager>()?.get().inner).clone();
    let array = python!(py, "numpy", "asarray")?.call1((patch.getattr("data")?,))?;
    let data = data_in(&array)?;
    let mut attrs = Attrs::new();
    let dumped = patch.getattr("attrs")?.call_method0("model_dump")?;
    for (name, value) in dumped.cast::<PyDict>()?.iter() {
        if let Some(value) = value_in(&value)? {
            attrs.insert(&name.extract::<String>()?, value);
        }
    }
    Patch::new(data, coords, attrs).map_err(|e| raised(py, e))
}

/// A numpy array's values, copied in C order.
fn data_in(array: &Bound<'_, PyAny>) -> PyResult<Data> {
    fn copied<T: Element + numpy::Element>(array: &Bound<'_, PyArrayDyn<T>>) -> PyResult<Data> {
        let view = array.readonly();
        let view = view.as_array();
        let data = Data::from_vec(view.iter().copied().collect(), view.shape().to_vec());
        data.map_err(|e| PyValueError::new_err(e.to_string()))
    }
    macro_rules! first_of {
        ($($t:ty),*) => {$(
            if let Ok(a) = array.cast::<PyArrayDyn<$t>>() {
                return copied(a);
            }
        )*};
    }
    first_of!(
        f64, f32, i64, i32, i16, i8, u64, u32, u16, u8, Complex64, Complex32
    );
    Err(PyTypeError::new_err(
        "data of a dtype the Rust API does not view",
    ))
}

/// A query as dascore reads a select argument, a set as a list of its
/// labels in order.
fn query_in(value: &Bound<'_, PyAny>) -> PyResult<Query> {
    if let Ok(text) = value.cast::<PyString>() {
        let text = text.to_str()?.to_string();
        if text.contains(['*', '?', '[']) {
            return Ok(Query::Glob(text));
        }
        return Ok(Query::Equal(text));
    }
    let set = value.is_instance_of::<PySet>() || value.is_instance_of::<PyFrozenSet>();
    if value.is_instance_of::<PyList>() || set {
        let items = value.try_iter()?.map(|item| item?.extract());
        let mut labels = items.collect::<PyResult<Vec<String>>>()?;
        if set {
            labels.sort();
        }
        return Ok(Query::In(labels));
    }
    let (start, stop): (Bound<'_, PyAny>, Bound<'_, PyAny>) = value.extract()?;
    Ok(Range::new(end_in(&start)?, end_in(&stop)?).into())
}

/// One end of a range: open, a time or duration in nanoseconds, or a
/// number.
pub(super) fn end_in(value: &Bound<'_, PyAny>) -> PyResult<End> {
    let py = value.py();
    if value.is_none() || value.is(py.Ellipsis()) {
        return Ok(End::Open);
    }
    if let Some(ns) = time_ns(value, "datetime64")? {
        return Ok(End::Time(ns));
    }
    if let Some(ns) = time_ns(value, "timedelta64")? {
        return Ok(End::Duration(ns));
    }
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("a bool is not a range end"));
    }
    if value.is_instance(python!(py, "numpy", "integer")?)? || value.is_instance_of::<PyInt>() {
        return Ok(End::Int(value.extract()?));
    }
    Ok(End::Float(value.extract()?))
}

/// A numpy time of this kind in nanoseconds, None for anything else.
fn time_ns(value: &Bound<'_, PyAny>, kind: &str) -> PyResult<Option<i64>> {
    let class = value.py().import("numpy")?.getattr(kind)?;
    if !value.is_instance(&class)? {
        return Ok(None);
    }
    let ns = value.call_method1("astype", (format!("{kind}[ns]"),))?;
    Ok(Some(ns.call_method1("astype", ("int64",))?.extract()?))
}

/// Samples as dascore reads them: an int one sample, a tuple a range.
pub(super) fn samples_in(value: &Bound<'_, PyAny>) -> PyResult<Samples> {
    let end = |v: Bound<'_, PyAny>| -> PyResult<Option<i64>> {
        if v.is_none() || v.is(v.py().Ellipsis()) {
            return Ok(None);
        }
        v.extract().map(Some)
    };
    if let Ok(index) = value.extract::<i64>() {
        return Ok(Samples::At(index));
    }
    let (start, stop) = value.extract()?;
    Ok(Samples::Range(end(start)?, end(stop)?))
}

/// An attr value the Rust API holds, None for one it does not.
pub(super) fn value_in(value: &Bound<'_, PyAny>) -> PyResult<Option<Value>> {
    if value.is_none() {
        return Ok(Some(Value::Null));
    }
    if let Some(ns) = time_ns(value, "datetime64")? {
        return Ok(Some(Value::Time(ns)));
    }
    if let Some(ns) = time_ns(value, "timedelta64")? {
        return Ok(Some(Value::Duration(ns)));
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Some(Value::Bool(value.extract()?)));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(value.extract::<i64>().ok().map(Value::Int));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Some(Value::Float(value.extract()?)));
    }
    if let Ok(text) = value.cast::<PyString>() {
        return Ok(Some(Value::from(text.to_str()?)));
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        let mut items = vec![];
        for item in value.try_iter()? {
            let Some(item) = value_in(&item?)? else {
                return Ok(None);
            };
            items.push(item);
        }
        return Ok(Some(Value::List(items)));
    }
    Ok(None)
}

/// A Rust refusal as the bindings raise the engine's errors.
pub(super) fn raised(py: Python<'_>, error: Error) -> PyErr {
    match error {
        Error::Core(e) => to_py(py, e.engine().clone(), None),
        Error::Select { kind, message, .. } => to_py(py, CoreError::text(kind, message), None),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// A patch as plain Python.
pub(super) fn answer<'py>(py: Python<'py>, patch: &Patch) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("dims", PyTuple::new(py, patch.dims())?)?;
    out.set_item("data", data_out(py, patch)?)?;
    let manager = Manager::from_core(py, patch.coords().clone())?;
    let public = manager.bind(py).getattr("coord_map")?;
    let coords = PyDict::new(py);
    for entry in &patch.coords().entries {
        let coord = public.get_item(&entry.name)?;
        let one = PyDict::new(py);
        one.set_item("dims", PyTuple::new(py, &entry.dims)?)?;
        for field in ["values", "units", "step", "data_id"] {
            one.set_item(field, coord.getattr(field)?)?;
        }
        coords.set_item(&entry.name, one)?;
    }
    out.set_item("coords", coords)?;
    let attrs = PyDict::new(py);
    for (name, value) in patch.attrs().iter() {
        attrs.set_item(name, value_out(py, value)?)?;
    }
    out.set_item("attrs", attrs)?;
    Ok(out)
}

/// A patch's data as a numpy array, copied.
fn data_out<'py>(py: Python<'py>, patch: &Patch) -> PyResult<Bound<'py, PyAny>> {
    fn copied<'py, T: Element + numpy::Element>(
        py: Python<'py>,
        patch: &Patch,
    ) -> PyResult<Bound<'py, PyAny>> {
        let view = patch.view::<T>().map_err(|e| raised(py, e))?;
        Ok(PyArray::from_array(py, &view).into_any())
    }
    match &patch.dtype().dtype {
        DType::Float(FloatTy::F64) => copied::<f64>(py, patch),
        DType::Float(FloatTy::F32) => copied::<f32>(py, patch),
        DType::Int(IntTy::I64) => copied::<i64>(py, patch),
        DType::Int(IntTy::I32) => copied::<i32>(py, patch),
        DType::Int(IntTy::I16) => copied::<i16>(py, patch),
        DType::Int(IntTy::I8) => copied::<i8>(py, patch),
        DType::Int(IntTy::U64) => copied::<u64>(py, patch),
        DType::Int(IntTy::U32) => copied::<u32>(py, patch),
        DType::Int(IntTy::U16) => copied::<u16>(py, patch),
        DType::Int(IntTy::U8) => copied::<u8>(py, patch),
        DType::Opaque(held) if &*held.name == "complex64" => copied::<Complex32>(py, patch),
        DType::Opaque(held) if &*held.name == "complex128" => copied::<Complex64>(py, patch),
        other => Err(PyTypeError::new_err(format!("data of {other:?}"))),
    }
}

/// An attr value as Python holds it: times as numpy's, in nanoseconds.
fn value_out<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    let time = |kind: &str, ns: i64| -> PyResult<Bound<'py, PyAny>> {
        py.import("numpy")?.getattr(kind)?.call1((ns, "ns"))
    };
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::Float(x) => x.into_pyobject(py)?.into_any(),
        Value::Str(s) => PyString::new(py, s).into_any(),
        Value::Time(ns) => time("datetime64", *ns)?,
        Value::Duration(ns) => time("timedelta64", *ns)?,
        Value::List(items) => {
            let items = items
                .iter()
                .map(|v| value_out(py, v))
                .collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, items)?.into_any()
        }
        other => return Err(PyTypeError::new_err(format!("no hook holds {other:?}"))),
    })
}
