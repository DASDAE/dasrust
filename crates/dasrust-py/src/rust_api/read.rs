//! `read`, `scan` and `get_format` of the Rust API, and the tables its
//! reads follow: each patch as a dict of its dims, shape, dtype, data (a
//! numpy array, where it is numbers), coordinates (values, units and step
//! by name), attrs and whether they are complete.

use std::path::PathBuf;

use dasrust::{Data, Error, MAX_INDEX_RUNS, MAX_SHIFT, Patch, READERS, Snapped, Value};
use dasrust_core::coords::Coord;
use dasrust_core::values::{DType, FloatTy, IntTy, Num};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::convert::{column_out, opt_num_out, step_out, store_array};
use crate::py::none;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(read_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(load_all, m)?)?;
    m.add_function(wrap_pyfunction!(get_format, m)?)?;
    m.add_function(wrap_pyfunction!(readers, m)?)?;
    m.add_function(wrap_pyfunction!(order, m)?)?;
    m.add_function(wrap_pyfunction!(base_attrs, m)?)?;
    m.add_function(wrap_pyfunction!(defaults, m)?)?;
    Ok(())
}

/// An error of the Rust API as a ValueError of its variant's name and its
/// message.
fn raised(error: Error) -> PyErr {
    let kind = match &error {
        Error::Io(_) => "Io",
        Error::Unsupported { .. } => "Unsupported",
        Error::Declined { .. } => "Declined",
        Error::Undecided { .. } => "Undecided",
        Error::Core(_) => "Core",
        _ => "Other",
    };
    PyValueError::new_err((kind, error.to_string()))
}

/// A file's patches as `dasrust::read` gives them, their data loaded.
#[pyfunction]
fn read<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyList>> {
    let patches = py.detach(|| dasrust::read(&path)).map_err(raised)?;
    loaded_out(py, &patches)
}

/// The patches of a file of this name and these bytes, as
/// `dasrust::read_bytes` gives them.
#[pyfunction]
fn read_bytes<'py>(py: Python<'py>, name: &str, bytes: Vec<u8>) -> PyResult<Bound<'py, PyList>> {
    let patches = py.detach(|| dasrust::read_bytes(name, bytes));
    let patches = patches.map_err(raised)?;
    if !patches.iter().all(Patch::is_loaded) {
        return Err(PyValueError::new_err("a patch read from bytes is lazy"));
    }
    loaded_out(py, &patches)
}

/// Patches with their data, loaded.
fn loaded_out<'py>(py: Python<'py>, patches: &[Patch]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for patch in patches {
        let made = patch_out(py, patch)?;
        made.set_item("data", data_out(py, patch.data())?)?;
        out.append(made)?;
    }
    Ok(out)
}

/// A file's patches as `dasrust::scan` gives them, and whether each one's
/// data is loaded.
#[pyfunction]
fn scan<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyList>> {
    let patches = py.detach(|| dasrust::scan(&path)).map_err(raised)?;
    let out = PyList::empty(py);
    for patch in &patches {
        let made = patch_out(py, patch)?;
        made.set_item("loaded", patch.is_loaded())?;
        out.append(made)?;
    }
    Ok(out)
}

/// Many files' patches, every one found before any loads: as
/// `dasrust::scan` gives them, or `read` where not `scanned`; then
/// `between` called, then their data loaded, each patch as `read` gives it.
#[pyfunction]
#[pyo3(signature = (paths, scanned, between=None))]
fn load_all<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    scanned: bool,
    between: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let find = if scanned {
        dasrust::scan
    } else {
        dasrust::read
    };
    let found = py.detach(|| paths.iter().map(find).collect::<Result<Vec<_>, _>>());
    let patches = found.map_err(raised)?.concat();
    if let Some(between) = between {
        between.call0()?;
    }
    loaded_out(py, &patches)
}

/// A file's format and version, or None.
#[pyfunction]
fn get_format(py: Python<'_>, path: PathBuf) -> PyResult<Option<(String, String)>> {
    py.detach(|| dasrust::get_format(&path)).map_err(raised)
}

/// The readers the Rust API knows, in its order: name, version, preferred
/// extensions and default snap (True, None or the names).
#[pyfunction]
fn readers(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let out = PyList::empty(py);
    for reader in READERS {
        let snap = match reader.snap {
            Snapped::All => true.into_pyobject(py)?.to_owned().into_any(),
            Snapped::Unstated => none(py),
            Snapped::Names(names) => PyTuple::new(py, names)?.into_any(),
        };
        let extensions = PyTuple::new(py, reader.extensions)?;
        out.append((reader.name, reader.version, extensions, snap))?;
    }
    Ok(out)
}

/// The readers in detection order for a file of an extension.
#[pyfunction]
#[pyo3(signature = (extension=None))]
fn order(extension: Option<&str>) -> Vec<(&'static str, &'static str)> {
    dasrust::detection_order(extension)
        .map(|r| (r.name, r.version))
        .collect()
}

/// `PatchAttrs`' fields and defaults as the Rust API holds them.
#[pyfunction]
fn base_attrs(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    for (name, value) in dasrust::base_attrs() {
        out.set_item(name, value_out(py, &value)?)?;
    }
    Ok(out)
}

/// The config reads take: `max_shift`, its text and `max_index_runs`.
#[pyfunction]
fn defaults() -> (f64, &'static str, usize) {
    (MAX_SHIFT.0, MAX_SHIFT.1, MAX_INDEX_RUNS)
}

/// A patch's dims, shape, dtype, coordinates, attrs and their completeness.
pub(super) fn patch_out<'py>(py: Python<'py>, patch: &Patch) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("dims", PyTuple::new(py, patch.dims())?)?;
    out.set_item("shape", PyTuple::new(py, patch.shape())?)?;
    out.set_item("dtype", patch.dtype().name())?;
    let coords = PyDict::new(py);
    for entry in &patch.coords().entries {
        coords.set_item(&entry.name, coord_out(py, &entry.dims, &entry.coord)?)?;
    }
    out.set_item("coords", coords)?;
    let attrs = PyDict::new(py);
    for (name, value) in patch.attrs().iter() {
        attrs.set_item(name, value_out(py, value)?)?;
    }
    out.set_item("attrs", attrs)?;
    out.set_item("complete", patch.attrs().is_complete())?;
    Ok(out)
}

/// A coordinate's dims, values, units and step.
fn coord_out<'py>(py: Python<'py>, dims: &[String], coord: &Coord) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("dims", PyTuple::new(py, dims)?)?;
    match coord {
        Coord::Numeric(c) => {
            let labels = c.labels().map_err(|e| crate::errors::to_py(py, e, None))?;
            out.set_item("values", column_out(py, labels, &c.dtype, &c.shape)?)?;
            out.set_item("units", c.units.as_deref())?;
            let step = match c.fraction_step {
                Some(stated) => step_out(py, stated)?,
                None => opt_num_out(py, c.step)?,
            };
            out.set_item("step", step)?;
        }
        Coord::Text(t) => {
            out.set_item("values", store_array(py, t.store())?)?;
            out.set_item("units", none(py))?;
            out.set_item("step", none(py))?;
        }
    }
    Ok(out)
}

/// An attr's value: times as numpy's, lists as tuples.
fn value_out<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => none(py),
        Value::Bool(b) => b.into_pyobject(py)?.to_owned().into_any(),
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::Float(x) => x.into_pyobject(py)?.into_any(),
        Value::Str(s) => s.into_pyobject(py)?.into_any(),
        Value::Time(ns) => crate::convert::num_out(py, Num::ns(*ns, false))?,
        Value::Duration(ns) => crate::convert::num_out(py, Num::ns(*ns, true))?,
        Value::List(items) => {
            let items = items
                .iter()
                .map(|v| value_out(py, v))
                .collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, items)?.into_any()
        }
        other => return Err(PyValueError::new_err(format!("no hook holds {other:?}"))),
    })
}

/// The data, loaded, as a numpy array of its numbers; None for any other.
pub(super) fn data_out<'py>(py: Python<'py>, data: &Data) -> PyResult<Bound<'py, PyAny>> {
    py.detach(|| data.load()).map_err(raised)?;
    let int = |bits, signed| DType::Int(IntTy { bits, signed });
    let dtype = &data.dtype().dtype;
    Ok(match dtype {
        DType::Float(FloatTy::F32) => array::<f32>(py, data)?,
        DType::Float(FloatTy::F64) => array::<f64>(py, data)?,
        d if *d == int(8, true) => array::<i8>(py, data)?,
        d if *d == int(16, true) => array::<i16>(py, data)?,
        d if *d == int(32, true) => array::<i32>(py, data)?,
        d if *d == int(64, true) => array::<i64>(py, data)?,
        d if *d == int(8, false) => array::<u8>(py, data)?,
        d if *d == int(16, false) => array::<u16>(py, data)?,
        d if *d == int(32, false) => array::<u32>(py, data)?,
        d if *d == int(64, false) => array::<u64>(py, data)?,
        _ => none(py),
    })
}

fn array<'py, T: dasrust::Element + numpy::Element>(
    py: Python<'py>,
    data: &Data,
) -> PyResult<Bound<'py, PyAny>> {
    let values: Vec<T> = data.view::<T>().map_err(raised)?.iter().copied().collect();
    let flat = PyArray1::from_vec(py, values);
    Ok(flat.reshape(data.shape().to_vec())?.into_any())
}
