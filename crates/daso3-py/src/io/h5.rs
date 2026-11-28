//! HDF5 values as h5py gives them, and a file's objects as the parity tests
//! compare them with h5py's.

use std::path::PathBuf;

use daso3_core::io::h5::{Decline, Elem, File, Kind, Value, bytes_of, read};
use daso3_core::values::Prim;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::convert::{num_out, numpy, store_array};

/// A value as h5py gives it: a numpy scalar or array, numpy bytes, or text;
/// None for one this does not map.
pub fn value_out<'py>(py: Python<'py>, v: &Value) -> PyResult<Option<Bound<'py, PyAny>>> {
    let np = numpy(py)?;
    Ok(Some(match v {
        Value::Number(x) => num_out(py, *x)?,
        // a writable copy, as h5py reads one
        Value::Numbers(store) => store_array(py, store)?.call_method0("copy")?,
        Value::Bytes(b) => np.getattr("bytes_")?.call1((PyBytes::new(py, b),))?,
        Value::Text(s) => s.into_pyobject(py)?.into_any(),
        Value::Strings {
            vlen,
            width,
            items,
            shape,
        } => {
            let list = PyList::empty(py);
            for item in items {
                if *vlen {
                    list.append(String::from_utf8_lossy(item))?;
                } else {
                    list.append(PyBytes::new(py, item))?;
                }
            }
            let dtype = if *vlen {
                np.getattr("object_")?
            } else {
                np.getattr("dtype")?.call1((format!("S{width}"),))?
            };
            np.getattr("array")?
                .call1((list, dtype))?
                .call_method1("reshape", (PyTuple::new(py, shape)?,))?
        }
        Value::Unsupported => return Ok(None),
    }))
}

/// Every object of an HDF5 file as the engine reads it, by path: None for a
/// file without the signature, the reason for one declined at open. Each
/// object is a dict of its kind, attributes (None for a value this does not
/// map), and members or shape, dtype descr, chunks and plain layout.
#[pyfunction]
pub fn h5_dump<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyAny>> {
    let file = match py.detach(|| File::open(&path)) {
        Ok(Some(file)) if file.is_hdf5() => file,
        Ok(_) => return Ok(py.None().into_bound(py)),
        Err(why) => return Ok(why.0.into_pyobject(py)?.into_any()),
    };
    let out = PyDict::new(py);
    let mut todo = vec!["/".to_string()];
    // a group reached again through a hard link is listed, its members not
    // walked again
    let mut opened = std::collections::HashSet::new();
    while let Some(at) = todo.pop() {
        let entry = PyDict::new(py);
        let obj = match file.obj(&at) {
            Ok(Some(obj)) => obj,
            Ok(None) => continue,
            Err(why) => {
                entry.set_item("declined", why.0)?;
                out.set_item(&at, entry)?;
                continue;
            }
        };
        let attrs = PyDict::new(py);
        for (name, value) in &obj.attrs {
            attrs.set_item(name, value_out(py, value)?)?;
        }
        entry.set_item("attrs", attrs)?;
        entry.set_item("attrs_ordered", obj.attrs_ordered)?;
        match &obj.kind {
            Kind::Group {
                members,
                links,
                ordered,
                ..
            } => {
                entry.set_item("kind", "group")?;
                entry.set_item("links", *links)?;
                entry.set_item("ordered", *ordered)?;
                let names: Vec<&str> = members.iter().map(|m| m.0.as_str()).collect();
                entry.set_item("members", &names)?;
                if links.is_none() && opened.insert(obj.address) {
                    let base = if at == "/" { "" } else { at.as_str() };
                    todo.extend(names.iter().rev().map(|n| format!("{base}/{n}")));
                }
            }
            Kind::Dataset { info, .. } => {
                entry.set_item("kind", "dataset")?;
                if info.null {
                    entry.set_item("shape", py.None())?;
                } else {
                    entry.set_item("shape", PyTuple::new(py, &info.shape)?)?;
                }
                entry.set_item("dtype", info.elem.descr())?;
                let numeric = matches!(info.elem, Elem::Num(..));
                entry.set_item(
                    "numeric",
                    numeric && info.elem != Elem::Num(Prim::Bool, false),
                )?;
                let chunks = info
                    .chunks
                    .as_ref()
                    .map(|c| PyTuple::new(py, c))
                    .transpose()?;
                entry.set_item("chunks", chunks)?;
                let layout = match &info.layout {
                    Some(l) => (PyTuple::new(py, &l.offsets)?, l.chunk_rows)
                        .into_pyobject(py)?
                        .into_any(),
                    None => py.None().into_bound(py),
                };
                entry.set_item("layout", layout)?;
            }
        }
        out.set_item(&at, entry)?;
    }
    Ok(out.into_any())
}

/// A window (half-open per axis) of a dataset of numbers, read as the
/// engine reads it, as a numpy array of its dtype in native order; the
/// reason, where it declines.
#[pyfunction]
pub fn h5_window<'py>(
    py: Python<'py>,
    path: PathBuf,
    name: &str,
    windows: Vec<(u64, u64)>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<u64> = windows.iter().map(|(a, z)| z.saturating_sub(*a)).collect();
    let read = py.detach(|| -> Result<_, Decline> {
        let file = File::open(&path)?
            .filter(File::is_hdf5)
            .ok_or_else(|| Decline::new("not HDF5"))?;
        let obj = file
            .obj(name)?
            .ok_or_else(|| Decline::new("no such object"))?;
        let (ds, info) = obj.dataset().ok_or_else(|| Decline::new("a group"))?;
        let Elem::Num(num, _) = info.elem else {
            return Err(Decline::new("not numbers"));
        };
        // a window past the stored extent is declined before its buffer is made
        let inside = windows.len() == info.shape.len()
            && windows
                .iter()
                .zip(&info.shape)
                .all(|((a, z), n)| a <= z && z <= n);
        if !inside {
            return Err(Decline::new("a window past the stored extent"));
        }
        let size = bytes_of(&shape, num.size())?;
        let mut out = Vec::new();
        let refused = |_| Decline::new("a window past what memory holds");
        out.try_reserve_exact(size).map_err(refused)?;
        out.resize(size, 0);
        read::window(&file, ds, info, &windows, &mut out)?;
        Ok((out, Elem::Num(num, false).descr()))
    });
    let (bytes, descr) = match read {
        Ok(x) => x,
        Err(why) => return Ok(why.0.into_pyobject(py)?.into_any()),
    };
    numpy(py)?
        .getattr("frombuffer")?
        .call1((PyBytes::new(py, &bytes), descr))?
        .call_method1("reshape", (PyTuple::new(py, shape)?,))
}
