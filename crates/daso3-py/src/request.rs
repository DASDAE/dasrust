//! What the edge made of a `get_coord`, `new` or `update` call, read into
//! the engine's request, and the coordinates the engine gives back.

use std::sync::Arc;

use daso3_core::coords::error::{Arg, Error, Kind, escape};
use daso3_core::coords::request::{Data, Held, Item, Made, Request, Summary};
use daso3_core::values::Num;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyString};

use crate::convert::{dtype_in, opt_num, step_in, store_copy};
use crate::coord::{Coord, runs_in, shape_in};
use crate::string::StringCoord;

/// An optional argument: None stays None.
fn opt<'py, T>(
    value: &Bound<'py, PyAny>,
    read: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Option<T>> {
    if value.is_none() {
        Ok(None)
    } else {
        read(value).map(Some)
    }
}

/// An engine coordinate of either class.
pub fn made_in(value: &Bound<'_, PyAny>) -> Option<Made> {
    if let Ok(c) = value.cast::<Coord>() {
        return Some(Made::Numeric(c.get().inner.clone()));
    }
    let text = value.cast::<StringCoord>().ok()?;
    Some(Made::Text(text.get().inner.clone()))
}

/// `data=` as the edge gives it: `(held, units)`, held an int, an engine
/// coordinate or an array.
fn data_in(value: &Bound<'_, PyAny>) -> PyResult<Option<Data>> {
    let (held, units): (Bound<'_, PyAny>, Option<String>) = value.extract()?;
    let units = units.map(Arc::from);
    if held.is_none() {
        return Ok(None);
    }
    let held = if let Some(made) = made_in(&held) {
        Held::Coord(made)
    } else if held.is_instance_of::<PyInt>() {
        let tuple = pyo3::types::PyTuple::new(held.py(), [&held])?;
        Held::Length(shape_in(tuple.as_any())?[0])
    } else {
        Held::Labels(store_copy(&held)?)
    };
    Ok(Some(Data { held, units }))
}

/// The engine's error for a conversion the edge or the bindings could not
/// make, raised where dispatch reads the argument.
fn unread_of(py: Python<'_>, error: &PyErr) -> Error {
    let message = escape(&error.value(py).to_string());
    let is = |name: &str| {
        py.import("dascore.exceptions")
            .and_then(|m| m.getattr(name))
            .is_ok_and(|class| error.value(py).is_instance(&class).unwrap_or(false))
    };
    let kind = if is("ParameterError") {
        Kind::Parameter
    } else if is("CoordError") {
        Kind::Coord
    } else if error.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) {
        Kind::Overflow
    } else if error.is_instance_of::<pyo3::exceptions::PyValueError>(py) {
        Kind::Value
    } else {
        Kind::Type
    };
    Error::new(kind, message, vec![])
}

/// An argument read with `read`, or noted in `unread` (with the edge's own
/// failures, given as `_edge.Unread`) and given as None.
fn deferred<'py, T>(
    value: &Bound<'py, PyAny>,
    name: &'static str,
    unread: &mut Vec<(&'static str, Error)>,
    read: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<Option<T>>,
) -> Option<Option<T>> {
    let py = value.py();
    let failed = value.get_type().name().is_ok_and(|n| n == "Unread");
    let out = if failed {
        Err(value.getattr("error").map_or_else(|e| e, PyErr::from_value))
    } else {
        read(value)
    };
    match out {
        Ok(v) => Some(v),
        Err(e) => {
            // the exception itself is raised where dispatch reads the argument
            let mut error = unread_of(py, &e);
            error.args.push(Arg::Given(crate::errors::defer(e)));
            unread.push((name, error));
            Some(None)
        }
    }
}

/// One `concat_coords` input: an engine coordinate, or the repr of a type.
fn item_in(value: &Bound<'_, PyAny>) -> PyResult<Item> {
    if let Some(made) = made_in(value) {
        return Ok(Item::Coord(made));
    }
    Ok(Item::Other(value.cast::<PyString>()?.to_string()))
}

pub fn items_in(values: &Bound<'_, PyAny>) -> PyResult<Vec<Item>> {
    values.try_iter()?.map(|x| item_in(&x?)).collect()
}

/// A shape: a sequence of lengths, or one length.
fn shape_of(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if value.is_instance_of::<PyInt>() {
        let tuple = pyo3::types::PyTuple::new(value.py(), [value])?;
        return shape_in(tuple.as_any());
    }
    shape_in(value)
}

/// The engine's request from the edge's (`_edge.request`).
pub fn request_in(spec: &Bound<'_, PyDict>) -> PyResult<Request> {
    let mut out = Request::default();
    // sources are read only with the runs that use them
    let sources = || -> PyResult<Bound<'_, PyDict>> {
        match spec.get_item("sources")? {
            Some(s) if !s.is_none() => Ok(s.cast_into::<PyDict>()?),
            _ => Ok(PyDict::new(spec.py())),
        }
    };
    let u = &mut out.unread;
    for (key, value) in spec.iter() {
        let key: String = key.extract()?;
        let v = &value;
        match key.as_str() {
            "data" => out.data = deferred(v, "data", u, data_in),
            "values" => out.values = deferred(v, "values", u, data_in),
            "start" => out.start = deferred(v, "start", u, |x| opt_num(Some(x))),
            "min" => out.min = deferred(v, "min", u, |x| opt_num(Some(x))),
            "stop" => out.stop = deferred(v, "stop", u, |x| opt_num(Some(x))),
            "max" => out.max = deferred(v, "max", u, |x| opt_num(Some(x))),
            "step" => out.step = deferred(v, "step", u, |x| step_in(Some(x))),
            "units" => {
                let read = |x: &Bound<'_, PyAny>| Ok(x.extract::<Option<String>>()?.map(Arc::from));
                out.units = deferred(v, "units", u, read);
            }
            "shape" => out.shape = deferred(v, "shape", u, |x| opt(x, shape_of)),
            "dtype" => out.dtype = deferred(v, "dtype", u, |x| opt(x, dtype_in)),
            "segments" => out.segments = deferred(v, "segments", u, |x| opt(x, items_in)),
            "runs" => {
                out.runs = deferred(v, "runs", u, |x| opt(x, |r| runs_in(r, &sources()?)));
            }
            "sources" => {}
            "snap" => out.snap = deferred(v, "snap", u, |x| opt(x, |b| b.is_truthy())),
            "limit" => out.limit = value.extract()?,
            "same_units" => out.same_units = value.extract()?,
            other => {
                let msg = format!("get_coord() got an unexpected keyword argument '{other}'");
                return Err(PyTypeError::new_err(msg));
            }
        }
    }
    Ok(out)
}

/// A summary's fields, as `_edge.summary_fields` gives them.
pub fn summary_in(spec: &Bound<'_, PyDict>) -> PyResult<Summary> {
    let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        spec.get_item(key)?
            .ok_or_else(|| PyTypeError::new_err(format!("a summary states {key}")))
    };
    let dtype = opt(&get("dtype")?, dtype_in)?.map(|d| d.dtype);
    let range_like = get("range_like")?.is_truthy()?;
    // the engine refuses a summary that is no range before reading its ends
    let end = |key: &str| -> PyResult<Num> {
        if !range_like {
            return Ok(Num::PyInt(0));
        }
        crate::convert::num_in(&get(key)?)
    };
    let step = if range_like {
        opt_num(Some(&get("step")?))?
    } else {
        None
    };
    Ok(Summary {
        range_like,
        min: end("min")?,
        max: end("max")?,
        step,
        dtype,
        len: get("len")?.extract()?,
        terms: get("terms")?.extract()?,
        units: get("units")?.extract::<Option<String>>()?.map(Arc::from),
    })
}

/// The Python object of an engine coordinate: `this` itself where the
/// engine gave it back unchanged.
pub fn made_out(
    py: Python<'_>,
    this: Option<&Bound<'_, Coord>>,
    made: Made,
) -> PyResult<Py<PyAny>> {
    match made {
        Made::Numeric(c) => match this {
            Some(this) => Ok(crate::coord::result(py, this, c)?.into_any()),
            None => Ok(Py::new(py, Coord::new(c))?.into_any()),
        },
        Made::Text(t) => Ok(Py::new(py, StringCoord::wrap(t))?.into_any()),
    }
}
