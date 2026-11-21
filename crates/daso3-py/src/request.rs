//! What the edge made of a `get_coord`, `new` or `update` call, read into
//! the engine's request, and the coordinates the engine gives back.

use std::sync::Arc;

use daso3_core::coords::error::{Error, Kind, escape};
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

/// A bound given: a number, or None; anything else is noted in `unread`,
/// to be refused only where the bounds are read.
fn bound_in(value: &Bound<'_, PyAny>, unread: &mut Option<Error>) -> Option<Num> {
    match opt_num(Some(value)) {
        Ok(n) => n,
        Err(e) => {
            let message = e.value(value.py()).to_string();
            unread.get_or_insert(Error::new(Kind::Type, escape(&message), vec![]));
            None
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
    for (key, value) in spec.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "data" => out.data = Some(data_in(&value)?),
            "values" => out.values = Some(data_in(&value)?),
            "start" => out.start = Some(bound_in(&value, &mut out.unread)),
            "min" => out.min = Some(bound_in(&value, &mut out.unread)),
            "stop" => out.stop = Some(bound_in(&value, &mut out.unread)),
            "max" => out.max = Some(bound_in(&value, &mut out.unread)),
            "step" => out.step = Some(step_in(Some(&value))?),
            "units" => out.units = Some(value.extract::<Option<String>>()?.map(Arc::from)),
            "shape" => out.shape = Some(opt(&value, shape_of)?),
            "dtype" => out.dtype = Some(opt(&value, dtype_in)?),
            "segments" => out.segments = Some(opt(&value, items_in)?),
            "runs" => {
                let sources = match spec.get_item("sources")? {
                    Some(s) if !s.is_none() => s.cast_into::<PyDict>()?,
                    _ => PyDict::new(spec.py()),
                };
                out.runs = Some(opt(&value, |r| runs_in(r, &sources))?);
            }
            "sources" => {}
            "snap" => out.snap = Some(opt(&value, |v| v.is_truthy())?),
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
