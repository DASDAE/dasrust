//! A `get_coord`, `new`, `update` or `update_limits` call read into the
//! engine's request, and the coordinates the engine gives back.

use daso3_core::coords::error::{Error, Kind, escape};
use daso3_core::coords::request::{Data, Held, Item, Made, Request, Summary};
use daso3_core::values::Num;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyMapping, PyTuple};

use crate::convert::{dtype_in, numpy, opt_num, step_in, store_copy};
use crate::coord::{Coord, shape_in};
use crate::edge;
use crate::string::StringCoord;

/// An engine coordinate of either class.
pub fn made_in(value: &Bound<'_, PyAny>) -> Option<Made> {
    if let Ok(c) = value.cast::<Coord>() {
        return Some(Made::Numeric(c.get().inner.clone()));
    }
    let text = value.cast::<StringCoord>().ok()?;
    Some(Made::Text(text.get().inner.clone()))
}

/// Whether a value is an int, Python's or numpy's.
pub fn is_int(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(value.is_instance_of::<PyInt>()
        || value.is_instance(numpy(value.py())?.getattr("integer")?.as_any())?)
}

/// What `data=` holds: an int, a coordinate or labels.
fn held(data: &Bound<'_, PyAny>, snap: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Held>> {
    if data.is_none() {
        return Ok(None);
    }
    if is_int(data)? {
        let tuple = PyTuple::new(data.py(), [data.call_method0("__int__")?])?;
        return Ok(Some(Held::Length(shape_in(tuple.as_any())?[0])));
    }
    if let Some(made) = edge::coordinate(data)? {
        return Ok(Some(Held::Coord(made)));
    }
    Ok(Some(Held::Labels(store_copy(&edge::labels(data, snap)?)?)))
}

/// `data=` as get_coord reads it: what it holds, and a quantity's units.
fn data_in(data: &Bound<'_, PyAny>, snap: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Data>> {
    let py = data.py();
    if data.is_instance(python!(py, "dascore.units", "Quantity")?)? {
        let units = edge::units(&data.getattr("units")?)?;
        let held = held(&data.getattr("magnitude")?, snap)?;
        return Ok(held.map(|held| Data { held, units }));
    }
    Ok(held(data, snap)?.map(|held| Data { held, units: None }))
}

/// The engine's error for an argument the bindings could not convert,
/// raised where dispatch reads the argument.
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

/// An argument read with `read`, or noted in `unread` and given as None: a
/// conversion's failure is raised only where dispatch reads the argument.
fn deferred<'py, T>(
    value: &Bound<'py, PyAny>,
    name: &'static str,
    unread: &mut Vec<(&'static str, Error)>,
    read: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<Option<T>>,
) -> Option<Option<T>> {
    match read(value) {
        Ok(v) => Some(v),
        Err(e) => {
            let mut error = unread_of(value.py(), &e);
            error.args.push(crate::errors::defer(e));
            unread.push((name, error));
            Some(None)
        }
    }
}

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

/// One `concat_coords` input as the engine reads it: an engine coordinate,
/// numeric ones in the units given, or the repr of a type that is none.
pub fn segment(item: &Bound<'_, PyAny>, unit: &Bound<'_, PyAny>) -> PyResult<Item> {
    let py = item.py();
    let item = match item.cast::<PyMapping>() {
        Ok(mapping) => {
            let kwargs = PyDict::new(py);
            kwargs.update(mapping)?;
            crate::coord::get_coord_with(&kwargs)?
        }
        Err(_) => item.clone(),
    };
    let Some(public) = edge::public(&item)? else {
        return Ok(Item::Other(item.get_type().str()?.to_string()));
    };
    let numeric = public.cast::<Coord>().is_ok();
    if unit.is_none() || !numeric || public.getattr("degenerate")?.is_truthy()? {
        return Ok(Item::Coord(made_in(&public).expect("a coordinate")));
    }
    let set = public.call_method1("set_units", (unit,))?;
    Ok(Item::Coord(made_in(&set).expect("a coordinate")))
}

/// The inputs of `concat_coords`.
pub fn items_in(values: &Bound<'_, PyAny>, unit: &Bound<'_, PyAny>) -> PyResult<Vec<Item>> {
    values.try_iter()?.map(|x| segment(&x?, unit)).collect()
}

/// A shape: a sequence of lengths, or one length.
fn shape_of(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if is_int(value)? {
        let tuple = PyTuple::new(value.py(), [value.call_method0("__int__")?])?;
        return shape_in(tuple.as_any());
    }
    shape_in(value)
}

/// The engine's request of a call's keyword arguments, `coord` the one
/// `new` or `update` is called on. With `limits`, min, max and step are in
/// the coordinate's kind, as `update_limits` reads them.
pub fn request_in(
    kwargs: &Bound<'_, PyDict>,
    coord: Option<&Bound<'_, PyAny>>,
    limits: bool,
) -> PyResult<Request> {
    let py = kwargs.py();
    let mut out = Request {
        limit: crate::py::max_index_runs(py)?,
        ..Request::default()
    };
    let snap = kwargs.get_item("snap")?;
    // `dict(sources or {})`, read only with the runs that use them
    let given_sources = kwargs.get_item("sources")?;
    let sources = || -> PyResult<Bound<'_, PyAny>> {
        match &given_sources {
            Some(s) if s.is_truthy()? => python!(py, "builtins", "dict")?.call1((s,)),
            _ => Ok(PyDict::new(py).into_any()),
        }
    };
    let bounds = match coord {
        Some(c) if limits && !c.getattr("_partial")?.is_truthy()? => Some(c),
        _ => None,
    };
    let u = &mut out.unread;
    for (key, value) in kwargs.iter() {
        let key: String = key.extract()?;
        let v = &value;
        let num = |x: &Bound<'_, PyAny>| match bounds {
            Some(c) => opt_num(Some(&edge::compatible(c, x)?)),
            None => opt_num(Some(x)),
        };
        match key.as_str() {
            "data" => out.data = deferred(v, "data", u, |x| data_in(x, snap.as_ref())),
            "values" => out.values = deferred(v, "values", u, |x| data_in(x, snap.as_ref())),
            "start" => out.start = deferred(v, "start", u, |x| opt_num(Some(x))),
            "min" => out.min = deferred(v, "min", u, num),
            "stop" => out.stop = deferred(v, "stop", u, |x| opt_num(Some(x))),
            "max" => out.max = deferred(v, "max", u, num),
            "step" => {
                let read = |x: &Bound<'_, PyAny>| match bounds {
                    Some(c) => step_in(Some(&edge::time_step(c, x)?)),
                    None => step_in(Some(x)),
                };
                out.step = deferred(v, "step", u, read);
            }
            "units" => out.units = deferred(v, "units", u, edge::units),
            "shape" => out.shape = deferred(v, "shape", u, |x| opt(x, shape_of)),
            "dtype" => {
                let read = |x: &Bound<'_, PyAny>| edge::dtype(x)?.map(|d| dtype_in(&d)).transpose();
                out.dtype = deferred(v, "dtype", u, read);
            }
            "segments" => {
                let unit = match (kwargs.get_item("units")?, coord) {
                    (Some(given), _) => given,
                    (None, Some(c)) => c.getattr("units")?,
                    (None, None) => py.None().into_bound(py),
                };
                out.segments = deferred(v, "segments", u, |x| opt(x, |s| items_in(s, &unit)));
            }
            "runs" => {
                let read = |x: &Bound<'_, PyAny>| opt(x, |r| crate::view::runs_in(r, &sources()?));
                out.runs = deferred(v, "runs", u, read);
            }
            "sources" => {}
            "snap" => out.snap = deferred(v, "snap", u, |x| opt(x, |b| b.is_truthy())),
            other => {
                let msg = format!("get_coord() got an unexpected keyword argument '{other}'");
                return Err(PyTypeError::new_err(msg));
            }
        }
    }
    if let (Some(c), Some(given)) = (coord, kwargs.get_item("units")?) {
        let same = python!(py, "dascore.units", "units_match")?.call1((c.getattr("units")?, given));
        let np_true = numpy(py)?.getattr("True_")?;
        out.same_units =
            same.is_ok_and(|s| s.is(pyo3::types::PyBool::new(py, true)) || s.is(&np_true));
    }
    Ok(out)
}

/// A summary's fields, as `CoordSummary.to_coord` reads them.
pub fn summary_in(summary: &Bound<'_, PyAny>) -> PyResult<Summary> {
    let get = |key: &str| summary.getattr(key);
    let dtype = edge::dtype(&get("dtype")?)?
        .map(|d| dtype_in(&d))
        .transpose()?
        .map(|d| d.dtype);
    let range_like = get("is_range_like")?.is_truthy()?;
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
    let numerator: Option<i128> = get("step_numerator")?.extract()?;
    let terms = match numerator {
        Some(num) => Some((
            num,
            get("step_denominator")?.extract()?,
            get("origin_offset")?.extract()?,
        )),
        None => None,
    };
    Ok(Summary {
        range_like,
        min: end("min")?,
        max: end("max")?,
        step,
        dtype,
        len: get("len")?.extract()?,
        terms,
        units: edge::units(&get("units")?)?,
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
