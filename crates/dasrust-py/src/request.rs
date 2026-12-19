//! A `get_coord`, `new`, `update` or `update_limits` call read into the
//! engine's request.

use dasrust_core::coords::Coord as Engine;
use std::sync::Arc;

use dasrust_core::coords::float_grid::{FloatTerms, Linspace};
use dasrust_core::coords::request::{Data, Held, Item, Items, Request, Summary};
use dasrust_core::error::{Error, Kind, escape};
use dasrust_core::values::{Column, Num, Store};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping, PySet, PyTuple};

use crate::convert::{dtype_in, num_in, opt_num, shape_in, step_in, store_array, store_copy};
use crate::coord::{Coord, get_coord_with};
use crate::edge;
use crate::public::{engine_of, public};
use crate::py::{is_int, max_index_runs, none};
use crate::units::Reading;

/// One length as a shape, as `int(x)` reads it.
fn length(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    shape_in(PyTuple::new(value.py(), [value.call_method0("__int__")?])?.as_any())
}

/// What `data=` holds: an int, a coordinate or labels.
fn held(data: &Bound<'_, PyAny>, snap: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Held>> {
    if data.is_none() {
        return Ok(None);
    }
    if is_int(data)? {
        return Ok(Some(Held::Length(length(data)?[0])));
    }
    if let Some(coord) = crate::public::coord_in(data)? {
        return Ok(Some(Held::Coord(coord)));
    }
    Ok(Some(Held::Labels(store_copy(&edge::labels(data, snap)?)?)))
}

/// `data=` as get_coord reads it: what it holds, and a quantity's units.
fn data_in(data: &Bound<'_, PyAny>, snap: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Data>> {
    if data.is_instance(python!(data.py(), "pint", "Quantity")?)? {
        let units = edge::units(&data.getattr("units")?)?;
        let held = held(&data.getattr("magnitude")?, snap)?;
        return Ok(held.map(|held| Data { held, units }));
    }
    Ok(held(data, snap)?.map(|held| Data { held, units: None }))
}

/// The engine's error for an argument the bindings could not convert,
/// carrying the exception to raise where dispatch reads the argument.
fn unread_of(py: Python<'_>, error: PyErr) -> Error {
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
    } else if error.is_instance_of::<PyOverflowError>(py) {
        Kind::Overflow
    } else if error.is_instance_of::<PyValueError>(py) {
        Kind::Value
    } else {
        Kind::Type
    };
    let mut out = Error::new(kind, message, vec![]);
    out.args.push(crate::errors::defer(error));
    out
}

/// The arguments a call could not convert, each with the error that
/// stands for its failure.
struct Unread<'py>(Vec<(&'static str, Error)>, Python<'py>);

impl Unread<'_> {
    /// An argument read, or its conversion's failure held for dispatch.
    fn read<T>(&mut self, name: &'static str, result: PyResult<Option<T>>) -> Option<Option<T>> {
        match result {
            Ok(v) => Some(v),
            Err(e) => {
                self.0.push((name, unread_of(self.1, e)));
                Some(None)
            }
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

/// The inputs of `concat_coords`: engine coordinates, numeric ones in the
/// units given, or the repr of a type that is none; and whether the
/// numeric ones it joins have one units, their quantities as dascore
/// compares them, in a set.
pub fn items_in(values: &Bound<'_, PyAny>, unit: &Bound<'_, PyAny>) -> PyResult<Items> {
    let items = each_item(values, unit)?;
    let units: Vec<Option<&Arc<str>>> = items
        .iter()
        .filter_map(|item| match item {
            Item::Coord(Engine::Numeric(c)) if !c.degenerate() => Some(c.units.as_ref()),
            _ => None,
        })
        .collect();
    let same_units = same_units(values.py(), &units)?;
    Ok(Items { items, same_units })
}

/// Whether coordinates' units are one as dascore's `concat_coords` asks:
/// the quantities it holds for them in one set, each hashed. One spelling
/// that none holds otherwise is one quantity, where the core, following
/// dascore's registry, finds pint hashes it; else the set is made.
pub fn same_units(py: Python<'_>, units: &[Option<&Arc<str>>]) -> PyResult<bool> {
    let spelled = |u: &Arc<str>| matches!(crate::units::reading(py, Some(u)), Reading::Spelled(_));
    let one = |a: &Option<&Arc<str>>, b: &Option<&Arc<str>>| match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => (Arc::ptr_eq(a, b) || a == b) && spelled(b),
        _ => false,
    };
    let Some(first) = units.first() else {
        return Ok(true);
    };
    let hashes = |first: &Option<&Arc<str>>| first.is_none_or(|t| crate::units::hashes(py, t));
    if units.iter().all(|u| one(first, u)) && hashes(first) {
        return Ok(true);
    }
    let quantities = PySet::empty(py)?;
    for u in units {
        quantities.add(crate::units::reading(py, *u).quantity(py)?)?;
    }
    Ok(quantities.len() <= 1)
}

/// Each input of `concat_coords`, as `items_in` reads it.
fn each_item(values: &Bound<'_, PyAny>, unit: &Bound<'_, PyAny>) -> PyResult<Vec<Item>> {
    let segment = |item: Bound<'_, PyAny>| -> PyResult<Item> {
        let item = match item.cast::<PyMapping>() {
            Ok(mapping) => {
                let kwargs = PyDict::new(item.py());
                kwargs.update(mapping)?;
                get_coord_with(&kwargs)?
            }
            Err(_) => item,
        };
        let Some(mut found) = public(&item)? else {
            return Ok(Item::Other(item.get_type().str()?.to_string()));
        };
        let numeric = found.cast::<Coord>().is_ok();
        if !unit.is_none() && numeric && !found.getattr("degenerate")?.is_truthy()? {
            found = found.call_method1("set_units", (unit,))?;
        }
        Ok(Item::Coord(engine_of(&found).expect("a coordinate")))
    };
    values.try_iter()?.map(|x| segment(x?)).collect()
}

/// A shape: a sequence of lengths, or one length, as `iterate` reads it.
/// Beside a start, stop or step, one negative length is the count of a run,
/// which dascore's `Grid` refuses.
fn shape_of(value: &Bound<'_, PyAny>, ranged: bool) -> PyResult<Vec<usize>> {
    let items = crate::py::iterate(value)?;
    if let ([n], true) = (items.as_slice(), ranged)
        && is_int(n)?
        && n.lt(0)?
    {
        let msg = format!("A run cannot hold {n} samples.");
        return Err(crate::errors::to_py(value.py(), Error::coord(msg), None));
    }
    shape_in(PyTuple::new(value.py(), items)?.as_any())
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
        limit: max_index_runs(py)?,
        ..Request::default()
    };
    let snap = kwargs.get_item("snap")?;
    let snap = snap.as_ref();
    let bounds = match coord {
        Some(c) if limits && !c.getattr("_partial")?.is_truthy()? => Some(c),
        _ => None,
    };
    let num = |x: &Bound<'_, PyAny>| match bounds {
        Some(c) => opt_num(Some(&edge::compatible(c, x)?)),
        None => opt_num(Some(x)),
    };
    let mut unread = Unread(vec![], py);
    for (key, v) in kwargs.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "data" => out.data = unread.read("data", data_in(&v, snap)),
            "values" => out.values = unread.read("values", data_in(&v, snap)),
            "start" => out.start = unread.read("start", opt_num(Some(&v))),
            "min" => out.min = unread.read("min", num(&v)),
            "stop" => out.stop = unread.read("stop", opt_num(Some(&v))),
            "max" => out.max = unread.read("max", num(&v)),
            "step" => {
                let step = match bounds {
                    Some(c) => edge::time_step(c, &v).and_then(|s| step_in(Some(&s))),
                    None => step_in(Some(&v)),
                };
                out.step = unread.read("step", step);
            }
            "units" => out.units = unread.read("units", edge::units(&v)),
            "shape" => {
                let mut ranged = false;
                for key in ["start", "stop", "step"] {
                    ranged |= kwargs.get_item(key)?.is_some_and(|x| !x.is_none());
                }
                out.shape = unread.read("shape", opt(&v, |x| shape_of(x, ranged)));
            }
            "dtype" => {
                let dtype = edge::dtype(&v).and_then(|d| d.map(|d| dtype_in(&d)).transpose());
                out.dtype = unread.read("dtype", dtype);
            }
            "segments" => {
                let unit = match (kwargs.get_item("units")?, coord) {
                    (Some(given), _) => given,
                    (None, Some(c)) => c.getattr("units")?,
                    (None, None) => none(py),
                };
                out.segments = unread.read("segments", opt(&v, |s| items_in(s, &unit)));
            }
            "runs" => {
                // `dict(sources or {})`, read only with the runs that use them
                let sources = || match kwargs.get_item("sources")? {
                    Some(s) if s.is_truthy()? => python!(py, "builtins", "dict")?.call1((s,)),
                    _ => Ok(PyDict::new(py).into_any()),
                };
                let runs = opt(&v, |r| crate::view::runs_in(r, &sources()?));
                out.runs = unread.read("runs", runs);
            }
            "sources" => {}
            "snap" => out.snap = unread.read("snap", opt(&v, |b| b.is_truthy())),
            other => {
                let msg = format!("get_coord() got an unexpected keyword argument '{other}'");
                return Err(PyTypeError::new_err(msg));
            }
        }
    }
    out.unread = unread.0;
    if out
        .step
        .flatten()
        .is_none_or(|s| s.num().is_some_and(|n| n.is_null()))
    {
        for data in [&mut out.data, &mut out.values]
            .into_iter()
            .flatten()
            .flatten()
        {
            if let Held::Labels(store) = &mut data.held
                && store.dtype.kind() == 'O'
                && store.size() > 1
                && python!(py, "pandas", "isnull")?
                    .call1((store_array(py, store)?,))?
                    .call_method0("all")?
                    .is_truthy()?
            {
                // Missing objects state a blank, whose default nulls are floats.
                *store = Arc::new(Store::from_column(
                    &Column::f64s(vec![f64::NAN; store.size()]),
                    store.shape.clone(),
                ));
            }
        }
    }
    if let (Some(c), Some(given)) = (coord, kwargs.get_item("units")?) {
        let same = python!(py, "dascore.units", "units_match")?.call1((c.getattr("units")?, given));
        let np_true = python!(py, "numpy", "True_")?;
        out.same_units =
            same.is_ok_and(|s| s.is(pyo3::types::PyBool::new(py, true)) || s.is(np_true));
    }
    Ok(out)
}

/// Whether a dtype is `datetime64` or `timedelta64` with no unit.
fn generic_time(dtype: &Bound<'_, PyAny>) -> PyResult<bool> {
    let kind: String = dtype.getattr("kind")?.extract()?;
    if kind != "M" && kind != "m" {
        return Ok(false);
    }
    let unit = python!(dtype.py(), "numpy", "datetime_data")?.call1((dtype,))?;
    Ok(unit.get_item(0)?.extract::<String>()? == "generic")
}

/// A summary's fields, as `CoordSummary.to_coord` reads them.
pub fn summary_in(summary: &Bound<'_, PyAny>) -> PyResult<Summary> {
    let py = summary.py();
    let get = |key: &str| summary.getattr(key);
    let dtype = match edge::dtype(&get("dtype")?)? {
        // a time dtype of no unit takes the ends' unit, as `astype` keeps it
        Some(d) if generic_time(&d)? => Some(
            python!(py, "numpy", "asarray")?
                .call1((get("min")?,))?
                .getattr("dtype")?,
        ),
        other => other,
    };
    let dtype = dtype.map(|d| dtype_in(&d)).transpose()?;
    let range_like = get("is_range_like")?.is_truthy()?;
    // the engine refuses a summary that is no range before reading its ends
    let end = |key: &str| -> PyResult<Num> {
        if !range_like {
            return Ok(Num::PyInt(0));
        }
        num_in(&get(key)?)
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
    let len: Option<usize> = get("len")?.extract()?;
    // a float grid rebuilds only with its length (`to_coord`), its terms
    // not read without one
    let count = match len {
        Some(_) => get("grid_count")?.extract::<Option<i64>>()?,
        None => None,
    };
    let float = match count {
        Some(count) => Some(FloatTerms {
            grid: Linspace {
                origin: get("grid_origin")?.extract()?,
                step: get("grid_step")?.extract()?,
                count,
            },
            first: get("grid_first")?.extract()?,
            stride: get("grid_stride")?.extract()?,
        }),
        None => None,
    };
    Ok(Summary {
        range_like,
        min: end("min")?,
        max: end("max")?,
        step,
        dtype: dtype.map(|d| d.dtype),
        len,
        terms,
        float,
        units: edge::units(&get("units")?)?,
    })
}
