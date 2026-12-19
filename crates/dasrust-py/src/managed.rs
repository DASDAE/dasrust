//! A manager's Python inputs as the engine reads them: coordinate inputs,
//! `{dim}_{attr}` keys and positional keys.

use dasrust_core::coords::request::Request;
use dasrust_core::manager::build::{Form, Input};
use dasrust_core::manager::index::Key;
use dasrust_core::manager::update::{Attr, Limit, Update};
use pyo3::prelude::*;
use pyo3::types::{
    PyComplex, PyDict, PyFloat, PyInt, PyMapping, PySet, PySlice, PyString, PyTuple,
};

use crate::convert::numpy;
use crate::coord::{Coord, get_coord_with};
use crate::public::{Known, public};
use crate::py::{is_int, iterate, slice_in};
use crate::request::request_in;

/// What `_get_coord` reads a value as: a coordinate (dascore's converted),
/// a dump or mapping of `get_coord` arguments, or data.
pub fn coordinate<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Some(public) = public(value)? {
        return Ok(public);
    }
    let py = value.py();
    let mut value = value.clone();
    if value.hasattr("model_dump")? {
        let kwargs = [("exclude_defaults", crate::py::obj(py, true)?)];
        value = crate::py::call_kw(&value.getattr("model_dump")?, (), &kwargs)?;
    }
    let kwargs = PyDict::new(py);
    match value.cast::<PyMapping>() {
        Ok(mapping) => kwargs.update(mapping)?,
        Err(_) => kwargs.set_item("data", value)?,
    }
    get_coord_with(&kwargs)
}

/// One coordinate input: `name: value` or `name: (dims, value)`.
pub fn input(name: String, value: &Bound<'_, PyAny>, known: &mut Known) -> PyResult<Input> {
    let Ok(pair) = value.cast::<PyTuple>() else {
        let coord = Some(known.add(&coordinate(value)?)?);
        return Ok(Input {
            name,
            form: Form::Simple,
            coord,
        });
    };
    if pair.len() != 2 {
        return Ok(Input {
            name,
            form: Form::Unpaired,
            coord: None,
        });
    }
    let (dims, mut given) = (pair.get_item(0)?, pair.get_item(1)?);
    let np = numpy(value.py())?;
    let scalar = given.is_instance_of::<PyFloat>()
        || given.is_instance_of::<PyComplex>()
        || given.is_instance_of::<PyString>()
        || given.is_instance(&np.getattr("generic")?)?;
    if scalar && !given.is_instance(&np.getattr("integer")?)? {
        given = np.getattr("asarray")?.call1((&given,))?; // one label, as a 0-d array
    }
    let shape: Vec<usize> = if given.is_instance_of::<PyInt>() {
        vec![given.extract()?]
    } else {
        np.getattr("shape")?.call1((&given,))?.extract()?
    };
    let mut named = vec![];
    for dim in iterate(&dims)? {
        if dim.is_truthy()? {
            named.push(dim.extract()?);
        }
    }
    let coord = Some(known.add(&coordinate(&given)?)?);
    Ok(Input {
        name,
        form: Form::Nested { dims: named, shape },
        coord,
    })
}

/// A `{dim}_{attr}` key: `coord.update(attr=value)` on the coordinate it
/// names, the one given beside it in the same call where there is one.
fn limit<'py>(
    coord_map: &Bound<'py, PyAny>,
    key: &str,
    value: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Limit> {
    let py = value.py();
    let (target, attr) = key
        .rsplit_once('_')
        .expect("a limit key holds an underscore");
    let mut coord = coord_map.call_method1("get", (target,))?;
    if let Some(beside) = kwargs.get_item(target)?
        && let Ok(pair) = beside.cast::<PyTuple>()
        && pair.len() == 2
        && let Some(found) = public(&pair.get_item(1)?)?
    {
        coord = found;
    }
    let given = PyDict::new(py);
    given.set_item(attr, value)?;
    let attr_of = match attr {
        "step" => Attr::Step,
        "min" => Attr::Min,
        _ => Attr::Max,
    };
    let target = target.to_string();
    if coord.cast::<Coord>().is_err() {
        let changed = if value.is_none() {
            Request::default()
        } else {
            request_in(&given, None, false)?
        };
        return Ok(Limit {
            target,
            attr: attr_of,
            all: Request::default(),
            changed,
        });
    }
    let changed = crate::edge::changed(&coord, &given)?;
    Ok(Limit {
        target,
        attr: attr_of,
        all: request_in(&given, Some(&coord), false)?,
        changed: request_in(&changed, Some(&coord), true)?,
    })
}

/// What `update` (or `_update_grid` of `grid`) asks of a manager.
pub fn update(
    coord_map: &Bound<'_, PyAny>,
    dims: &Bound<'_, PyTuple>,
    kwargs: &Bound<'_, PyDict>,
    grid: Vec<String>,
    known: &mut Known,
) -> PyResult<Update> {
    let py = kwargs.py();
    // the keys in the order Python's set gives them, as dascore reads them
    let mut keys = vec![];
    if !kwargs.is_empty() {
        let limits_of = PyTuple::new(py, ["step", "min", "max"])?;
        let pattern =
            crate::helpers::prefix_suffix_pattern(limits_of.as_any(), Some(dims.as_any()))?;
        for key in PySet::new(py, kwargs.keys())?.iter() {
            if pattern.call_method1("match", (&key,))?.is_truthy()? {
                keys.push(key.extract::<String>()?);
            }
        }
    }
    let mut limits = vec![];
    for key in &keys {
        let value = kwargs.get_item(key)?.expect("a key of kwargs");
        limits.push(limit(coord_map, key, &value, kwargs)?);
    }
    let (mut adds, mut drops) = (vec![], vec![]);
    for (key, value) in kwargs.iter() {
        let key: String = key.extract()?;
        if keys.contains(&key) {
            continue;
        }
        if value.is_none() {
            drops.push(key);
        } else {
            adds.push(input(key, &value, known)?);
        }
    }
    Ok(Update {
        adds,
        drops,
        limits,
        grid,
    })
}

/// A key `positional_indexer` normalized: a slice, an int or positions.
pub fn key_in(value: &Bound<'_, PyAny>) -> PyResult<Key> {
    if value.is_instance_of::<PySlice>() {
        return Ok(Key::Slice(slice_in(value, false)?));
    }
    if is_int(value)? {
        let index = python!(value.py(), "operator", "index")?;
        return Ok(Key::Int(index.call1((value,))?.extract()?));
    }
    let array = numpy(value.py())?.getattr("asarray")?.call1((value,))?;
    let flat = array
        .call_method1("astype", ("int64",))?
        .call_method0("ravel")?;
    Ok(Key::Positions(flat.call_method0("tolist")?.extract()?))
}
