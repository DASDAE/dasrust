//! A manager's Python inputs as the engine reads them: coordinate inputs,
//! `{dim}_{attr}` keys, positional keys, and the public coordinates the
//! engine's entries stand for.

use std::sync::Arc;

use daso3_core::coords::index::Slice;
use daso3_core::coords::request::{Made, Request};
use daso3_core::manager::Coord;
use daso3_core::manager::build::{Form, Input};
use daso3_core::manager::index::Key;
use daso3_core::manager::update::{Attr, Limit, Update};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PySet, PySlice, PyTuple};

use crate::convert::numpy;
use crate::coord::{Coord as PyCoord, get_coord_with};
use crate::edge;
use crate::request::{made_in, request_in};
use crate::string::StringCoord;

/// The manager's coordinate enum of an engine coordinate.
pub fn coord_of(made: Made) -> Coord {
    match made {
        Made::Numeric(c) => Coord::Numeric(c),
        Made::Text(t) => Coord::Text(t),
    }
}

/// The public object of a manager's coordinate, made new.
pub fn engine_object(py: Python<'_>, coord: &Coord) -> PyResult<Py<PyAny>> {
    Ok(match coord {
        Coord::Numeric(c) => Py::new(py, PyCoord::new(c.clone()))?.into_any(),
        Coord::Text(t) => Py::new(py, StringCoord::wrap(t.clone()))?.into_any(),
    })
}

/// Where a coordinate's engine value lives, which names it among others.
fn address(coord: &Coord) -> usize {
    match coord {
        Coord::Numeric(c) => Arc::as_ptr(c) as *const () as usize,
        Coord::Text(t) => Arc::as_ptr(t) as *const () as usize,
    }
}

/// Public coordinate objects already made, by their engine value, so a
/// coordinate given in comes back as the same object.
#[derive(Default)]
pub struct Known(Vec<(usize, Py<PyAny>)>);

impl Known {
    /// A manager's own coordinates.
    pub fn of(
        py: Python<'_>,
        entries: &[daso3_core::manager::Entry],
        coords: &[Py<PyAny>],
    ) -> Known {
        let items = entries
            .iter()
            .zip(coords)
            .map(|(e, c)| (address(&e.coord), c.clone_ref(py)))
            .collect();
        Known(items)
    }

    pub fn extend(&mut self, other: Known) {
        self.0.extend(other.0);
    }

    /// Note a public coordinate given from Python, and read it.
    pub fn add(&mut self, value: &Bound<'_, PyAny>) -> PyResult<Coord> {
        let Some(made) = made_in(value) else {
            let name = value.get_type().name()?;
            return Err(PyTypeError::new_err(format!("{name} is not a coordinate")));
        };
        let coord = coord_of(made);
        self.0.push((address(&coord), value.clone().unbind()));
        Ok(coord)
    }

    /// The public object of an engine value: one already made, else new.
    pub fn public(&self, py: Python<'_>, coord: &Coord) -> PyResult<Py<PyAny>> {
        let at = address(coord);
        match self.0.iter().find(|(a, _)| *a == at) {
            Some((_, object)) => Ok(object.clone_ref(py)),
            None => engine_object(py, coord),
        }
    }
}

/// What `_get_coord` reads a value as: a coordinate (dascore's converted),
/// a dump or mapping of `get_coord` arguments, or data.
pub fn coordinate<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Some(public) = edge::public(value)? {
        return Ok(public);
    }
    let py = value.py();
    let mut value = value.clone();
    if value.hasattr("model_dump")? {
        let kwargs = PyDict::new(py);
        kwargs.set_item("exclude_defaults", true)?;
        value = value.call_method("model_dump", (), Some(&kwargs))?;
    }
    let kwargs = PyDict::new(py);
    if let Ok(mapping) = value.cast::<pyo3::types::PyMapping>() {
        kwargs.update(mapping)?;
    } else {
        kwargs.set_item("data", value)?;
    }
    get_coord_with(&kwargs)
}

/// dascore's `iterate`: None as nothing, a string as one, else its items.
pub fn iterate<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    python!(value.py(), "dascore.utils.misc", "iterate")?
        .call1((value,))?
        .try_iter()?
        .collect()
}

/// Names from an iterable.
pub fn strings(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    value.try_iter()?.map(|x| x?.extract()).collect()
}

/// One coordinate input: `name: value` or `name: (dims, value)`.
pub fn input(name: String, value: &Bound<'_, PyAny>, known: &mut Known) -> PyResult<Input> {
    let Ok(pair) = value.cast::<PyTuple>() else {
        let coord = known.add(&coordinate(value)?)?;
        return Ok(Input {
            name,
            form: Form::Simple,
            coord: Some(coord),
        });
    };
    if pair.len() != 2 {
        return Ok(Input {
            name,
            form: Form::Unpaired,
            coord: None,
        });
    }
    let (dims, given) = (pair.get_item(0)?, pair.get_item(1)?);
    let shape: Vec<usize> = if given.is_instance_of::<PyInt>() {
        vec![given.extract()?]
    } else {
        numpy(value.py())?
            .getattr("shape")?
            .call1((&given,))?
            .extract()?
    };
    let mut named = vec![];
    for dim in iterate(&dims)? {
        if dim.is_truthy()? {
            named.push(dim.extract()?);
        }
    }
    let coord = known.add(&coordinate(&given)?)?;
    let form = Form::Nested { dims: named, shape };
    Ok(Input {
        name,
        form,
        coord: Some(coord),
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
    if let Some(beside) = kwargs.get_item(target)? {
        if let Ok(pair) = beside.cast::<PyTuple>() {
            if pair.len() == 2 {
                if let Some(public) = edge::public(&pair.get_item(1)?)? {
                    coord = public;
                }
            }
        }
    }
    let given = PyDict::new(py);
    given.set_item(attr, value)?;
    let attr_of = match attr {
        "step" => Attr::Step,
        "min" => Attr::Min,
        _ => Attr::Max,
    };
    let target = target.to_string();
    if coord.cast::<PyCoord>().is_err() {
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
    let changed = edge::changed(&coord, &given)?;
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
    let matches = python!(py, "dascore.utils.misc", "_matches_prefix_suffix")?;
    let limits_of = PyTuple::new(py, ["step", "min", "max"])?;
    // the keys in the order Python's set gives them, as dascore reads them
    let mut keys = vec![];
    for key in PySet::new(py, kwargs.keys())?.iter() {
        if matches.call1((&key, &limits_of, dims))?.is_truthy()? {
            keys.push(key.extract::<String>()?);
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

/// A Python slice's ends, as positions.
fn slice_in(value: &Bound<'_, PyAny>) -> PyResult<Slice> {
    let end = |name: &str| -> PyResult<Option<i64>> {
        let x = value.getattr(name)?;
        if x.is_none() {
            return Ok(None);
        }
        Ok(Some(
            python!(value.py(), "operator", "index")?
                .call1((x,))?
                .extract()?,
        ))
    };
    Ok(Slice {
        start: end("start")?,
        stop: end("stop")?,
        step: end("step")?,
    })
}

/// A key `positional_indexer` normalized: a slice, an int or positions.
pub fn key_in(value: &Bound<'_, PyAny>) -> PyResult<Key> {
    if value.is_instance_of::<PySlice>() {
        return Ok(Key::Slice(slice_in(value)?));
    }
    let np = numpy(value.py())?;
    if crate::request::is_int(value)? {
        let index = python!(value.py(), "operator", "index")?;
        return Ok(Key::Int(index.call1((value,))?.extract()?));
    }
    let array = np
        .getattr("asarray")?
        .call1((value,))?
        .call_method1("astype", ("int64",))?;
    Ok(Key::Positions(
        array
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract()?,
    ))
}
