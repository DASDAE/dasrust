//! The public objects of engine coordinates, and the engine coordinates of
//! public ones: daso3's, or dascore's converted.

use std::sync::Arc;

use daso3_core::coords::Coord;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::coord::Coord as Numeric;
use crate::string::StringCoord;

/// The engine coordinate of a daso3 coordinate.
pub fn engine_of(value: &Bound<'_, PyAny>) -> Option<Coord> {
    if let Ok(c) = value.cast::<Numeric>() {
        return Some(Coord::Numeric(c.get().inner.clone()));
    }
    let text = value.cast::<StringCoord>().ok()?;
    Some(Coord::Text(text.get().inner.clone()))
}

/// A daso3 coordinate as it is; a dascore one converted, its labels
/// borrowed; another package's rebuilt from its `model_dump`, as dascore's
/// `get_coord` rebuilds one; else None.
pub fn public<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    if value.cast::<Numeric>().is_ok() || value.cast::<StringCoord>().is_ok() {
        return Ok(Some(value.clone()));
    }
    let py = value.py();
    if value.is_instance(python!(py, "dascore.core.coords", "_CoordModel")?)? {
        return crate::view::from_dascore(value).map(Some);
    }
    if !value.is_instance(python!(py, "dascore.core.coords", "BaseCoord")?)? {
        return Ok(None);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("exclude_defaults", true)?;
    let fields = value.call_method("model_dump", (), Some(&kwargs))?;
    crate::coord::get_coord_with(fields.cast()?).map(Some)
}

/// The engine coordinate of a daso3 or dascore coordinate, else None.
pub fn coord_in(value: &Bound<'_, PyAny>) -> PyResult<Option<Coord>> {
    Ok(public(value)?.as_ref().and_then(engine_of))
}

/// A new public object for an engine coordinate.
pub fn coord_out(py: Python<'_>, coord: Coord) -> PyResult<Py<PyAny>> {
    Ok(match coord {
        Coord::Numeric(c) => Py::new(py, Numeric::new(c))?.into_any(),
        Coord::Text(t) => Py::new(py, StringCoord::wrap(t))?.into_any(),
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
    /// These coordinates, each with its public object.
    pub fn of<'a>(
        py: Python<'_>,
        pairs: impl Iterator<Item = (&'a Coord, &'a Py<PyAny>)>,
    ) -> Known {
        Known(pairs.map(|(c, o)| (address(c), o.clone_ref(py))).collect())
    }

    pub fn extend(&mut self, other: Known) {
        self.0.extend(other.0);
    }

    /// Note a daso3 coordinate given from Python, and read it.
    pub fn add(&mut self, value: &Bound<'_, PyAny>) -> PyResult<Coord> {
        let Some(coord) = engine_of(value) else {
            let name = value.get_type().name()?;
            return Err(PyTypeError::new_err(format!("{name} is not a coordinate")));
        };
        self.0.push((address(&coord), value.clone().unbind()));
        Ok(coord)
    }

    /// The public object of an engine value: one already made, else new.
    pub fn public(&self, py: Python<'_>, coord: &Coord) -> PyResult<Py<PyAny>> {
        let at = address(coord);
        match self.0.iter().find(|(a, _)| *a == at) {
            Some((_, object)) => Ok(object.clone_ref(py)),
            None => coord_out(py, coord.clone()),
        }
    }
}
