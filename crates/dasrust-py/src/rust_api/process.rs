//! Processing methods of the Rust API on a dasrust patch, called as dascore
//! calls them and answered as `patch` answers.

use dasrust::{Amount, Band, PassFilter};
use dasrust_core::kernels::design;
use dasrust_core::kernels::filter::Sections;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt};

use super::patch::{answer, patch_in, raised};
use crate::errors::to_py;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pass_filter, m)?)?;
    m.add_function(wrap_pyfunction!(notch_filter, m)?)?;
    m.add_function(wrap_pyfunction!(notch, m)?)?;
    m.add_function(wrap_pyfunction!(butterworth, m)?)
}

/// A filter's sections, each b0, b1, b2, a1 and a2.
type Coefficients = Vec<[f64; 5]>;

/// The sections, start states and extension `pass_filter` runs forward and
/// back, of a filter between these fractions of the Nyquist frequency.
#[pyfunction]
fn butterworth(
    py: Python<'_>,
    corners: usize,
    low: Option<f64>,
    high: Option<f64>,
) -> PyResult<(Coefficients, Vec<[f64; 2]>, usize)> {
    let band = match (low, high) {
        (Some(low), Some(high)) => design::Band::Between(low, high),
        (Some(low), None) => design::Band::Above(low),
        (None, Some(high)) => design::Band::Below(high),
        (None, None) => return Err(PyTypeError::new_err("a band has a limit")),
    };
    let sections = design::butterworth(corners, band).map_err(|e| to_py(py, e, None))?;
    let sections =
        Sections::new(sections, true).ok_or_else(|| PyValueError::new_err("no steady state"))?;
    let start = sections.start.expect("sections run forward and back");
    Ok((sections.coefficients, start, sections.edge))
}

/// `patch.pass_filter(corners=corners, zerophase=zerophase, **band)`, an
/// option not given left at the Rust API's default.
#[pyfunction]
#[pyo3(signature = (patch, corners=None, zerophase=None, **band))]
fn pass_filter<'py>(
    patch: &Bound<'py, PyAny>,
    corners: Option<usize>,
    zerophase: Option<bool>,
    band: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (dim, value) = along(band)?;
    let (low, high): (Bound<'_, PyAny>, Bound<'_, PyAny>) = value.extract()?;
    let band = match (amount_in(&low)?, amount_in(&high)?) {
        (Some(low), Some(high)) => Band::from((low, high)),
        (Some(low), None) => Band::above(low),
        (None, Some(high)) => Band::below(high),
        (None, None) => return Err(PyTypeError::new_err("a band the Rust API cannot state")),
    };
    let mut options = PassFilter::default();
    if let Some(corners) = corners {
        options = options.corners(corners);
    }
    if let Some(zerophase) = zerophase {
        options = options.zerophase(zerophase);
    }
    let out = patch_in(patch)?.pass_filter(&dim, band, &options);
    answer(patch.py(), &out.map_err(|e| raised(patch.py(), e))?)
}

/// The section of a notch at a fraction of the Nyquist frequency.
#[pyfunction]
fn notch(py: Python<'_>, at: f64, quality: f64) -> PyResult<[f64; 5]> {
    design::notch(at, quality).map_err(|e| to_py(py, e, None))
}

/// `patch.notch_filter(q=q, **notches)`.
#[pyfunction]
#[pyo3(signature = (patch, q, **notches))]
fn notch_filter<'py>(
    patch: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    notches: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut given: Vec<(String, Amount)> = vec![];
    for (dim, at) in notches.into_iter().flat_map(|notches| notches.iter()) {
        let at = amount_in(&at)?.ok_or_else(|| PyTypeError::new_err("a notch has a place"))?;
        given.push((dim.extract()?, at));
    }
    let given: Vec<(&str, Amount)> = (given.iter().map(|(dim, at)| (&**dim, at.clone()))).collect();
    let held = patch_in(patch)?;
    let out = match q.is_instance_of::<PyInt>() {
        true => held.notch_filter(&given, q.extract::<i64>()?),
        false => held.notch_filter(&given, q.extract::<f64>()?),
    };
    answer(patch.py(), &out.map_err(|e| raised(patch.py(), e))?)
}

/// The one dimension a call names, and what it says of it.
fn along<'py>(given: Option<&Bound<'py, PyDict>>) -> PyResult<(String, Bound<'py, PyAny>)> {
    let mut items = given.into_iter().flat_map(|g| g.iter());
    match (items.next(), items.next()) {
        (Some((dim, value)), None) => Ok((dim.extract()?, value)),
        _ => Err(PyTypeError::new_err("one dimension is named")),
    }
}

/// A number or a pint quantity; None for an open end.
fn amount_in(value: &Bound<'_, PyAny>) -> PyResult<Option<Amount>> {
    if value.is_none() || value.is(value.py().Ellipsis()) {
        return Ok(None);
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Some(value.extract::<i64>()?.into()));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Some(value.extract::<f64>()?.into()));
    }
    let units: String = value
        .getattr("units")?
        .call_method1("__format__", ("~",))?
        .extract()?;
    let units = match units.as_str() {
        "" => "dimensionless",
        units => units,
    };
    let number = value.getattr("magnitude")?;
    Ok(Some(match number.is_instance_of::<PyInt>() {
        true => (number.extract::<i64>()?, units).into(),
        false => (number.extract::<f64>()?, units).into(),
    }))
}
