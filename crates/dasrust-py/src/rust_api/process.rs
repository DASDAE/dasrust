//! Processing methods of the Rust API on a dasrust patch, called as dascore
//! calls them and answered as `patch` answers.

use dasrust::{
    Amount, Band, Detrend, Differentiate, Edges, Integrate, Norm, Normalize, PassFilter, Patch,
    Taper, Trend, Window,
};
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
    m.add_function(wrap_pyfunction!(detrend, m)?)?;
    m.add_function(wrap_pyfunction!(demean, m)?)?;
    m.add_function(wrap_pyfunction!(standardize, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(taper, m)?)?;
    m.add_function(wrap_pyfunction!(window, m)?)?;
    m.add_function(wrap_pyfunction!(differentiate, m)?)?;
    m.add_function(wrap_pyfunction!(integrate, m)?)?;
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
        (None, None) => return Err(unstated("a band")),
    };
    let mut options = PassFilter::default();
    if let Some(corners) = corners {
        options = options.corners(corners);
    }
    if let Some(zerophase) = zerophase {
        options = options.zerophase(zerophase);
    }
    run(patch, |patch| patch.pass_filter(&dim, band, &options))
}

/// What a method gives of the patch.
fn run<'py>(
    patch: &Bound<'py, PyAny>,
    method: impl FnOnce(Patch) -> dasrust::Result<Patch>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = method(patch_in(patch)?);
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
        let at = amount_in(&at)?.ok_or_else(|| unstated("a notch"))?;
        given.push((dim.extract()?, at));
    }
    let given: Vec<(&str, Amount)> = (given.iter().map(|(dim, at)| (&**dim, at.clone()))).collect();
    let whole: Option<i64> = match q.is_instance_of::<PyInt>() {
        true => Some(q.extract()?),
        false => None,
    };
    let quality: f64 = q.extract()?;
    run(patch, |patch| match whole {
        Some(q) => patch.notch_filter(&given, q),
        None => patch.notch_filter(&given, quality),
    })
}

/// `patch.detrend(dim, type=type)`.
#[pyfunction]
#[pyo3(signature = (patch, dim, r#type=None))]
fn detrend<'py>(
    patch: &Bound<'py, PyAny>,
    dim: &str,
    r#type: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = match r#type {
        None => Detrend::default(),
        Some("linear") => Detrend::default().trend(Trend::Linear),
        Some("constant") => Detrend::default().trend(Trend::Constant),
        Some(_) => return Err(unstated("a trend")),
    };
    run(patch, |patch| patch.detrend(dim, &options))
}

#[pyfunction]
fn demean<'py>(patch: &Bound<'py, PyAny>, dim: &str) -> PyResult<Bound<'py, PyDict>> {
    run(patch, |patch| patch.demean(dim))
}

#[pyfunction]
fn standardize<'py>(patch: &Bound<'py, PyAny>, dim: &str) -> PyResult<Bound<'py, PyDict>> {
    run(patch, |patch| patch.standardize(dim))
}

/// `patch.normalize(dim, norm=norm, window=window, samples=samples)`.
#[pyfunction]
#[pyo3(signature = (patch, dim, norm=None, window=None, samples=None))]
fn normalize<'py>(
    patch: &Bound<'py, PyAny>,
    dim: &str,
    norm: Option<&str>,
    window: Option<&Bound<'py, PyAny>>,
    samples: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut options = Normalize::default();
    if let Some(norm) = norm {
        options = options.norm(match norm {
            "l1" => Norm::L1,
            "l2" => Norm::L2,
            "max" => Norm::Max,
            "bit" => Norm::Bit,
            _ => return Err(unstated("a norm")),
        });
    }
    if let Some(window) = window.map(amount_in).transpose()?.flatten() {
        options = options.window(window);
    }
    if let Some(samples) = samples {
        options = options.samples(samples);
    }
    run(patch, |patch| patch.normalize(dim, &options))
}

/// `patch.taper(window_type=window_type, **edges)`.
#[pyfunction]
#[pyo3(signature = (patch, window_type=None, **edges))]
fn taper<'py>(
    patch: &Bound<'py, PyAny>,
    window_type: Option<&str>,
    edges: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (dim, value) = along(edges)?;
    let edges = match value.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>() {
        Err(_) => amount_in(&value)?.map(Edges::both),
        Ok((start, stop)) => match (amount_in(&start)?, amount_in(&stop)?) {
            (Some(start), Some(stop)) => Some(Edges::each(start, stop)),
            (Some(start), None) => Some(Edges::start(start)),
            (None, Some(stop)) => Some(Edges::stop(stop)),
            (None, None) => None,
        },
    };
    let edges = edges.ok_or_else(|| unstated("edges"))?;
    let options = match window_type {
        None => Taper::default(),
        Some(name) => Taper::default().window(named(name)?),
    };
    run(patch, |patch| patch.taper(&dim, edges, &options))
}

/// The samples of a window, as `dascore.utils.signal.get_window` gives them.
#[pyfunction]
fn window(name: &str, size: usize) -> PyResult<Vec<f64>> {
    Ok(named(name)?.samples(size))
}

/// `patch.differentiate(dim, step=step)`.
#[pyfunction]
#[pyo3(signature = (patch, dim, step=None))]
fn differentiate<'py>(
    patch: &Bound<'py, PyAny>,
    dim: &Bound<'py, PyAny>,
    step: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut options = Differentiate::default();
    if let Some(step) = step {
        options = options.step(step);
    }
    let dims = dims_in(dim)?;
    let dims: Vec<&str> = dims.iter().map(String::as_str).collect();
    run(patch, |patch| patch.differentiate(&dims, &options))
}

/// `patch.integrate(dim, definite=definite)`.
#[pyfunction]
#[pyo3(signature = (patch, dim, definite=None))]
fn integrate<'py>(
    patch: &Bound<'py, PyAny>,
    dim: &Bound<'py, PyAny>,
    definite: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut options = Integrate::default();
    if let Some(definite) = definite {
        options = options.definite(definite);
    }
    let dims = dims_in(dim)?;
    let dims: Vec<&str> = dims.iter().map(String::as_str).collect();
    run(patch, |patch| patch.integrate(&dims, &options))
}

/// The dimensions a `dim` argument names; None names them all.
fn dims_in(dim: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if dim.is_none() {
        return Ok(vec![]);
    }
    dim.extract::<String>()
        .map(|one| vec![one])
        .or_else(|_| dim.extract())
}

fn named(name: &str) -> PyResult<Window> {
    let found = Window::NAMED.iter().find(|(n, _)| *n == name);
    found.map(|(_, w)| *w).ok_or_else(|| unstated("a window"))
}

/// What the tests ask that no Rust caller can.
fn unstated(what: &str) -> PyErr {
    PyTypeError::new_err(format!("{what} the Rust API cannot state"))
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
