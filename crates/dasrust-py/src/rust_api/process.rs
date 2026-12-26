//! Processing methods of the Rust API on a dasrust patch, called as dascore
//! calls them and answered as `patch` answers.

use dasrust::{
    Amount, Antialias, Backend, Band, CoordChange, Correlate, Data, Decimate, Detrend, Dft,
    Differentiate, Dims, Direction, Edges, Error, Integrate, Labels, Norm, Normalize, PassFilter,
    Patch, PhaseShift, Resample, Sources, Stalta, Stft, Taper, Trend, Whiten, Window, same_coords,
};
use dasrust_core::kernels::design;
use dasrust_core::kernels::filter::Sections;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyTuple};

use super::patch::{answer, patch_in, raised};
use crate::errors::to_py;
use crate::managed;
use crate::public::Known;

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
    m.add_function(wrap_pyfunction!(decimate, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(resample, m)?)?;
    m.add_function(wrap_pyfunction!(hilbert, m)?)?;
    m.add_function(wrap_pyfunction!(envelope, m)?)?;
    m.add_function(wrap_pyfunction!(stalta, m)?)?;
    m.add_function(wrap_pyfunction!(dft, m)?)?;
    m.add_function(wrap_pyfunction!(idft, m)?)?;
    m.add_function(wrap_pyfunction!(stft, m)?)?;
    m.add_function(wrap_pyfunction!(istft, m)?)?;
    m.add_function(wrap_pyfunction!(correlate, m)?)?;
    m.add_function(wrap_pyfunction!(whiten, m)?)?;
    m.add_function(wrap_pyfunction!(dispersion_phase_shift, m)?)?;
    m.add_function(wrap_pyfunction!(update_coords, m)?)?;
    m.add_function(wrap_pyfunction!(chebyshev, m)?)?;
    m.add_function(wrap_pyfunction!(windowed_sinc, m)?)?;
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

/// What a method gives of the patch, checked to be what it gives on the
/// lazy backend (`alike`).
fn run<'py>(
    patch: &Bound<'py, PyAny>,
    method: impl FnOnce(Patch) -> dasrust::Result<Patch> + Clone,
) -> PyResult<Bound<'py, PyDict>> {
    let py = patch.py();
    let patch = patch_in(patch)?;
    let out = method.clone()(patch.clone());
    let lazy = method(pending(&patch).expect("a step that gives its samples back"));
    alike(py, &out, lazy)?;
    answer(py, &out.map_err(|e| raised(py, e))?)
}

/// The patch on the lazy backend, its samples a step's still to be run.
fn pending(patch: &Patch) -> dasrust::Result<Patch> {
    let lazy = patch.set_backend(Backend::Lazy);
    let (coords, attrs) = (patch.coords().clone(), patch.attrs().clone());
    let given = |data: &Data| Ok(data.clone());
    lazy.computed("given", coords, attrs, patch.dtype().clone(), given)
}

/// What only the samples tell a method to refuse, so that a lazy patch's
/// waits until they are made.
const TOLD_BY_SAMPLES: [&str; 2] = [
    "detrend fits no line to an infinite sample.",
    "The sum of a window is past float64.",
];

/// A call on the lazy backend gives what it gives at once: the coordinates,
/// the attrs and the dtype when it is called, the samples waiting, and the
/// same ones when they are asked for; and it refuses the same when it is
/// called, or where the samples tell, when they are asked for.
fn alike(
    py: Python<'_>,
    at_once: &dasrust::Result<Patch>,
    lazy: dasrust::Result<Patch>,
) -> PyResult<()> {
    let (made, lazy) = match (at_once, lazy) {
        (Ok(made), Ok(lazy)) => (made, lazy),
        (Err(why), Err(lazy)) => {
            assert_eq!(why.to_string(), lazy.to_string());
            return Ok(());
        }
        (Err(why), Ok(lazy)) => match lazy.load() {
            Err(Error::Step { why: late, .. }) => {
                assert_eq!(why.to_string(), late.to_string());
                let told = TOLD_BY_SAMPLES
                    .iter()
                    .any(|said| late.to_string().contains(said));
                assert!(told, "refused only once computed: {late}");
                return Ok(());
            }
            other => panic!("{why} at once, and {other:?} lazily"),
        },
        (Ok(_), Err(why)) => panic!("refused on the lazy backend alone: {why}"),
    };
    assert!(lazy.is_pending() && !made.is_pending());
    assert_eq!((lazy.dtype(), lazy.shape()), (made.dtype(), made.shape()));
    assert!(same_coords(lazy.coords(), made.coords()).map_err(|e| raised(py, e))?);
    assert_eq!(lazy.attrs(), made.attrs());
    let bytes = |patch: &Patch| {
        let data = answer(py, patch)?.get_item("data")?;
        data.expect("the samples").call_method0("tobytes")
    };
    assert!(
        bytes(&lazy)?.eq(bytes(made)?)?,
        "other samples on the lazy backend"
    );
    Ok(())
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
    run(patch, |patch| patch.differentiate(dims, &options))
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
    run(patch, |patch| patch.integrate(dims, &options))
}

/// The dimensions a `dim` argument names.
fn dims_in(dim: &Bound<'_, PyAny>) -> PyResult<Dims> {
    if dim.is_none() {
        return Ok(Dims::All);
    }
    match dim.extract::<String>() {
        Ok(name) => Ok(Dims::One(name)),
        Err(_) => Ok(Dims::Each(dim.extract()?)),
    }
}

fn named(name: &str) -> PyResult<Window> {
    let found = Window::NAMED.iter().find(|(n, _)| *n == name);
    found.map(|(_, w)| *w).ok_or_else(|| unstated("a window"))
}

/// The sections `decimate` filters with before it takes samples.
#[pyfunction]
fn chebyshev(py: Python<'_>, order: usize, ripple: f64, corner: f64) -> PyResult<Coefficients> {
    design::chebyshev(order, ripple, corner).map_err(|e| to_py(py, e, None))
}

/// The weights `decimate` filters with before it takes samples.
#[pyfunction]
fn windowed_sinc(half: usize, corner: f64) -> Vec<f64> {
    design::windowed_sinc(half, corner)
}

/// `patch.decimate(filter_type=filter_type, **factor)`, the filter left at
/// the Rust API's default where none is given, and "none" for none.
#[pyfunction]
#[pyo3(signature = (patch, filter_type="iir", **factor))]
fn decimate<'py>(
    patch: &Bound<'py, PyAny>,
    filter_type: Option<&str>,
    factor: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (dim, factor) = along(factor)?;
    let factor: usize = factor.extract()?;
    let options = match filter_type {
        Some("iir") => Decimate::default(),
        Some("fir") => Decimate::default().filter(Antialias::Fir),
        None => Decimate::default().filter(None),
        Some(_) => return Err(unstated("a filter")),
    };
    run(patch, |patch| patch.decimate(&dim, factor, &options))
}

/// `patch.interpolate(**positions)`.
#[pyfunction]
#[pyo3(signature = (patch, **positions))]
fn interpolate<'py>(
    patch: &Bound<'py, PyAny>,
    positions: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (dim, positions) = along(positions)?;
    let positions = match positions.is_none() {
        true => None,
        false => Some(labels_in(&positions)?),
    };
    run(patch, |patch| patch.interpolate(&dim, positions.as_ref()))
}

/// `patch.resample(samples=samples, **to)`.
#[pyfunction]
#[pyo3(signature = (patch, samples=None, **to))]
fn resample<'py>(
    patch: &Bound<'py, PyAny>,
    samples: Option<bool>,
    to: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (dim, to) = along(to)?;
    let to = amount_in(&to)?.ok_or_else(|| unstated("a period"))?;
    let options = samples.map_or(Resample::default(), |s| Resample::default().samples(s));
    run(patch, |patch| patch.resample(&dim, to, &options))
}

/// `patch.hilbert(dim)`.
#[pyfunction]
fn hilbert<'py>(patch: &Bound<'py, PyAny>, dim: &str) -> PyResult<Bound<'py, PyDict>> {
    run(patch, |patch| patch.hilbert(dim))
}

/// `patch.envelope(dim)`.
#[pyfunction]
fn envelope<'py>(patch: &Bound<'py, PyAny>, dim: &str) -> PyResult<Bound<'py, PyDict>> {
    run(patch, |patch| patch.envelope(dim))
}

/// `patch.stalta(samples=samples, **windows)`.
#[pyfunction]
#[pyo3(signature = (patch, samples=None, **windows))]
fn stalta<'py>(
    patch: &Bound<'py, PyAny>,
    samples: Option<bool>,
    windows: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (dim, windows) = along(windows)?;
    let (short, long): (Bound<'_, PyAny>, Bound<'_, PyAny>) = windows.extract()?;
    let (Some(short), Some(long)) = (amount_in(&short)?, amount_in(&long)?) else {
        return Err(unstated("an open window"));
    };
    let options = samples.map_or(Stalta::default(), |s| Stalta::default().samples(s));
    run(patch, |patch| patch.stalta(&dim, (short, long), &options))
}

/// `patch.dft(dim, real=real, pad=pad)`.
#[pyfunction]
#[pyo3(signature = (patch, dim, real=None, pad=None))]
fn dft<'py>(
    patch: &Bound<'py, PyAny>,
    dim: &Bound<'py, PyAny>,
    real: Option<&Bound<'py, PyAny>>,
    pad: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut options = Dft::default();
    if let Some(real) = real {
        options = match real.extract::<bool>() {
            Ok(true) => options.real(),
            Ok(false) => return Err(PyValueError::new_err("the Rust API has no real=False")),
            Err(_) => options.real_along(&real.extract::<String>()?),
        };
    }
    if let Some(pad) = pad {
        options = options.pad(pad);
    }
    let dims = dims_in(dim)?;
    run(patch, |patch| patch.dft(dims, &options))
}

/// `patch.idft(dim)`.
#[pyfunction]
#[pyo3(signature = (patch, dim=None))]
fn idft<'py>(
    patch: &Bound<'py, PyAny>,
    dim: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let dims = dim.map_or(Ok(Dims::All), dims_in)?;
    run(patch, |patch| patch.idft(dims))
}

/// `patch.stft(taper_window=.., samples=.., nfft=.., **window)`, its
/// `overlap` among the window, where None is none and not the default.
#[pyfunction]
#[pyo3(signature = (patch, taper_window=None, samples=None, nfft=None, **window))]
fn stft<'py>(
    patch: &Bound<'py, PyAny>,
    taper_window: Option<&str>,
    samples: Option<bool>,
    nfft: Option<&Bound<'py, PyAny>>,
    window: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut options = Stft::default();
    if let Some(window) = window
        && let Some(overlap) = window.get_item("overlap")?
    {
        window.del_item("overlap")?;
        options = match amount_in(&overlap)? {
            Some(overlap) => options.overlap(overlap),
            None => options.no_overlap(),
        };
    }
    let (dim, size) = along(window)?;
    let size = amount_in(&size)?.ok_or_else(|| unstated("an open window"))?;
    if let Some(name) = taper_window {
        options = options.taper_window(named(name)?);
    }
    if let Some(samples) = samples {
        options = options.samples(samples);
    }
    if let Some(nfft) = nfft.map(amount_in).transpose()?.flatten() {
        options = options.nfft(nfft);
    }
    run(patch, |patch| patch.stft(&dim, size, &options))
}

/// `patch.istft()`.
#[pyfunction]
fn istft<'py>(patch: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    run(patch, |patch| patch.istft())
}

/// `patch.whiten(smooth_size=.., water_level=.., **band)`.
#[pyfunction]
#[pyo3(signature = (patch, smooth_size=None, water_level=None, **band))]
fn whiten<'py>(
    patch: &Bound<'py, PyAny>,
    smooth_size: Option<f64>,
    water_level: Option<f64>,
    band: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (dim, corners) = along(band)?;
    let mut options = Whiten::default();
    if let Some(size) = smooth_size {
        options = options.smooth_size(size);
    }
    if let Some(level) = water_level {
        options = options.water_level(level);
    }
    if !corners.is_none() {
        let corners: Vec<f64> = corners.extract()?;
        options = match corners[..] {
            [a, b] => options.band([a, b]),
            [a, b, c, d] => options.band([a, b, c, d]),
            [a, b, c] => options.band([a, b, c]),
            _ => return Err(PyValueError::new_err("no band of so many corners")),
        };
    }
    run(patch, |patch| patch.whiten(&dim, &options))
}

/// `patch.correlate(samples=.., lag_dim=.., normalize=.., **sources)`, and
/// with the largest lag that only the Rust API takes.
#[pyfunction]
#[pyo3(signature = (patch, samples=None, lag_dim=None, normalize=None, max_lag=None, **sources))]
fn correlate<'py>(
    patch: &Bound<'py, PyAny>,
    samples: Option<bool>,
    lag_dim: Option<&str>,
    normalize: Option<bool>,
    max_lag: Option<&Bound<'py, PyAny>>,
    sources: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (dim, given) = along(sources)?;
    let sources = match given.hasattr("dtype")? {
        true => labels_in(&given)?.into(),
        false => amount_in(&given)?.map_or(Sources::All, Sources::One),
    };
    let mut options = Correlate::default();
    if let Some(samples) = samples {
        options = options.samples(samples);
    }
    if let Some(dim) = lag_dim {
        options = options.lag_dim(dim);
    }
    if let Some(normalize) = normalize {
        options = options.normalize(normalize);
    }
    if let Some(lag) = max_lag.map(amount_in).transpose()?.flatten() {
        options = options.max_lag(lag);
    }
    run(patch, |patch| patch.correlate(&dim, sources, &options))
}

/// `patch.dispersion_phase_shift(phase_velocities, ..)`, `normalize`
/// "phase" or None, with the Rust API's `direction`.
#[pyfunction]
#[pyo3(signature = (
    patch, phase_velocities, approx_resolution=None, approx_freq=None, time_dim=None,
    distance_dim=None, source_distance=None, normalize=Some("phase"), direction=None,
))]
#[allow(clippy::too_many_arguments)]
fn dispersion_phase_shift<'py>(
    patch: &Bound<'py, PyAny>,
    phase_velocities: &Bound<'py, PyAny>,
    approx_resolution: Option<&Bound<'py, PyAny>>,
    approx_freq: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    time_dim: Option<&str>,
    distance_dim: Option<&str>,
    source_distance: Option<&Bound<'py, PyAny>>,
    normalize: Option<&str>,
    direction: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let velocities = labels_in(phase_velocities)?;
    let amount = |given: Option<&Bound<'py, PyAny>>| given.map(amount_in).transpose();
    let mut options = PhaseShift::default().normalize(normalize.is_some());
    if let Some(apart) = amount(approx_resolution)?.flatten() {
        options = options.approx_resolution(apart);
    }
    if let Some((low, high)) = approx_freq {
        let limit = |given| amount_in(given)?.ok_or_else(|| unstated("an open range"));
        options = options.approx_freq(limit(&low)?, limit(&high)?);
    }
    if let Some(dim) = time_dim {
        options = options.time_dim(dim);
    }
    if let Some(dim) = distance_dim {
        options = options.distance_dim(dim);
    }
    if let Some(source) = amount(source_distance)?.flatten() {
        options = options.source_distance(source);
    }
    options = options.direction(match direction {
        None | Some("increasing") => Direction::Increasing,
        Some("decreasing") => Direction::Decreasing,
        Some("both") => Direction::Both,
        Some(_) => return Err(unstated("another direction")),
    });
    run(patch, |patch| {
        patch.dispersion_phase_shift(&velocities, &options)
    })
}

/// An array of one axis: whole numbers, floats, nanoseconds, bools or text.
pub(super) fn labels_in(array: &Bound<'_, PyAny>) -> PyResult<Labels> {
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    let ints = || {
        let array = match kind.as_str() {
            "M" | "m" => &array.call_method1("astype", (format!("{kind}8[ns]"),))?,
            _ => array,
        };
        array
            .call_method1("astype", ("int64",))?
            .call_method0("tolist")?
            .extract()
    };
    Ok(match kind.as_str() {
        "i" => Labels::Int(ints()?),
        "f" => Labels::Float(array.call_method0("tolist")?.extract()?),
        "M" => Labels::Time(ints()?),
        "m" => Labels::Duration(ints()?),
        "b" => Labels::Bool(array.call_method0("tolist")?.extract()?),
        "U" => Labels::Text(array.call_method0("tolist")?.extract()?),
        _ => return Err(unstated("positions")),
    })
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
pub(super) fn amount_in(value: &Bound<'_, PyAny>) -> PyResult<Option<Amount>> {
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

/// `patch.update_coords(**changes)`, each None, a coordinate, or the
/// dimensions it lies along (None, a name or a tuple of them) and one.
#[pyfunction]
#[pyo3(signature = (patch, /, **changes))]
fn update_coords<'py>(
    patch: &Bound<'py, PyAny>,
    changes: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let read = |coord: &Bound<'py, PyAny>| Known::default().add(&managed::coordinate(coord)?);
    let mut given = vec![];
    for (name, change) in changes.into_iter().flat_map(|changes| changes.iter()) {
        let change = if change.is_none() {
            CoordChange::Drop
        } else if change.is_instance_of::<PyTuple>() {
            let (on, coord): (Option<Bound<'py, PyAny>>, Bound<'py, PyAny>) = change.extract()?;
            match on {
                None => CoordChange::Whole(read(&coord)?),
                Some(on) => CoordChange::Along(dims_in(&on)?, read(&coord)?),
            }
        } else {
            CoordChange::Own(read(&change)?)
        };
        given.push((name.extract::<String>()?, change));
    }
    run(patch, |patch| {
        let changes: Vec<_> = (given.iter())
            .map(|(name, change)| (&**name, change.clone()))
            .collect();
        patch.update_coords(&changes)
    })
}
