//! The engine's own kernels for dascore's operations, registered under the
//! daso3 backend in place of their bridges: the plan dascore derived read
//! into a step, computed with the interpreter released, or chained onto
//! pending values. Data a kernel does not compute (NaN, another dtype, a
//! reversed axis) go to the bridge.

use daso3_core::kernels::calculus::Spacing;
use daso3_core::kernels::correlate::{Correlation, Ends};
use daso3_core::kernels::count;
use daso3_core::kernels::dense::Dense;
use daso3_core::kernels::describe::{Descriptor, Format, Kind};
use daso3_core::kernels::despike::{Hampel, Medians};
use daso3_core::kernels::detect::{Kurtosis, Stalta};
use daso3_core::kernels::edges::Mode;
use daso3_core::kernels::energy::Energy;
use daso3_core::kernels::filter::Sections;
use daso3_core::kernels::iir::Filtfilt;
use daso3_core::kernels::interpolate::{Knots, Linear};
use daso3_core::kernels::lags::Lags;
use daso3_core::kernels::ops::{Along, Float, Norm, Reduction, Step};
use daso3_core::kernels::pointwise::{Arith, Condition, Gains, Map, Other, Term};
use daso3_core::kernels::rank::Median;
use daso3_core::kernels::samples::Ramps;
use daso3_core::kernels::slope::SlopeMask;
use daso3_core::kernels::spectral::Spectral;
use daso3_core::kernels::stack::PhaseStack;
use daso3_core::kernels::stft::{Istft, Stft};
use daso3_core::kernels::whiten::Whitening;
use daso3_core::kernels::window_rows::whole_rows;
use daso3_core::kernels::windows::{Tiling, Windows};
use numpy::{PyArrayDescrMethods, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PySlice, PyType};

use super::Array;
use super::bridge::Bridge;
use super::pending::Chained;

/// Which operation a kernel computes.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Detrend,
    Demean,
    Standardize,
    Normalize,
    PassFilter,
    Reduce(Reduction),
    Dft,
    Idft,
    Hilbert,
    Envelope,
    /// An operation run in each window and blended.
    Blend,
    /// The reductions of windows.
    Windows,
    Differentiate,
    Integrate,
    Decimate,
    Taper,
    Abs,
    Roll,
    Fillna,
    Where,
    /// Products and sums with the scalars that convert units.
    Units,
    /// The difference of samples a gauge apart, over its length.
    Staggered,
    /// scipy's linear interpolation along an axis.
    Interpolate,
    /// scipy's FFT resampling, then its interpolation where dascore asks.
    Resample,
    /// numpy's constant pad.
    Pad,
    /// The data times gains dascore planned.
    Gain,
    /// Each sample's neighbourhood median.
    Median,
    /// The Gaussian's correlations along axes.
    Gaussian,
    /// Savitzky-Golay's correlations, their ends refitted.
    Savgol,
    /// Outliers replaced by their neighbourhood's median.
    Hampel,
    /// A notch filter forward and back along axes in turn.
    Notch,
    /// A reduction a method names.
    Aggregate,
    /// The median of each lane taken out.
    Demedian,
    /// `pow_coord`'s curves, where one varies along the last axis.
    PowCoord,
    /// The Sobel gradient's correlations, a step of a chain only.
    Sobel,
    /// Spectral whitening.
    Whiten,
    /// Correlation with sources among the traces.
    Correlate,
    /// A mask of slopes in the 2-D frequency domain.
    Slope,
    /// A spectral descriptor of the power along a frequency axis.
    Describe(Kind),
    /// A frequency band's energy in rolling windows.
    Energy,
    /// A stack weighted by the coherence of its phases.
    Stack,
    /// The ratio of two rolling means.
    Stalta,
    /// Correlations' lags rolled so zero lag is central, over the step.
    CorrelateShift,
    /// Windows' spectra.
    Stft,
    /// Windows' spectra transformed back and blended.
    Istft,
    /// The kurtosis along an axis.
    Kurtosis,
}

/// The operations the engine computes, by the dascore class they run for.
pub const OPS: [(&str, &str, Op); 64] = [
    ("dascore.proc.detrend", "Detrend", Op::Detrend),
    ("dascore.proc.basic", "Demean", Op::Demean),
    ("dascore.proc.basic", "Standardize", Op::Standardize),
    ("dascore.proc.basic", "Normalize", Op::Normalize),
    ("dascore.proc.filter", "PassFilter", Op::PassFilter),
    (
        "dascore.proc.aggregate",
        "Mean",
        Op::Reduce(Reduction::Mean),
    ),
    ("dascore.proc.aggregate", "Sum", Op::Reduce(Reduction::Sum)),
    ("dascore.proc.aggregate", "Max", Op::Reduce(Reduction::Max)),
    ("dascore.proc.aggregate", "Min", Op::Reduce(Reduction::Min)),
    ("dascore.proc.aggregate", "Std", Op::Reduce(Reduction::Std)),
    ("dascore.proc.window", "Windowed", Op::Blend),
    ("dascore.proc.window", "WindowReduce", Op::Windows),
    ("dascore.transform.fourier", "Dft", Op::Dft),
    ("dascore.transform.fourier", "Idft", Op::Idft),
    ("dascore.transform.fourier", "Stft", Op::Stft),
    ("dascore.transform.fourier", "Istft", Op::Istft),
    ("dascore.transform.hilbert", "Hilbert", Op::Hilbert),
    ("dascore.transform.hilbert", "Envelope", Op::Envelope),
    (
        "dascore.transform.differentiate",
        "Differentiate",
        Op::Differentiate,
    ),
    ("dascore.transform.integrate", "Integrate", Op::Integrate),
    ("dascore.proc.resample", "Decimate", Op::Decimate),
    ("dascore.proc.taper", "Taper", Op::Taper),
    ("dascore.proc.basic", "Abs", Op::Abs),
    ("dascore.proc.basic", "Roll", Op::Roll),
    ("dascore.proc.basic", "Fillna", Op::Fillna),
    ("dascore.proc.basic", "Where", Op::Where),
    (
        "dascore.transform.strain",
        "VelocityToStrainRate",
        Op::Differentiate,
    ),
    ("dascore.proc.units", "ConvertUnits", Op::Units),
    ("dascore.proc.units", "SimplifyUnits", Op::Units),
    ("dascore.transform.strain", "RadiansToStrain", Op::Units),
    (
        "dascore.transform.strain",
        "VelocityToStrainRateEdgeless",
        Op::Staggered,
    ),
    ("dascore.proc.resample", "Interpolate", Op::Interpolate),
    ("dascore.proc.resample", "Resample", Op::Resample),
    ("dascore.proc.basic", "Pad", Op::Pad),
    ("dascore.proc.taper", "TaperRange", Op::Gain),
    ("dascore.proc.mute", "LineMute", Op::Gain),
    ("dascore.proc.mute", "SlopeMute", Op::Gain),
    ("dascore.proc.basic", "PowCoord", Op::PowCoord),
    ("dascore.proc.filter", "MedianFilter", Op::Median),
    ("dascore.proc.filter", "GaussianFilter", Op::Gaussian),
    ("dascore.proc.filter", "SavgolFilter", Op::Savgol),
    ("dascore.proc.hampel", "HampelFilter", Op::Hampel),
    ("dascore.proc.filter", "NotchFilter", Op::Notch),
    ("dascore.proc.filter", "SobelFilter", Op::Sobel),
    ("dascore.proc.whiten", "Whiten", Op::Whiten),
    ("dascore.proc.correlate", "Correlate", Op::Correlate),
    (
        "dascore.proc.correlate",
        "CorrelateShift",
        Op::CorrelateShift,
    ),
    ("dascore.proc.filter", "SlopeFilter", Op::Slope),
    (
        DESCRIPTORS,
        "SpectralCentroid",
        Op::Describe(Kind::Centroid),
    ),
    (DESCRIPTORS, "MedianFrequency", Op::Describe(Kind::Median)),
    (
        DESCRIPTORS,
        "SpectralPeakFrequency",
        Op::Describe(Kind::PeakFrequency),
    ),
    (
        DESCRIPTORS,
        "SpectralPeakAmplitude",
        Op::Describe(Kind::PeakAmplitude),
    ),
    (
        DESCRIPTORS,
        "SpectralEntropy",
        Op::Describe(Kind::Entropy { normalize: false }),
    ),
    (
        DESCRIPTORS,
        "SpectralKurtosis",
        Op::Describe(Kind::Kurtosis),
    ),
    (
        DESCRIPTORS,
        "SpectralFlatness",
        Op::Describe(Kind::Flatness),
    ),
    ("dascore.transform.fbe", "Fbe", Op::Energy),
    ("dascore.transform.hilbert", "PhaseWeightedStack", Op::Stack),
    ("dascore.transform.stalta", "Stalta", Op::Stalta),
    ("dascore.transform.kurtosis", "Kurtosis", Op::Kurtosis),
    (
        "dascore.proc.aggregate",
        "Median",
        Op::Reduce(Reduction::Median),
    ),
    (
        "dascore.proc.aggregate",
        "First",
        Op::Reduce(Reduction::First),
    ),
    (
        "dascore.proc.aggregate",
        "Last",
        Op::Reduce(Reduction::Last),
    ),
    ("dascore.proc.aggregate", "Aggregate", Op::Aggregate),
    ("dascore.proc.basic", "Demedian", Op::Demedian),
];

/// The module of dascore's spectral descriptors.
const DESCRIPTORS: &str = "dascore.transform.spectral_descriptors";

/// The engine's operation for a class of dascore's, by its own name: a
/// subclass is not the class it inherits from.
pub fn op_for(cls: &Bound<'_, PyType>) -> Option<Op> {
    let (name, module) = (cls.qualname().ok()?, cls.module().ok()?);
    let (name, module) = (name.to_str().ok()?, module.to_str().ok()?);
    OPS.iter()
        .find(|(m, n, _)| *m == module && *n == name)
        .map(|(_, _, op)| *op)
}

/// The float a daso3 array holds natively, if it is one the engine computes.
pub fn float_of(array: &Bound<'_, Array>) -> Option<Float> {
    float_in(array.get().descr(array.py()))
}

/// The float of a native numpy dtype the engine computes, if it is one.
pub fn float_in(descr: &Bound<'_, numpy::PyArrayDescr>) -> Option<Float> {
    match (descr.kind(), descr.itemsize(), descr.byteorder() != b'>') {
        (b'f', 4, true) => Some(Float::F32),
        (b'f', 8, true) => Some(Float::F64),
        (b'c', 8, true) => Some(Float::C64),
        (b'c', 16, true) => Some(Float::C128),
        _ => None,
    }
}

/// numpy's dtype of a float the engine computes.
pub fn dtype_of(py: Python<'_>, float: Float) -> Bound<'_, numpy::PyArrayDescr> {
    match float {
        Float::F32 => numpy::dtype::<f32>(py),
        Float::F64 => numpy::dtype::<f64>(py),
        Float::C64 => numpy::dtype::<numpy::Complex32>(py),
        Float::C128 => numpy::dtype::<numpy::Complex64>(py),
    }
}

/// The step an operation's plan makes for data of `float` and `shape`, or
/// None where the plan is one the engine does not compute.
pub fn step_of(
    op: Op,
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
    float: Float,
    shape: &[usize],
) -> PyResult<Option<Step>> {
    let ndim = shape.len();
    let axis = || -> PyResult<usize> {
        let found = plan.get_item("axis")?.expect("an axis in the plan");
        found.extract()
    };
    let along =
        |op: Along| -> PyResult<Option<Step>> { Ok(Some(Step::Along { axis: axis()?, op })) };
    // a roll is a chain step along the last axis only: along another it
    // tied or lost to numpy's (chained against split, 0.99-1.29 of its time
    // at one thread, 0.94-1.03 at sixteen)
    let roll = |shift: i64| -> PyResult<Option<Step>> {
        let axis = axis()?;
        let op = Along::Roll(shift);
        Ok((axis + 1 == ndim).then_some(Step::Along { axis, op }))
    };
    match op {
        Op::Demean => along(Along::Demean),
        Op::Standardize => along(Along::Standardize),
        Op::Detrend => match processor.getattr("type")?.extract::<String>()?.as_str() {
            "linear" => along(Along::Detrend),
            _ => along(Along::Demean),
        },
        Op::Normalize => {
            if plan.get_item("window")?.is_some_and(|w| !w.is_none()) {
                return Ok(None);
            }
            let norm = match processor.getattr("norm")?.extract::<String>()?.as_str() {
                "l1" => Norm::L1,
                "l2" => Norm::L2,
                "max" => Norm::Max,
                "bit" => Norm::Bit,
                _ => return Ok(None),
            };
            along(Along::Normalize(norm))
        }
        Op::PassFilter => match sections_of(processor, plan)? {
            Some(sections) => Ok(Some(Step::Filter {
                axis: axis()?,
                sections,
            })),
            None => Ok(None),
        },
        Op::Reduce(op) => {
            let steps = plan.get_item("steps")?.expect("steps in the plan");
            let axes: Vec<(usize, bool)> = steps.extract()?;
            Ok(Some(Step::Reduce { op, axes }))
        }
        Op::Aggregate => match method_of(&processor.getattr("method")?)? {
            Some(op) => step_of(Op::Reduce(op), processor, plan, float, shape),
            None => Ok(None),
        },
        Op::Demedian => along(Along::Demedian),
        Op::Blend => blend_of(processor, plan, float, shape),
        Op::Windows => windows_of(processor, plan, ndim),
        Op::Hilbert | Op::Envelope => {
            let op = match op {
                Op::Hilbert => Spectral::Hilbert,
                _ => Spectral::Envelope,
            };
            Ok(Some(Step::Spectral { axis: axis()?, op }))
        }
        Op::Dft => dft_of(plan),
        Op::Stft => stft_of(processor, plan, shape),
        Op::Istft => istft_of(plan, shape),
        Op::Idft => idft_of(plan),
        Op::Differentiate => {
            let order = processor.getattr("order")?.extract::<i64>().ok();
            // dascore runs numpy's plain gradient for any step not past one
            let step = plan.get_item("step")?.expect("a step").extract::<i64>();
            let step = step.ok().map(|s| s.max(1) as usize);
            match (spacing_of(plan)?, order, step) {
                (Some((axis, spacing)), Some(2), Some(step)) => Ok(Some(Step::Along {
                    axis,
                    op: Along::Differentiate { spacing, step },
                })),
                _ => Ok(None),
            }
        }
        Op::Integrate => {
            let Some((axis, spacing)) = spacing_of(plan)? else {
                return Ok(None);
            };
            Ok(Some(match processor.getattr("definite")?.is_truthy()? {
                true => Step::Integral { axis, spacing },
                false => Step::Along {
                    axis,
                    op: Along::Integrate(spacing),
                },
            }))
        }
        Op::Decimate => decimate_of(processor, plan, float),
        Op::Taper => {
            let ramp = |key: &str| -> PyResult<Option<Vec<f64>>> {
                let ramp = plan.get_item(key)?.expect("a taper's plan");
                if ramp.is_none() {
                    return Ok(Some(vec![]));
                }
                let float64 = ramp
                    .getattr("dtype")?
                    .getattr("char")?
                    .extract::<String>()?
                    == "d";
                let flat = python!(ramp.py(), "numpy", "ravel")?.call1((ramp,))?;
                float64
                    .then(|| flat.call_method0("tolist")?.extract())
                    .transpose()
            };
            match (ramp("head")?, ramp("tail")?) {
                (Some(head), Some(tail)) => along(Along::Taper(Ramps { head, tail })),
                _ => Ok(None),
            }
        }
        Op::Abs => Ok(Some(Step::Map(Map::Abs))),
        Op::Roll => {
            let shift = plan.get_item("shift")?.expect("a shift").extract::<i64>();
            match shift {
                Ok(shift) => roll(shift),
                Err(_) => Ok(None),
            }
        }
        Op::Fillna => {
            let inf = processor.getattr("include_inf")?.is_truthy()?;
            let value = scalar_of(&processor.getattr("value")?, float);
            Ok(value.map(|value| Step::Map(Map::Fill { value, inf })))
        }
        Op::Where => where_of(processor, plan, float),
        Op::Units => Ok(units_of(plan)?.and_then(|terms| Arith::new(&terms).map(Step::Arith))),
        Op::Staggered => staggered_of(plan),
        Op::Interpolate => {
            let kind = processor.getattr("kind")?;
            Ok(linear_of(&kind, plan)?.map(Step::Interpolate))
        }
        Op::Resample => resample_of(processor, plan),
        Op::Pad => {
            let widths = plan.get_item("pad_width")?.expect("a pad's widths");
            let Ok(widths) = widths.extract::<Vec<(usize, usize)>>() else {
                return Ok(None);
            };
            let value = scalar_of(&processor.getattr("constant_values")?, float);
            Ok(value.map(|value| Step::Pad { widths, value }))
        }
        Op::Gain => gains_of(plan),
        Op::PowCoord => Ok(gains_of(plan)?.filter(along_last)),
        Op::Sobel => sobel_of(processor, plan, ndim),
        Op::Whiten => whiten_of(processor, plan),
        Op::Correlate => correlate_of(plan),
        Op::CorrelateShift => {
            let step = plan.get_item("step")?.expect("a step");
            // without the division, numpy's roll by half the lags
            if step.is_none() {
                return roll((shape[axis()?] / 2) as i64);
            }
            // a step of the data's float (dascore's `_operand`); any other
            // promotes them, numpy's
            let ours = match float {
                Float::F32 => python!(step.py(), "numpy", "float32")?,
                _ => python!(step.py(), "numpy", "float64")?,
            };
            match step.get_type().is(ours) {
                true => along(Along::Lagged(step.extract()?)),
                false => Ok(None),
            }
        }
        Op::Slope => slope_of(plan),
        Op::Describe(kind) => describe_of(kind, processor, plan),
        Op::Stalta => {
            let item = |key: &str| plan.get_item(key).map(|v| v.expect("a ratio's plan"));
            let (short, long): (usize, usize) = item("sizes")?.extract()?;
            let scale: Option<f64> = item("scale")?.extract()?;
            let stalta = Stalta { short, long, scale };
            Ok(Some(Step::Stalta {
                axis: axis()?,
                stalta,
            }))
        }
        Op::Kurtosis => {
            // the engine's loops are numba's; without numba, dascore runs
            // others (and warns)
            let windowed = python!(
                processor.py(),
                "dascore.transform._kurtosis_kernels",
                "_windowed_kurtosis"
            )?;
            if !windowed.getattr("jit_available")?.is_truthy()? {
                return Ok(None);
            }
            let item = |key: &str| plan.get_item(key).map(|v| v.expect("a kurtosis' plan"));
            let kurtosis = Kurtosis {
                window: item("nwin")?.extract()?,
                step: item("step")?.extract()?,
                recursive: processor.getattr("recursive")?.is_truthy()?,
            };
            Ok(Some(Step::Kurtosis {
                axis: axis()?,
                kurtosis,
            }))
        }
        Op::Stack => {
            let item = |key: &str| plan.get_item(key).map(|v| v.expect("a stack's plan"));
            // a numpy scalar's power promotes float32 data: numpy's
            let Some(power) = scalar_of(&processor.getattr("power")?, Float::F64) else {
                return Ok(None);
            };
            Ok(Some(Step::Stack(PhaseStack {
                transform: item("transform_axis")?.extract()?,
                stack: item("stack_axis")?.extract()?,
                power,
                squeeze: item("squeeze")?.is_truthy()?,
            })))
        }
        Op::Energy => {
            let item = |key: &str| plan.get_item(key).map(|v| v.expect("an energy's plan"));
            let sos = python!(processor.py(), "numpy", "asarray")?.call1((item("sos")?,))?;
            // `PassFilter()` runs forward and back
            let Some(sections) = sections_from(&sos, true)? else {
                return Ok(None);
            };
            let energy = Energy {
                sections,
                window: item("window")?.extract()?,
                step: item("step")?.extract()?,
                db: processor.getattr("db")?.is_truthy()?,
            };
            Ok(Some(Step::Energy {
                axis: axis()?,
                energy,
            }))
        }
        Op::Median => median_of(processor, plan),
        Op::Gaussian => gaussian_of(processor, plan),
        Op::Savgol => savgol_of(processor, plan),
        Op::Hampel => hampel_of(processor, plan),
        Op::Notch => notch_of(plan),
    }
}

/// The one value of a plan's sequence `key`; None where it holds more.
fn only(plan: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<usize>> {
    let values: Vec<usize> = plan.get_item(key)?.expect("a plan's key").extract()?;
    Ok((values.len() == 1).then(|| values[0]))
}

/// The values of a numpy array as a list.
fn listed<'py, T: FromPyObjectOwned<'py>>(array: &Bound<'py, PyAny>) -> PyResult<T> {
    let flat = python!(array.py(), "numpy", "ravel")?.call1((array,))?;
    flat.call_method0("tolist")?.extract().map_err(Into::into)
}

/// The step of an `stft` dascore planned: of real data along the last
/// axis alone, not detrended, the taper as dascore's `get_window_nd` makes
/// it. None for any other.
fn stft_of(
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
    shape: &[usize],
) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("an stft's plan"));
    let (Some(axis), Some(size), Some(stride), Some(nfft)) = (
        only(plan, "axes")?,
        only(plan, "size")?,
        only(plan, "stride")?,
        only(plan, "nffts")?,
    ) else {
        return Ok(None);
    };
    let detrended = processor.getattr("detrend")?.is_truthy()?;
    if axis + 1 != shape.len() || !item("real")?.is_truthy()? || detrended {
        return Ok(None);
    }
    let window = processor.getattr("taper_window")?;
    let taper = python!(processor.py(), "dascore.utils.signal", "get_window_nd")?;
    let steps: Vec<f64> = item("steps")?.extract()?;
    Ok(Some(Step::Stft(Stft {
        axis,
        size,
        stride,
        nfft,
        taper: listed(&taper.call1((window, (size,)))?)?,
        step: steps[0],
        cycles: listed(&item("cycles")?.get_item(0)?)?,
    })))
}

/// The step of an `istft` dascore planned: of an stft of real data along
/// one axis, its windows last and their bins before them, every window in
/// the order it was cut. None for any other.
fn istft_of(plan: &Bound<'_, PyDict>, shape: &[usize]) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("an istft's plan"));
    let (Some(centre), Some(swap), Some(size), Some(nfft), Some(stride), Some(n)) = (
        only(plan, "centres")?,
        only(plan, "swap")?,
        only(plan, "sizes")?,
        only(plan, "nffts")?,
        only(plan, "strides")?,
        only(plan, "shape")?,
    ) else {
        return Ok(None);
    };
    let ndim = shape.len();
    if centre + 1 != ndim || swap + 2 != ndim || !item("real")?.is_truthy()? {
        return Ok(None);
    }
    let steps: Vec<f64> = item("steps")?.extract()?;
    let istft = Istft {
        axis: swap,
        n,
        size,
        stride,
        nfft,
        weights: listed(&item("weights")?)?,
        step: steps[0],
        cycles: listed(&item("cycles")?.get_item(0)?)?,
    };
    // starts that are not numbers are dascore's to place
    let starts: Option<Vec<f64>> = listed(&item("starts")?.get_item(0)?).ok();
    Ok(starts
        .filter(|s| istft.as_cut(s))
        .map(|_| Step::Istft(istft)))
}

/// The reduction `aggregate`'s method names, by its name or as numpy's
/// NaN-skipping function itself; None for any other (a callable of the
/// user's).
fn method_of(method: &Bound<'_, PyAny>) -> PyResult<Option<Reduction>> {
    let py = method.py();
    let named = |name: &str| -> Option<Reduction> {
        Some(match name {
            "mean" => Reduction::Mean,
            "median" => Reduction::Median,
            "min" => Reduction::Min,
            "max" => Reduction::Max,
            "sum" => Reduction::Sum,
            "std" => Reduction::Std,
            "first" => Reduction::First,
            "last" => Reduction::Last,
            _ => return None,
        })
    };
    if let Ok(name) = method.extract::<String>() {
        return Ok(named(&name));
    }
    let numpy = py.import("numpy")?;
    for name in ["mean", "median", "min", "max", "sum", "std"] {
        if method.is(numpy.getattr(format!("nan{name}"))?) {
            return Ok(named(name));
        }
    }
    Ok(None)
}

/// A filter's boundary mode and constant, named as one string for every
/// axis and a Python number; None for any other.
fn mode_of(processor: &Bound<'_, PyAny>) -> PyResult<Option<(Mode, f64)>> {
    let mode = processor.getattr("mode")?.extract::<String>().ok();
    let cval = scalar_of(&processor.getattr("cval")?, Float::F64);
    Ok(mode.as_deref().and_then(Mode::named).zip(cval))
}

/// A window filter's sizes along every axis, from its plan.
fn sizes_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Vec<usize>>> {
    let size = plan.get_item("size")?.expect("a window filter's plan");
    Ok(size.extract::<Vec<usize>>().ok())
}

/// The engine's step for `median_filter`: scipy's rank filter of the
/// plan's sizes in one boundary mode.
fn median_of(processor: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let (Some(size), Some((mode, cval))) = (sizes_of(plan)?, mode_of(processor)?) else {
        return Ok(None);
    };
    Ok(Some(Step::Median(Median { size, mode, cval })))
}

/// The engine's step for `gaussian_filter`: a correlation along each axis
/// of the plan whose sigma scipy filters by, with scipy's weights for it
/// (reversed, as scipy correlates), its radius `truncate` sigmas.
fn gaussian_of(processor: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let py = processor.py();
    let Some((mode, cval)) = mode_of(processor)? else {
        return Ok(None);
    };
    let sigmas: Vec<f64> = plan.get_item("size")?.expect("sigmas").extract()?;
    let axes: Vec<usize> = plan.get_item("axes")?.expect("axes").extract()?;
    let Ok(truncate) = processor.getattr("truncate")?.extract::<f64>() else {
        return Ok(None);
    };
    let kernel = python!(py, "scipy.ndimage._filters", "_gaussian_kernel1d")?;
    let mut passes = vec![];
    for axis in axes {
        let sigma = sigmas[axis];
        if sigma <= 1e-15 {
            continue;
        }
        // scipy's `int(truncate * sigma + 0.5)`, which it refuses below zero
        let radius = (truncate * sigma + 0.5).trunc();
        if !(radius.is_finite() && radius >= 0.0) {
            return Ok(None);
        }
        let radius = radius as usize;
        let weights: Vec<f64> = kernel
            .call1((sigma, 0, radius))?
            .call_method0("tolist")?
            .extract()?;
        let weights = weights.into_iter().rev().collect();
        passes.push(Correlation {
            axis,
            weights,
            mode,
            cval,
            ends: None,
        });
    }
    Ok((!passes.is_empty()).then_some(Step::Correlate(passes)))
}

/// The engine's step for `savgol_filter`: scipy's convolution along each
/// axis of the plan in turn, its weights from scipy (reversed, as scipy
/// convolves); in the `"interp"` mode zeros past the ends and each end's
/// samples refitted, by the map numpy's fit makes of a window, for a
/// polynomial of order three at most.
/// None for an even window, or one scipy refuses.
fn savgol_of(processor: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let py = processor.py();
    let Some(size) = sizes_of(plan)? else {
        return Ok(None);
    };
    let axes: Vec<usize> = plan.get_item("axes")?.expect("axes").extract()?;
    let Ok(order) = processor.getattr("polyorder")?.extract::<usize>() else {
        return Ok(None);
    };
    let name = processor.getattr("mode")?.extract::<String>().ok();
    let interp = name.as_deref() == Some("interp");
    // a refit of a higher order is too ill-conditioned to bound
    if interp && order > 3 {
        return Ok(None);
    }
    let (mode, cval) = match (interp, name.as_deref()) {
        (true, _) => (Mode::Constant, 0.0),
        (false, Some("mirror" | "constant" | "nearest" | "wrap")) => match mode_of(processor)? {
            Some(found) => found,
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    let coefficients = python!(py, "scipy.signal", "savgol_coeffs")?;
    let numpy = py.import("numpy")?;
    // the fit of each place's unit sample, as numpy's polyfit (scaled)
    // fits them, evaluated at each place it refits: the map it makes
    let fit_of = |window: usize| -> PyResult<Bound<'_, PyAny>> {
        let places = numpy.call_method1("arange", (window,))?;
        let units = numpy.call_method1("eye", (window,))?;
        numpy.call_method1("polyfit", (places, units, order))
    };
    let rows = |fit: &Bound<'_, PyAny>, from: usize, to: usize| -> PyResult<Vec<Vec<f64>>> {
        let at = numpy
            .call_method1("arange", (from, to))?
            .call_method1("reshape", (-1, 1))?;
        numpy
            .call_method1("polyval", (fit, at))?
            .call_method0("tolist")?
            .extract()
    };
    let mut passes = vec![];
    for axis in axes {
        let window = size[axis];
        if window % 2 == 0 {
            return Ok(None);
        }
        let Ok(weights) = coefficients.call1((window, order)) else {
            return Ok(None);
        };
        let weights: Vec<f64> = weights.call_method0("tolist")?.extract()?;
        let half = window / 2;
        let ends = match interp {
            true => {
                let fit = fit_of(window)?;
                Some(Ends {
                    window,
                    start: rows(&fit, 0, half)?,
                    end: rows(&fit, window - half, window)?,
                })
            }
            false => None,
        };
        let weights = weights.into_iter().rev().collect();
        passes.push(Correlation {
            axis,
            weights,
            mode,
            cval,
            ends,
        });
    }
    Ok((!passes.is_empty()).then_some(Step::Correlate(passes)))
}

/// The engine's step for `hampel_filter`: scipy's rank filter of the whole
/// window in the reflect mode, or, approximately, dascore's moving median
/// along each axis in turn (bottleneck's where it is installed); the
/// threshold a Python number or a float64 scalar.
fn hampel_of(processor: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let py = processor.py();
    let Some(size) = sizes_of(plan)? else {
        return Ok(None);
    };
    let given = processor.getattr("threshold")?;
    let float64 = python!(py, "numpy", "float64")?;
    let (threshold, wide) = match scalar_of(&given, Float::F64) {
        Some(value) => (value, false),
        None if given.get_type().is(float64) => (given.extract::<f64>()?, true),
        None => return Ok(None),
    };
    let medians = match processor.getattr("approximate")?.is_truthy()? {
        true => {
            let engine = python!(py, "dascore.utils.moving", "has_engine")?;
            let trailing = engine.call1(("bottleneck",))?.is_truthy()?;
            Medians::Separable {
                sizes: size,
                trailing,
            }
        }
        false => Medians::Whole(Median {
            size,
            mode: Mode::Reflect,
            cval: 0.0,
        }),
    };
    Ok(Some(Step::Hampel(Hampel {
        medians,
        threshold,
        wide,
    })))
}

/// The engine's step for `notch_filter`: each of the plan's filters, run
/// forward and back along its axis in turn, from scipy's start states.
fn notch_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let py = plan.py();
    let given: Vec<(usize, Bound<'_, PyAny>, Bound<'_, PyAny>)> =
        match plan.get_item("filters")?.expect("filters").extract() {
            Ok(given) => given,
            Err(_) => return Ok(None),
        };
    let start = python!(py, "scipy.signal", "lfilter_zi")?;
    let mut filters = vec![];
    for (axis, b, a) in given {
        let list = |c: &Bound<'_, PyAny>| -> Option<Vec<f64>> {
            c.call_method0("tolist").ok()?.extract().ok()
        };
        let (Some(bs), Some(as_)) = (list(&b), list(&a)) else {
            return Ok(None);
        };
        let Some(zi) = start.call1((&b, &a)).ok().as_ref().and_then(list) else {
            return Ok(None);
        };
        filters.push(Filtfilt {
            axis,
            b: bs,
            a: as_,
            zi,
        });
    }
    Ok((!filters.is_empty()).then_some(Step::Notch(filters)))
}

/// The engine's step for an operation that multiplies the data by gains
/// dascore planned: an envelope's one (`env`) or `pow_coord`'s curves in
/// turn (`curves`), each float32 or float64, held as float64, which holds
/// either exactly; None for any other.
fn gains_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let given: Vec<Bound<'_, PyAny>> = match (plan.get_item("env")?, plan.get_item("curves")?) {
        (Some(env), _) => vec![env],
        (None, Some(curves)) => curves.extract()?,
        (None, None) => return Ok(None),
    };
    let mut gains = Vec::with_capacity(given.len());
    let mut wide = false;
    for gain in &given {
        let held = match (
            gain.cast::<numpy::PyArrayDyn<f64>>(),
            gain.cast::<numpy::PyArrayDyn<f32>>(),
        ) {
            (Ok(g), _) => {
                wide = true;
                let g = g.readonly();
                let g = g.as_array();
                let values = match g.as_slice() {
                    Some(values) => values.to_vec(),
                    None => g.iter().copied().collect(),
                };
                Dense::from_values(values, g.shape().to_vec())
            }
            (_, Ok(g)) => {
                let g = g.readonly();
                let g = g.as_array();
                Dense::from_values(
                    g.iter().map(|&v| f64::from(v)).collect(),
                    g.shape().to_vec(),
                )
            }
            _ => return Ok(None),
        };
        gains.push(held);
    }
    Ok(Some(Step::Gain(Gains { gains, wide })))
}

/// Whether a gain varies along the last axis. Curves along the others alone
/// (`pow_coord` along distance) chained tie with the chain split at them
/// (1.01-1.02 of its time at one thread), so they are numpy's.
fn along_last(step: &Step) -> bool {
    let Step::Gain(gains) = step else {
        return false;
    };
    (gains.gains.iter()).any(|g| g.shape.last().is_some_and(|&n| n > 1))
}

/// The engine's step for `sobel_filter`, a step of a chain only: scipy's
/// `sobel`, the difference `[-1, 0, 1]` along the plan's axis, then the
/// smoothing `[1, 2, 1]` along each other axis in turn, in one boundary
/// mode. Along the last axis it is scipy's: chained, the run took 1.13-1.15
/// of the chain split at it at one thread (0.93-0.94 along the first).
fn sobel_of(
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
    ndim: usize,
) -> PyResult<Option<Step>> {
    let Some((mode, cval)) = mode_of(processor)? else {
        return Ok(None);
    };
    let axis: usize = plan.get_item("axis")?.expect("an axis").extract()?;
    if axis + 1 >= ndim {
        return Ok(None);
    }
    let pass = |axis: usize, weights: Vec<f64>| Correlation {
        axis,
        weights,
        mode,
        cval,
        ends: None,
    };
    let mut passes = vec![pass(axis, vec![-1.0, 0.0, 1.0])];
    passes.extend(
        (0..ndim)
            .filter(|&a| a != axis)
            .map(|a| pass(a, vec![1.0, 2.0, 1.0])),
    );
    Ok(Some(Step::Correlate(passes)))
}

/// The engine's step for `whiten` of real data along one axis: dascore's
/// one-sided transform padded along that axis alone, the smoothing's
/// window and water level (which does nothing with no window), the taper's
/// gains, and the inverse to the padded length, trimmed of the padding;
/// None for a spectrum given (`transform` false) or any other plan.
fn whiten_of(processor: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a whitening's plan"));
    if !item("transform")?.is_truthy()? {
        return Ok(None);
    }
    let axis: usize = item("axis")?.extract()?;
    let dft = dft_of(&item("dft")?.cast_into::<PyDict>()?)?;
    let idft = idft_of(&item("idft")?.cast_into::<PyDict>()?)?;
    let (
        Some(Step::Spectral {
            axis: forward,
            op: Spectral::Dft {
                pad, real: true, ..
            },
        }),
        Some(Step::Spectral {
            axis: back,
            op:
                Spectral::Idft {
                    real: true,
                    size: Some(size),
                    keep,
                    step,
                },
        }),
    ) = (dft, idft)
    else {
        return Ok(None);
    };
    if forward != axis || back != axis {
        return Ok(None);
    }
    let window: Option<usize> = item("window")?.extract()?;
    let water = match window {
        Some(_) => processor.getattr("water_level")?.extract::<Option<f64>>()?,
        None => None,
    };
    let env = item("env")?;
    let env = match env.is_none() {
        true => None,
        false => {
            let flat = python!(env.py(), "numpy", "ravel")?.call1((env,))?;
            Some(flat.call_method0("tolist")?.extract::<Vec<f64>>()?)
        }
    };
    let whitening = Whitening {
        pad,
        size,
        keep: keep.unwrap_or((0, size)),
        window,
        water,
        env,
        step,
    };
    if !(step.is_finite() && step != 0.0) {
        return Ok(None);
    }
    Ok(Some(Step::Spectral {
        axis,
        op: Spectral::Whiten(whitening),
    }))
}

/// The engine's step for `correlate` with sources among the traces: the
/// correlation's padding and the transform's along the axis correlated,
/// the one-sided transform, the sources' indices, unit energies where
/// asked, the inverse to the padded length, and the lags rolled, divided
/// by the step or not; None for another patch's traces (`other`), a
/// spectrum given, or any other plan.
fn correlate_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a correlation's plan"));
    if plan.get_item("pair")?.is_some() || !item("transform")?.is_truthy()? {
        return Ok(None);
    }
    let dft = item("dft")?.cast_into::<PyDict>()?;
    let Some(Step::Spectral {
        axis,
        op: Spectral::Dft {
            pad, real: true, ..
        },
    }) = dft_of(&dft)?
    else {
        return Ok(None);
    };
    let widths: Vec<(usize, usize)> = item("pad_width")?.extract()?;
    let elsewhere = (widths.iter().enumerate()).any(|(a, w)| a != axis && *w != (0, 0));
    let Some(&(before, after)) = widths.get(axis).filter(|_| !elsewhere) else {
        return Ok(None);
    };
    let idft = idft_of(&item("idft")?.cast_into::<PyDict>()?)?;
    let Some(Step::Spectral {
        axis: back,
        op:
            Spectral::Idft {
                real: true,
                size: Some(length),
                keep: None,
                ..
            },
    }) = idft
    else {
        return Ok(None);
    };
    let shift = item("shift")?.cast_into::<PyDict>()?;
    let shifted: usize = shift.get_item("axis")?.expect("a shift's axis").extract()?;
    if back != axis || shifted != axis {
        return Ok(None);
    }
    // dascore's lags times the step, where it does not divide it out
    let scale = match shift.get_item("step")?.is_none_or(|s| s.is_none()) {
        true => dft.get_item("step")?.expect("a step").extract::<f64>()?,
        false => 1.0,
    };
    let index = item("index")?;
    let Some(sources) = ints(&index) else {
        return Ok(None);
    };
    let Ok(sources) = sources.into_iter().map(usize::try_from).collect() else {
        return Ok(None);
    };
    Ok(Some(Step::Lags(Lags {
        axis,
        source_axis: item("source_axis")?.extract()?,
        pad: (before + pad.0, after + pad.1),
        length,
        sources,
        normalize: plan.get_item("energy")?.is_some(),
        step: dft.get_item("step")?.expect("a step").extract()?,
        scale,
    })))
}

/// The engine's step for `slope_filter` of two-axis data: dascore's
/// padding and its mask over the centred 2-D spectrum, and the span of the
/// inverse kept along each axis; None for a spectrum given, or any other
/// plan.
fn slope_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let item = |key: &str| {
        plan.get_item(key)
            .map(|v| v.expect("a slope filter's plan"))
    };
    if !item("transform")?.is_truthy()? {
        return Ok(None);
    }
    let dft = item("dft")?.cast_into::<PyDict>()?;
    let idft = item("idft")?.cast_into::<PyDict>()?;
    fn get<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        d.get_item(key).map(|v| v.expect("a plan"))
    }
    let axes: Vec<usize> = get(&dft, "axes")?.extract()?;
    let back: Vec<usize> = get(&idft, "axes")?.extract()?;
    let both = |a: &[usize]| a.len() == 2 && a.contains(&0) && a.contains(&1);
    let real = get(&dft, "real")?.is_truthy()? || get(&idft, "real")?.is_truthy()?;
    if !(both(&axes) && both(&back)) || real || !get(&dft, "divisor")?.is_none() {
        return Ok(None);
    }
    let widths = get(&dft, "pad_width")?;
    let pad: Vec<(usize, usize)> = match widths.is_none() {
        true => vec![(0, 0); 2],
        false => widths.extract()?,
    };
    let given: Vec<usize> = get(&idft, "sizes")?.extract()?;
    let mut sizes = [0; 2];
    for (a, size) in back.iter().zip(given) {
        sizes[*a] = size;
    }
    let indexer = get(&idft, "indexer")?;
    let mut keep = [(0, sizes[0]), (0, sizes[1])];
    if !indexer.is_none() {
        let slices: Vec<Bound<'_, PyAny>> = indexer.extract()?;
        for (a, cut) in slices.iter().enumerate().take(2) {
            let (start, stop, stride): (isize, isize, isize) =
                cut.call_method1("indices", (sizes[a],))?.extract()?;
            if stride != 1 || start >= stop {
                return Ok(None);
            }
            keep[a] = (start as usize, stop as usize);
        }
    }
    let Ok(mask) = item("mask")?.cast_into::<numpy::PyArrayDyn<f64>>() else {
        return Ok(None);
    };
    let mask = mask.readonly();
    let mask = mask.as_array();
    if mask.shape() != sizes || pad.len() != 2 {
        return Ok(None);
    }
    Ok(Some(Step::Slope(SlopeMask {
        pad: [pad[0], pad[1]],
        keep,
        sizes,
        mask: mask.iter().copied().collect(),
        step: get(&dft, "step")?.extract()?,
    })))
}

/// The engine's step for a spectral descriptor: the plan's frequency
/// axis, the format the power is read in, the bins' order and those kept,
/// and their frequencies; None where dascore checks the power's symmetry
/// first (negative frequencies, `"auto"`), which it may refuse.
fn describe_of(
    kind: Kind,
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a descriptor's plan"));
    if !item("symmetric")?.is_none() {
        return Ok(None);
    }
    let format = match item("fmt")?.extract::<usize>()? {
        0 => Format::Fft,
        1 => Format::Amplitude,
        _ => Format::Power,
    };
    let order = item("order")?;
    let order = match order.is_none() {
        true => None,
        false => match ints(&order) {
            Some(o) => Some(o.into_iter().map(|k| k as usize).collect()),
            None => return Ok(None),
        },
    };
    let (Some(keep), Some(freqs)) = (ints(&item("keep")?), floats(&item("freqs")?)) else {
        return Ok(None);
    };
    let kind = match kind {
        Kind::Entropy { .. } => Kind::Entropy {
            normalize: processor.getattr("normalize")?.is_truthy()?,
        },
        other => other,
    };
    Ok(Some(Step::Describe(Descriptor {
        axis: item("axis")?.extract()?,
        kind,
        format,
        order,
        keep: keep.into_iter().map(|k| k as usize).collect(),
        freqs,
    })))
}

/// The engine's step for `resample`: scipy's real path to the plan's
/// `num` samples, with no window, then the plan's interpolation where it
/// has one; None for any other.
fn resample_of(processor: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a resampling's plan"));
    if !processor.getattr("window")?.is_none() {
        return Ok(None);
    }
    let axis: usize = item("axis")?.extract()?;
    // a length scipy refuses is scipy's to refuse
    let Ok(num) = usize::try_from(item("num")?.extract::<i64>()?) else {
        return Ok(None);
    };
    let then = match item("coord")?.is_none() {
        true => None,
        false => match linear_of(&processor.getattr("interp_kind")?, plan)? {
            Some(linear) => Some(linear),
            None => return Ok(None),
        },
    };
    let op = Spectral::Resample { num, then };
    Ok(Some(Step::Spectral { axis, op }))
}

/// scipy's linear interpolation of a plan's `coord` at its `samples`
/// along its `axis`, each an int64 or float64 array of one axis (the
/// samples taken as floats, as scipy takes them); None for another kind,
/// or positions the engine does not take.
fn linear_of(kind: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Linear>> {
    let item = |key: &str| {
        plan.get_item(key)
            .map(|v| v.expect("an interpolation's plan"))
    };
    if kind.extract::<String>().ok().as_deref() != Some("linear") {
        return Ok(None);
    }
    let axis: usize = item("axis")?.extract()?;
    let (coord, samples) = (item("coord")?, item("samples")?);
    let new: Vec<f64> = match (ints(&samples), floats(&samples)) {
        (Some(v), _) => v.iter().map(|&x| x as f64).collect(),
        (None, Some(v)) => v,
        (None, None) => return Ok(None),
    };
    let linear = match (ints(&coord), floats(&coord)) {
        (Some(x), _) => Linear::new(axis, Knots::Int(&x), &new),
        (None, Some(x)) => Linear::new(axis, Knots::Float(&x), &new),
        (None, None) => None,
    };
    Ok(linear)
}

/// The values of an int64 array of one axis.
fn ints(value: &Bound<'_, PyAny>) -> Option<Vec<i64>> {
    let array = value.cast::<numpy::PyArray1<i64>>().ok()?;
    Some(array.readonly().as_array().to_vec())
}

/// The values of a float64 array of one axis.
fn floats(value: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    let array = value.cast::<numpy::PyArray1<f64>>().ok()?;
    Some(array.readonly().as_array().to_vec())
}

/// The engine's step for `velocity_to_strain_rate_edgeless`: the plan's
/// two cuts along one axis, `lag` apart (`x[lag:]` and `x[:-lag]`, dascore
/// spelling each as a slice with its ends), and the gauge length as numpy
/// is handed it; None for any other.
fn staggered_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a difference's plan"));
    let cuts = |key: &str| -> PyResult<Vec<[Option<i64>; 3]>> {
        let given: Vec<Bound<'_, PySlice>> = item(key)?.extract()?;
        given
            .iter()
            .map(|c| {
                let end = |k: &str| c.getattr(k)?.extract::<Option<i64>>();
                Ok([end("start")?, end("stop")?, end("step")?])
            })
            .collect()
    };
    let (Ok(ahead), Ok(behind)) = (cuts("ahead"), cuts("behind")) else {
        return Ok(None);
    };
    let whole = [None, None, None];
    let cut: Vec<usize> = (0..ahead.len()).filter(|&a| ahead[a] != whole).collect();
    let ([axis], true) = (cut.as_slice(), ahead.len() == behind.len()) else {
        return Ok(None);
    };
    let others = (0..ahead.len()).all(|a| a == *axis || behind[a] == whole);
    let (lag, stop, count) = match (ahead[*axis], behind[*axis]) {
        ([Some(lag), Some(stop), Some(1)], [Some(0), Some(count), Some(1)]) => (lag, stop, count),
        _ => return Ok(None),
    };
    let Some(gauge) = scale_of(&item("gauge_length")?)? else {
        return Ok(None);
    };
    let fits = others && lag > 0 && count >= 0 && stop - lag == count;
    Ok(fits.then_some(Step::Staggered {
        axis: *axis,
        lag: lag as usize,
        gauge,
    }))
}

/// The terms a unit conversion's plan multiplies and adds in turn:
/// `convert_units`' `(x * mult1 + add) * mult2`, `simplify_units`' `x *
/// factor`, `radians_to_strain`'s `x * const * factor`; none where it does
/// nothing (`Some(vec![])`), None where a scalar is not one numpy reads as
/// a float the engine takes.
fn units_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Vec<Term>>> {
    let get = |key: &str| plan.get_item(key).map(|v| v.filter(|v| !v.is_none()));
    let spelled: Vec<(bool, Bound<'_, PyAny>)> =
        match (get("mult1")?, get("const")?, get("factor")?) {
            (Some(m1), _, _) => vec![
                (false, m1),
                (true, get("add")?.expect("a conversion's sum")),
                (false, get("mult2")?.expect("a conversion's product")),
            ],
            (None, Some(c), Some(f)) => vec![(false, c), (false, f)],
            (None, None, Some(f)) if plan.len() == 1 && !f.eq(1)? => vec![(false, f)],
            _ => return Ok(Some(vec![])),
        };
    Ok(spelled.iter().map(|(add, v)| term_of(v, *add)).collect())
}

/// A scalar as numpy takes it with float data: a Python float, or an
/// integer float64 holds exactly, in the data's float; a float64 scalar in
/// float64; a float32 scalar as float32. None for any other.
fn term_of(value: &Bound<'_, PyAny>, add: bool) -> Option<Term> {
    let py = value.py();
    let kind = value.get_type();
    let float64 = python!(py, "numpy", "float64").is_ok_and(|k| kind.is(k));
    let float32 = python!(py, "numpy", "float32").is_ok_and(|k| kind.is(k));
    let (value, wide) = if value.is_exact_instance_of::<PyFloat>() {
        (value.extract::<f64>().ok()?, false)
    } else if value.is_exact_instance_of::<PyInt>() {
        let v = value.extract::<i64>().ok()?;
        (v.unsigned_abs() <= 1 << 53).then_some((v as f64, false))?
    } else if float64 {
        (value.extract::<f64>().ok()?, true)
    } else if float32 {
        (value.extract::<f64>().ok()?, false)
    } else {
        return None;
    };
    Some(Term { add, value, wide })
}

/// A Python number as numpy casts it to `float`: a float, or an integer
/// float64 holds exactly; None for any other, or one the cast overflows.
fn scalar_of(value: &Bound<'_, PyAny>, float: Float) -> Option<f64> {
    let exact = if value.is_exact_instance_of::<PyFloat>() {
        value.extract::<f64>().ok()
    } else if value.is_exact_instance_of::<PyInt>() {
        let n = value.extract::<i64>().ok()?;
        (n.unsigned_abs() <= 1 << 53).then_some(n as f64)
    } else {
        None
    }?;
    let overflows = float == Float::F32 && exact.is_finite() && !(exact as f32).is_finite();
    (!overflows).then_some(exact)
}

/// The one axis of a derivative's or integral's plan and its step as numpy
/// is handed it: a Python float, or numpy's float64, which widens float32
/// data; None for several axes or a coordinate's values.
fn spacing_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<(usize, Spacing)>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a spacing's plan"));
    let axes: Vec<usize> = item("axes")?.extract()?;
    let spacing: Vec<Bound<'_, PyAny>> = item("spacing")?.extract()?;
    let ([axis], [dx]) = (axes.as_slice(), spacing.as_slice()) else {
        return Ok(None);
    };
    Ok(scale_of(dx)?.map(|spacing| (*axis, spacing)))
}

/// A step or a length as numpy is handed it: a Python float, or numpy's
/// float64, which widens float32 data; None for any other.
fn scale_of(dx: &Bound<'_, PyAny>) -> PyResult<Option<Spacing>> {
    let wide = match dx.is_exact_instance_of::<PyFloat>() {
        true => false,
        false if dx.get_type().is(python!(dx.py(), "numpy", "float64")?) => true,
        false => return Ok(None),
    };
    Ok(Some(Spacing {
        dx: dx.extract()?,
        wide,
    }))
}

/// The engine's step for `decimate`: every factor-th sample from the
/// first, after scipy's default anti-aliasing filter (an order-8 Chebyshev
/// I lowpass designed in the data's float, run forward and back) where
/// `filter_type="iir"`; None for the FIR filter.
fn decimate_of(
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
    float: Float,
) -> PyResult<Option<Step>> {
    let py = processor.py();
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a decimation's plan"));
    let axis: usize = item("axis")?.extract()?;
    // a negative factor (numpy's reversed stride) is numpy's
    let factor = item("factor")?.extract::<usize>().unwrap_or(0);
    if factor == 0 {
        return Ok(None);
    }
    let slices: Vec<Bound<'_, PyAny>> = item("slices")?.extract()?;
    for (a, cut) in slices.iter().enumerate() {
        let parts = ["start", "stop", "step"].map(|k| cut.getattr(k));
        let [start, stop, step] = parts.map(|p| p.ok().filter(|p| !p.is_none()));
        let taken = match a == axis {
            true => step.map(|s| s.extract::<usize>().ok() == Some(factor)),
            false => Some(step.is_none()),
        };
        let first = start.is_none_or(|s| s.extract::<usize>().ok() == Some(0));
        if !(first && stop.is_none() && taken.unwrap_or(factor == 1)) {
            return Ok(None);
        }
    }
    let filter = processor.getattr("filter_type")?;
    let sections = match filter.is_truthy()? {
        false => None,
        true if filter.extract::<String>().ok().as_deref() == Some("iir") => {
            let design = python!(py, "scipy.signal", "cheby1")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("output", "sos")?;
            let sos = design.call((8, 0.05, 0.8 / factor as f64), Some(&kwargs))?;
            let dtype = dtype_of(py, float);
            let sos = python!(py, "numpy", "asarray")?.call1((sos, dtype))?;
            match sections_from(&sos, true)? {
                Some(sections) => Some(sections),
                None => return Ok(None),
            }
        }
        true => return Ok(None),
    };
    Ok(Some(Step::Decimate {
        axis,
        factor,
        sections,
    }))
}

/// The engine's step for `where`: a condition of the data's shape, aligned
/// already, and a Python number or a patch of the data's float to fill
/// with. The condition's values are read now (a pending condition made);
/// dascore has made an array given read-only.
fn where_of(
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
    float: Float,
) -> PyResult<Option<Step>> {
    let py = processor.py();
    for key in ["data_steps", "cond_steps", "other_steps"] {
        let steps = plan.get_item(key)?.expect("a where's plan");
        if steps.try_iter()?.any(|s| s.is_ok_and(|s| !s.is_none())) {
            return Ok(None);
        }
    }
    let patch = python!(py, "dascore", "Patch")?;
    let Some((cond, kind)) = operand(processor.getattr("cond")?, patch)? else {
        return Ok(None);
    };
    if kind.kind() != b'b' || kind.itemsize() != 1 {
        return Ok(None);
    }
    let other = processor.getattr("other")?;
    let other = match scalar_of(&other, Float::F64) {
        Some(value) => Other::Value(value),
        None if other.is_instance(patch)? => match operand(other, patch)? {
            Some((values, descr)) if descr.is_equiv_to(&dtype_of(py, float)) => {
                Other::Values(values)
            }
            _ => return Ok(None),
        },
        None => return Ok(None),
    };
    Ok(Some(Step::Where(Condition { cond, other })))
}

/// The values of a `where` operand, a patch's data or an array, as the
/// engine holds them (pending values made), and their dtype; None for what
/// numpy reads as objects.
fn operand<'py>(
    value: Bound<'py, PyAny>,
    patch: &Bound<'py, PyAny>,
) -> PyResult<Option<(Dense, Bound<'py, numpy::PyArrayDescr>)>> {
    let py = value.py();
    let value = match value.is_instance(patch)? {
        true => value.getattr("data")?,
        false => value,
    };
    let array = match value.cast_into::<Array>() {
        Ok(array) => array,
        Err(e) => {
            let read = python!(py, "numpy", "asarray")?.call1((e.into_inner(),))?;
            match Array::of_numpy(&read) {
                Ok(array) => Bound::new(py, array)?,
                Err(_) => return Ok(None),
            }
        }
    };
    let me = array.get();
    Ok(Some((me.dense(py)?.clone(), me.descr(py).clone())))
}

/// The engine's step for dascore's `dft` of one axis giving the
/// coefficients (`output="FFT"`), zeros padded along that axis alone.
fn dft_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a dft's plan"));
    let Some(axis) = only(plan, "axes")? else {
        return Ok(None);
    };
    if !item("divisor")?.is_none() {
        return Ok(None);
    }
    let widths = item("pad_width")?;
    let pad = match widths.is_none() {
        true => (0, 0),
        false => {
            let widths: Vec<(usize, usize)> = widths.extract()?;
            let elsewhere = (widths.iter().enumerate()).any(|(a, w)| a != axis && *w != (0, 0));
            match widths.get(axis) {
                Some(pad) if !elsewhere => *pad,
                _ => return Ok(None),
            }
        }
    };
    let op = Spectral::Dft {
        pad,
        real: item("real")?.extract()?,
        step: item("step")?.extract()?,
    };
    Ok(Some(Step::Spectral { axis, op }))
}

/// The engine's step for dascore's `idft` of one axis, trimmed along that
/// axis alone (the padding `dft` added).
fn idft_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("an idft's plan"));
    let Some(axis) = only(plan, "axes")? else {
        return Ok(None);
    };
    let sizes: Option<Vec<usize>> = item("sizes")?.extract()?;
    let size = match sizes.as_deref() {
        None => None,
        Some([size]) => Some(*size),
        Some(_) => return Ok(None),
    };
    let indexer = item("indexer")?;
    let keep = match (indexer.is_none(), size) {
        (true, _) => None,
        (false, None) => return Ok(None),
        (false, Some(size)) => {
            let slices: Vec<Bound<'_, PyAny>> = indexer.extract()?;
            let whole = |s: &Bound<'_, PyAny>| -> PyResult<bool> {
                let parts = ["start", "stop", "step"].map(|k| s.getattr(k));
                Ok(parts.into_iter().all(|p| p.is_ok_and(|p| p.is_none())))
            };
            for (a, s) in slices.iter().enumerate() {
                if a != axis && !whole(s)? {
                    return Ok(None);
                }
            }
            let Some(cut) = slices.get(axis) else {
                return Ok(None);
            };
            let (start, stop, stride): (isize, isize, isize) =
                cut.call_method1("indices", (size,))?.extract()?;
            if stride != 1 || start >= stop {
                return Ok(None);
            }
            Some((start as usize, stop as usize))
        }
    };
    let op = Spectral::Idft {
        real: item("real")?.extract()?,
        step: item("step")?.extract()?,
        size,
        keep,
    };
    Ok(Some(Step::Spectral { axis, op }))
}

/// A pass filter's sections as dascore designed them (float32 for float32
/// data), and, run forward and back, scipy's start states (`sosfilt_zi`)
/// and the extension `sosfiltfilt` gives it. None for sections scipy would
/// refuse.
fn sections_of(
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
) -> PyResult<Option<Sections>> {
    let sos = plan.get_item("sos")?.expect("sections in the plan");
    let sos = python!(processor.py(), "numpy", "asarray")?.call1((sos,))?;
    sections_from(&sos, processor.getattr("zerophase")?.is_truthy()?)
}

/// Sections of a numpy array of them, float32 or float64, with scipy's
/// start states and extension where they run forward and back; None for
/// sections scipy would refuse.
fn sections_from(sos: &Bound<'_, PyAny>, zerophase: bool) -> PyResult<Option<Sections>> {
    let py = sos.py();
    let descr = sos.getattr("dtype")?;
    let kind: String = descr.getattr("kind")?.extract()?;
    let size: usize = descr.getattr("itemsize")?.extract()?;
    let single = match (kind.as_str(), size) {
        ("f", 4) => true,
        ("f", 8) => false,
        _ => return Ok(None),
    };
    let rows: Vec<Vec<f64>> = sos.call_method0("tolist")?.extract()?;
    if rows.is_empty() || rows.iter().any(|r| r.len() != 6 || r[3] != 1.0) {
        return Ok(None);
    }
    let coefficients = rows.iter().map(|r| [r[0], r[1], r[2], r[4], r[5]]);
    let (start, edge) = match zerophase {
        true => {
            let zi = python!(py, "scipy.signal", "sosfilt_zi")?.call1((sos,))?;
            let start: Vec<[f64; 2]> = zi.call_method0("tolist")?.extract()?;
            // scipy's taps: two a section and one, less the second-order
            // terms both sides lack
            let lacking = |k: usize| rows.iter().filter(|r| r[k] == 0.0).count();
            let taps = 2 * rows.len() + 1 - lacking(2).min(lacking(5));
            (Some(start), 3 * taps)
        }
        false => (None, 0),
    };
    Ok(Some(Sections {
        coefficients: coefficients.collect(),
        start,
        edge,
        single,
    }))
}

/// The engine's step for an operation run in each window and blended
/// (`Windowed`): one windowed axis, an engine operation along it that keeps
/// every sample, no analysis window and no fill; the tiling and the taper
/// as dascore plans them. None for any other.
fn blend_of(
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
    float: Float,
    shape: &[usize],
) -> PyResult<Option<Step>> {
    let py = processor.py();
    let item = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        Ok(plan.get_item(key)?.expect("a window's plan"))
    };
    let (Some(axis), Some(size), Some(stride), Some(length), Some(1)) = (
        only(plan, "axes")?,
        only(plan, "size")?,
        only(plan, "stride")?,
        only(plan, "length")?,
        only(plan, "factor")?,
    ) else {
        return Ok(None);
    };
    let halo: Vec<(usize, usize)> = item("halo")?.extract()?;
    let tiles = plan.get_item("tiles")?.is_some_and(|t| !t.is_none());
    let fill = processor.getattr("fill")?;
    let plain = halo == [(0, 0)]
        && !tiles
        && processor.getattr("analysis")?.is_none()
        && (fill.is_none() || fill.eq(0)?);
    let operation = processor.getattr("operation")?;
    let Some(op) = plain.then(|| op_for(&operation.get_type())).flatten() else {
        return Ok(None);
    };
    let inner = item("inner")?.cast_into::<PyDict>()?;
    let Some(Step::Along { axis: along, op }) = step_of(op, &operation, &inner, float, shape)?
    else {
        return Ok(None);
    };
    let blends = matches!(
        op,
        Along::Detrend | Along::Demean | Along::Standardize | Along::Normalize(_)
    );
    if along != axis || !blends {
        return Ok(None);
    }
    let count: usize = python!(py, "dascore.utils.tiles", "get_tile_plan")?
        .call1(((length,), (size,), (stride,)))?
        .getattr("grid")?
        .get_item(0)?
        .extract()?;
    let window = py.import("dascore.proc.window")?;
    let tiles = ((0, count),);
    let (extent, inside): (Vec<usize>, Vec<Bound<'_, PyAny>>) = window
        .getattr("_span")?
        .call1((tiles, (size,), (stride,), (length,)))?
        .extract()?;
    let made = window
        .getattr("_Made")?
        .call_method1("of", ((size,), (stride,), (length,), (1,), halo))?;
    let (_, synthesis, landed): (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>) =
        processor.call_method1("_tapers", (made,))?.extract()?;
    let unfilled: Vec<(usize, usize)> = landed.call_method1("unfilled", (tiles,))?.extract()?;
    let before: usize = inside[0].getattr("start")?.extract()?;
    let lead: Vec<usize> = landed.getattr("lead")?.extract()?;
    let weights: Vec<f64> = synthesis.call_method1("tolist", ())?.extract()?;
    if unfilled != [(0, 0)] {
        return Ok(None);
    }
    let tiling = Tiling {
        size,
        stride,
        count,
        before,
        extent: extent[0],
        lead: lead[0],
        weights,
    };
    Ok(Some(Step::Blend { axis, op, tiling }))
}

/// The engine's step for the reductions of windows (`WindowReduce`): a sum
/// or mean of a window at every sample, or of windows read whole across
/// rows, or an extreme, named alone, with no fill. None for any other.
fn windows_of(
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
    ndim: usize,
) -> PyResult<Option<Step>> {
    let function = processor.getattr("function")?;
    let op = match function.extract::<String>().ok().as_deref() {
        Some("mean") => Reduction::Mean,
        Some("sum") => Reduction::Sum,
        Some("max") => Reduction::Max,
        Some("min") => Reduction::Min,
        _ => return Ok(None),
    };
    let args = processor.getattr("function_args")?.len()? > 0;
    let kwargs = processor.getattr("function_kwargs")?.is_truthy()?;
    if args || kwargs || !processor.getattr("fill")?.is_none() {
        return Ok(None);
    }
    let get = |key: &str| -> PyResult<usize> {
        plan.get_item(key)?
            .expect("a window reduction's plan")
            .extract()
    };
    // a stepped sum is numpy's, a few samples a window summed faster than
    // the runs are taken, but along an axis whose windows are read whole
    // across rows, as numpy sums them, where the engine reduces it so only
    let (axis, size, step) = (get("axis")?, get("size")?, get("step")?);
    let stepped = step > 1 && matches!(op, Reduction::Mean | Reduction::Sum);
    if stepped && !(axis + 1 < ndim && whole_rows(op, size, step)) {
        return Ok(None);
    }
    let windows = Windows {
        op,
        size,
        step,
        before: get("before")?,
        first: get("first")?,
        valid: get("valid")?,
        total: get("total")?,
        partial: processor.getattr("ends")?.extract::<String>()? == "partial",
        across: stepped,
    };
    Ok(Some(Step::Windows { axis, windows }))
}

/// An operation the engine computes, dascore's numpy kernel (through the
/// bridge) where it does not.
#[pyclass(frozen, module = "daso3")]
pub struct Kernel {
    op: Op,
    bridge: Py<Bridge>,
}

impl Kernel {
    pub fn new(py: Python<'_>, op: Op, owner: &Bound<'_, PyType>) -> PyResult<Kernel> {
        Ok(Kernel {
            op,
            bridge: Py::new(py, Bridge::of(owner))?,
        })
    }

    /// The step run on an array the engine holds, None where it declines.
    fn computed<'py>(
        &self,
        processor: &Bound<'py, PyAny>,
        data: &Bound<'py, PyAny>,
        plan: &Bound<'py, PyDict>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = data.py();
        let Ok(array) = data.cast::<Array>() else {
            return Ok(None);
        };
        let Some(float) = float_of(array) else {
            return Ok(None);
        };
        let me = array.get();
        // a conversion with nothing to do hands the data back, unread
        if matches!(self.op, Op::Units) && units_of(plan)?.is_some_and(|t| t.is_empty()) {
            return Ok(Some(data.clone()));
        }
        let Some(step) = step_of(self.op, processor, plan, float, me.dims())? else {
            return Ok(None);
        };
        if !step.accepts(me.dims(), float) {
            return Ok(None);
        }
        // the dtype the step makes: the data's, or the one it makes them
        let descr = match step.float_out(float) {
            made if made == float => me.descr(py).clone(),
            made => dtype_of(py, made),
        };
        // pending values chain the step, computing nothing
        if let Some(pending) = me.pending(py) {
            let dims = step.shape(me.dims());
            let chained = Chained {
                step,
                processor: processor.clone().unbind(),
                plan: plan.copy()?.unbind(),
                bridge: self.bridge.clone_ref(py),
            };
            let next = pending.then(py, chained);
            return Ok(Some(
                Bound::new(py, Array::of_pending(next, dims, descr))?.into_any(),
            ));
        }
        // the Sobel gradient's two short correlations lose to scipy's on
        // values made (1.23-1.37 of its time at one thread)
        if !step.eager(float) || matches!(self.op, Op::Sobel) {
            return Ok(None);
        }
        let dense = me.dense(py)?;
        if !py.detach(|| step.changes(dense, float)) {
            return Ok(Some(data.clone()));
        }
        let Some(out) = py.detach(|| step.run(dense, float)) else {
            return Ok(None);
        };
        count::COMPUTED.add(1);
        Ok(Some(
            Bound::new(py, Array::of_dense(out, descr))?.into_any(),
        ))
    }
}

#[pymethods]
impl Kernel {
    #[pyo3(signature = (processor, data, **plan))]
    fn __call__<'py>(
        &self,
        processor: &Bound<'py, PyAny>,
        data: &Bound<'py, PyAny>,
        plan: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = data.py();
        let given = match plan {
            Some(plan) => plan.clone(),
            None => PyDict::new(py),
        };
        if let Some(out) = self.computed(processor, data, &given)? {
            return Ok(out);
        }
        self.bridge.bind(py).get().run(processor, data, plan)
    }

    fn __repr__(&self) -> String {
        format!("<daso3 kernel {:?}>", self.op)
    }
}
