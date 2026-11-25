//! The engine's own kernels for dascore's operations, registered under the
//! daso3 backend in place of their bridges: the plan dascore derived read
//! into a step, computed with the interpreter released, or chained onto
//! pending values. Data a kernel does not compute (NaN, another dtype, a
//! reversed axis) go to the bridge.

use daso3_core::kernels::count;
use daso3_core::kernels::filter::Sections;
use daso3_core::kernels::ops::{Along, Float, Norm, Reduction, Step};
use daso3_core::kernels::spectral::Spectral;
use daso3_core::kernels::windows::{Tiling, Windows};
use numpy::PyArrayDescrMethods;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};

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
}

/// The operations the engine computes, by the dascore class they run for.
pub const OPS: [(&str, &str, Op); 16] = [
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
    ("dascore.transform.hilbert", "Hilbert", Op::Hilbert),
    ("dascore.transform.hilbert", "Envelope", Op::Envelope),
];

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
    let descr = array.get().descr(array.py());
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

/// The step an operation's plan makes, or None where the plan is one the
/// engine does not compute.
pub fn step_of(
    op: Op,
    processor: &Bound<'_, PyAny>,
    plan: &Bound<'_, PyDict>,
) -> PyResult<Option<Step>> {
    let axis = || -> PyResult<usize> {
        let found = plan.get_item("axis")?.expect("an axis in the plan");
        found.extract()
    };
    let along =
        |op: Along| -> PyResult<Option<Step>> { Ok(Some(Step::Along { axis: axis()?, op })) };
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
        Op::Blend => blend_of(processor, plan),
        Op::Windows => windows_of(processor, plan),
        Op::Hilbert | Op::Envelope => {
            let op = match op {
                Op::Hilbert => Spectral::Hilbert,
                _ => Spectral::Envelope,
            };
            Ok(Some(Step::Spectral { axis: axis()?, op }))
        }
        Op::Dft => dft_of(plan),
        Op::Idft => idft_of(plan),
    }
}

/// The one axis a transform's plan names, None for several.
fn one_axis(plan: &Bound<'_, PyDict>) -> PyResult<Option<usize>> {
    let axes: Vec<usize> = plan
        .get_item("axes")?
        .expect("axes in the plan")
        .extract()?;
    Ok((axes.len() == 1).then(|| axes[0]))
}

/// The engine's step for dascore's `dft` of one axis giving the
/// coefficients (`output="FFT"`), zeros padded along that axis alone.
fn dft_of(plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let item = |key: &str| plan.get_item(key).map(|v| v.expect("a dft's plan"));
    let Some(axis) = one_axis(plan)? else {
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
    let Some(axis) = one_axis(plan)? else {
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
    let py = processor.py();
    let sos = plan.get_item("sos")?.expect("sections in the plan");
    let sos = python!(py, "numpy", "asarray")?.call1((sos,))?;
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
    let (start, edge) = match processor.getattr("zerophase")?.is_truthy()? {
        true => {
            let zi = python!(py, "scipy.signal", "sosfilt_zi")?.call1((&sos,))?;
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
fn blend_of(processor: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
    let py = processor.py();
    let item = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        Ok(plan.get_item(key)?.expect("a window's plan"))
    };
    let one = |key: &str| -> PyResult<Option<usize>> {
        let values: Vec<usize> = item(key)?.extract()?;
        Ok((values.len() == 1).then(|| values[0]))
    };
    let (Some(axis), Some(size), Some(stride), Some(length), Some(1)) = (
        one("axes")?,
        one("size")?,
        one("stride")?,
        one("length")?,
        one("factor")?,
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
    let Some(Step::Along { axis: along, op }) = step_of(op, &operation, &inner)? else {
        return Ok(None);
    };
    if along != axis {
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
/// or mean of a window at every sample, or an extreme, named alone, with no
/// fill. None for any other.
fn windows_of(processor: &Bound<'_, PyAny>, plan: &Bound<'_, PyDict>) -> PyResult<Option<Step>> {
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
    // a stepped sum is numpy's: a few samples a window, it sums them faster
    // than the runs are taken
    let step = get("step")?;
    if step > 1 && matches!(op, Reduction::Mean | Reduction::Sum) {
        return Ok(None);
    }
    let windows = Windows {
        op,
        size: get("size")?,
        step,
        before: get("before")?,
        first: get("first")?,
        valid: get("valid")?,
        total: get("total")?,
        partial: processor.getattr("ends")?.extract::<String>()? == "partial",
    };
    Ok(Some(Step::Windows {
        axis: get("axis")?,
        windows,
    }))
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
        let Some(step) = step_of(self.op, processor, plan)? else {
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
        let dense = me.dense(py)?;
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
