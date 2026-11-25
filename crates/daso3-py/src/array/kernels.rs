//! The engine's own kernels for dascore's operations, registered under the
//! daso3 backend in place of their bridges: the plan dascore derived read
//! into a step, computed with the interpreter released, or chained onto
//! pending values. Data a kernel does not compute (NaN, another dtype, a
//! reversed axis) go to the bridge.

use daso3_core::kernels::count;
use daso3_core::kernels::ops::{Along, Float, Norm, Reduction, Step};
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
    Reduce(Reduction),
}

/// The operations the engine computes, by the dascore class they run for.
pub const OPS: [(&str, &str, Op); 9] = [
    ("dascore.proc.detrend", "Detrend", Op::Detrend),
    ("dascore.proc.basic", "Demean", Op::Demean),
    ("dascore.proc.basic", "Standardize", Op::Standardize),
    ("dascore.proc.basic", "Normalize", Op::Normalize),
    (
        "dascore.proc.aggregate",
        "Mean",
        Op::Reduce(Reduction::Mean),
    ),
    ("dascore.proc.aggregate", "Sum", Op::Reduce(Reduction::Sum)),
    ("dascore.proc.aggregate", "Max", Op::Reduce(Reduction::Max)),
    ("dascore.proc.aggregate", "Min", Op::Reduce(Reduction::Min)),
    ("dascore.proc.aggregate", "Std", Op::Reduce(Reduction::Std)),
];

/// The float a daso3 array holds natively, if it is one the engine computes.
pub fn float_of(array: &Bound<'_, Array>) -> Option<Float> {
    let descr = array.get().descr(array.py());
    match (descr.kind(), descr.itemsize(), descr.byteorder() != b'>') {
        (b'f', 4, true) => Some(Float::F32),
        (b'f', 8, true) => Some(Float::F64),
        _ => None,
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
        Op::Reduce(op) => {
            let steps = plan.get_item("steps")?.expect("steps in the plan");
            let axes: Vec<(usize, bool)> = steps.extract()?;
            Ok(Some(Step::Reduce { op, axes }))
        }
    }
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
            let descr = me.descr(py).clone();
            return Ok(Some(
                Bound::new(py, Array::of_pending(next, dims, descr))?.into_any(),
            ));
        }
        let dense = me.dense(py)?;
        let Some(out) = py.detach(|| step.run(dense, float)) else {
            return Ok(None);
        };
        count::COMPUTED.add(1);
        let descr = array.get().descr(py).clone();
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
