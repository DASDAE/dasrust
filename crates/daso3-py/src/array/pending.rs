//! A daso3 array whose values are not made yet: stored windows (a recipe)
//! or values the engine holds, and the engine's steps chained on them.
//! The values are made when they are asked for, the fill and every step in
//! one engine call; a step the engine declines (NaN appeared, say) runs
//! dascore's numpy kernel there, and the chain goes on from what it made.

use daso3_core::kernels::chain;
use daso3_core::kernels::count;
use daso3_core::kernels::dense::Dense;
use daso3_core::kernels::ops::{Float, Step};
use daso3_core::lazy::recipe::Recipe;
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::Array;
use super::bridge::Bridge;
use super::kernels::{dtype_of, float_of};

/// What a chain starts from.
pub enum Origin {
    Recipe(Recipe),
    Held(Dense),
}

impl Origin {
    fn copy(&self) -> Origin {
        match self {
            Origin::Recipe(recipe) => Origin::Recipe(recipe.slice(&[])),
            Origin::Held(dense) => Origin::Held(dense.clone()),
        }
    }
}

/// A step chained, with what runs it in numpy where the engine declines.
pub struct Chained {
    pub step: Step,
    pub processor: Py<PyAny>,
    pub plan: Py<PyDict>,
    pub bridge: Py<Bridge>,
}

/// Values to make: an origin and the steps chained on it.
pub struct Pending {
    pub origin: Origin,
    pub steps: Vec<Chained>,
    /// The float the values are, None for a dtype no step computes.
    pub float: Option<Float>,
}

impl Pending {
    pub fn new(origin: Origin, float: Option<Float>) -> Pending {
        Pending {
            origin,
            steps: vec![],
            float,
        }
    }

    /// The array of a recipe's values, nothing read: pending, with no step.
    pub fn of_recipe(py: Python<'_>, recipe: Recipe) -> PyResult<Array> {
        let descr = crate::convert::dtype_out(py, recipe.dtype())?.cast_into::<PyArrayDescr>()?;
        let dims: Vec<usize> = recipe.shape().iter().map(|&n| n as usize).collect();
        let float = match (descr.kind(), descr.itemsize(), descr.byteorder() != b'>') {
            (b'f', 4, true) => Some(Float::F32),
            (b'f', 8, true) => Some(Float::F64),
            _ => None,
        };
        Ok(Array::of_pending(
            Pending::new(Origin::Recipe(recipe), float),
            dims,
            descr,
        ))
    }

    /// The recipe of values nothing has been chained on or read from yet.
    pub fn unread(&self) -> Option<&Recipe> {
        match (&self.origin, self.steps.is_empty()) {
            (Origin::Recipe(recipe), true) => Some(recipe),
            _ => None,
        }
    }

    /// The values an array holds, as pending values with no step yet.
    pub fn held(array: &Bound<'_, Array>) -> PyResult<Array> {
        let py = array.py();
        let me = array.get();
        let pending = Pending::new(Origin::Held(me.dense(py)?.clone()), float_of(array));
        Ok(Array::of_pending(
            pending,
            me.dims().to_vec(),
            me.descr(py).clone(),
        ))
    }

    /// These values with one more step chained on.
    pub fn then(&self, py: Python<'_>, next: Chained) -> Pending {
        let mut steps: Vec<Chained> = (self.steps.iter())
            .map(|c| Chained {
                step: c.step.clone(),
                processor: c.processor.clone_ref(py),
                plan: c.plan.clone_ref(py),
                bridge: c.bridge.clone_ref(py),
            })
            .collect();
        steps.push(next);
        Pending {
            origin: self.origin.copy(),
            steps,
            float: self.float,
        }
    }

    /// The values: the origin filled and every step run, in one call; a
    /// recipe's leading steps that leave an axis whole run in jobs along
    /// it, each filling and computing its slab.
    pub fn run(&self, py: Python<'_>, descr: &Bound<'_, PyArrayDescr>) -> PyResult<Dense> {
        count::RUNS.add(1);
        let steps: Vec<Step> = self.steps.iter().map(|c| c.step.clone()).collect();
        let (mut at, mut held) = match &self.origin {
            Origin::Recipe(recipe) => {
                count::FILLS.add(1);
                crate::lazy::fill_running(py, recipe, &steps, self.float)?
            }
            Origin::Held(dense) => (0, dense.clone()),
        };
        count::COMPUTED.add(at);
        // the float the steps before `at` made
        let made =
            |at: usize| (self.float).map(|f| steps[..at].iter().fold(f, |f, s| s.float_out(f)));
        while at < steps.len() {
            if let Some(float) = made(at) {
                let rest = &steps[at..];
                let (done, out) = py.detach(|| chain::run(rest, held, float));
                count::COMPUTED.add(done);
                (at, held) = (at + done, out);
            }
            let Some(declined) = self.steps.get(at) else {
                break;
            };
            // numpy's kernel, back in Python, on what the engine made
            count::REENTRIES.add(1);
            let here = match made(at) {
                Some(float) => dtype_of(py, float),
                None => descr.clone(),
            };
            let array = Bound::new(py, Array::of_dense(held, here))?;
            let processor = declined.processor.bind(py);
            let plan = declined.plan.bind(py);
            let out = declined
                .bridge
                .get()
                .run(processor, array.as_any(), Some(plan))?;
            held = out.cast::<Array>()?.get().dense(py)?.clone();
            at += 1;
        }
        Ok(held)
    }
}
