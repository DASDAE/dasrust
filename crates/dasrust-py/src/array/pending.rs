//! A dasrust array whose values are not made yet: stored windows (a recipe)
//! or values the engine holds, and the engine's steps chained on them.
//! The values are made when they are asked for, the fill and every step in
//! one engine call; a step the engine declines (NaN appeared, say) runs
//! dascore's numpy kernel there, and the chain goes on from what it made.

use dasrust_core::kernels::chain;
use dasrust_core::kernels::count;
use dasrust_core::kernels::dense::Dense;
use dasrust_core::kernels::ops::Step;
use dasrust_core::lazy::recipe::Recipe;
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::bridge::Bridge;
use super::kernels::float_in;
use super::{Array, unwrapped};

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
    /// The dtype of the values it is chained on: a float, or whole numbers,
    /// of which numpy's kernel makes floats.
    pub from: Py<PyArrayDescr>,
    pub processor: Py<PyAny>,
    pub plan: Py<PyDict>,
    pub bridge: Py<Bridge>,
}

/// Values to make: an origin and the steps chained on it.
pub struct Pending {
    pub origin: Origin,
    pub steps: Vec<Chained>,
}

impl Pending {
    fn new(origin: Origin) -> Pending {
        let steps = vec![];
        Pending { origin, steps }
    }

    /// The array of a recipe's values, nothing read: pending, with no step.
    pub fn of_recipe(py: Python<'_>, recipe: Recipe) -> PyResult<Array> {
        let descr = crate::convert::dtype_out(py, recipe.dtype())?.cast_into::<PyArrayDescr>()?;
        let dims: Vec<usize> = recipe.shape().iter().map(|&n| n as usize).collect();
        Ok(Array::of_pending(
            Pending::new(Origin::Recipe(recipe)),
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
        let pending = Pending::new(Origin::Held(me.dense(py)?.clone()));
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
                from: c.from.clone_ref(py),
                processor: c.processor.clone_ref(py),
                plan: c.plan.clone_ref(py),
                bridge: c.bridge.clone_ref(py),
            })
            .collect();
        steps.push(next);
        Pending {
            origin: self.origin.copy(),
            steps,
        }
    }

    /// The values: the origin filled and every step run, in one call; a
    /// recipe's leading steps that leave an axis whole run in jobs along
    /// it, each filling and computing its slab. `descr` is the dtype stated
    /// of them.
    pub fn run(&self, py: Python<'_>, descr: &Bound<'_, PyArrayDescr>) -> PyResult<Dense> {
        count::RUNS.add(1);
        let steps: Vec<Step> = self.steps.iter().map(|c| c.step.clone()).collect();
        let (mut at, mut held) = match &self.origin {
            Origin::Recipe(recipe) => {
                count::FILLS.add(1);
                let first = self.steps.first();
                let float = first.and_then(|c| float_in(c.from.bind(py)));
                crate::lazy::fill_running(py, recipe, &steps, float)?
            }
            Origin::Held(dense) => (0, dense.clone()),
        };
        count::COMPUTED.add(at);
        while let Some(next) = self.steps.get(at) {
            if let Some(float) = float_in(next.from.bind(py)) {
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
            let from = declined.from.bind(py).clone();
            let array = Bound::new(py, Array::of_dense(held, from))?;
            let processor = declined.processor.bind(py);
            let plan = declined.plan.bind(py);
            let out = declined
                .bridge
                .get()
                .run(processor, array.as_any(), Some(plan))?;
            at += 1;
            // a kernel registered in place of dascore's may make another dtype
            let stated = self.steps.get(at).map_or(descr, |c| c.from.bind(py));
            let out = out.cast_into::<Array>()?;
            held = match out.get().descr(py).is_equiv_to(stated) {
                true => out.get().dense(py)?.clone(),
                false => {
                    let cast = unwrapped(&out)?.call_method1("astype", (stated,))?;
                    Array::of_numpy(&cast)?.dense(py)?.clone()
                }
            };
        }
        Ok(held)
    }
}
