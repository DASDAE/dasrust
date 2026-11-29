//! The rows a plan plans over: the presented rows, or, where it re-plans
//! a plan's own dimension, that plan's members (`collapse_working_df`),
//! as the core finds them (`assemble::over`), their parent the spool's
//! state; and the rows a selection emptied, judged by labels read here.

use daso3_core::assemble::over::{self, Collapsing};
use pyo3::prelude::*;

use super::reads::Reads;
use super::report::enveloped;
use super::{Source, State};
use crate::errors::to_py;

/// What a plan along a dimension plans over and its members load through.
pub type Over = over::Over<Py<State>>;

/// The rows a plan along `name` plans over: a plan's own members where
/// it re-plans its dimension (`collapse`), else the presented rows; and
/// what it read from their sources to tell.
pub fn over(py: Python<'_>, s: &Bound<'_, State>, name: &str) -> PyResult<(Over, Reads)> {
    let over = match collapse(py, s.get(), name)? {
        Some(c) => c,
        None => presented(py, s, name)?,
    };
    unemptied(py, s, over)
}

/// The rows without those a selection emptied, which hold nothing to plan.
pub fn unemptied(py: Python<'_>, s: &Bound<'_, State>, over: Over) -> PyResult<(Over, Reads)> {
    let (mut selected, mut known) = (vec![], vec![]);
    for n in s.get().residuals.names() {
        if !selected.contains(&n) {
            if enveloped(py, s.get(), n)? {
                known.push(n);
            }
            selected.push(n);
        }
    }
    let mut keep = daso3_core::plan::emptied::kept(&over.rel, &known);
    // one stating no step on a selected coordinate is judged by its labels
    let mut reads = Reads::default();
    for (i, n) in daso3_core::plan::emptied::stepless(&over.rel, &selected) {
        let (from, at) = over.read_at(&[i]);
        if let (true, Some(&(_, k))) = (keep[i], at.first())
            && let Some(c) = reads.coord(py, s.get(), from, k, n)?
            && c.length().map_err(|e| to_py(py, e, None))? == 0
        {
            keep[i] = false;
        }
    }
    Ok((over.keeping(&keep), reads))
}

/// The presented rows a plan plans over, as their view states them.
pub fn presented(py: Python<'_>, s: &Bound<'_, State>, name: &str) -> PyResult<Over> {
    let rel = s.get().framed_rows(py)?;
    let cands = s.get().engine(py, |v| v.ordered())?;
    let enveloped = enveloped(py, s.get(), name)?;
    let parent = s.clone().unbind();
    Ok(over::presented(
        (rel, cands),
        &s.get().residuals,
        (name, enveloped),
        parent,
    ))
}

/// The relation a re-chunk along a plan's own dimension plans over, where
/// it may: the plan's members (`Collapsing::collapsed`).
fn collapse(py: Python<'_>, s: &State, name: &str) -> PyResult<Option<Over>> {
    let Source::Plan(planned) = &s.source else {
        return Ok(None);
    };
    let c = Collapsing {
        plan: &planned.plan,
        pieces: planned.windows.is_some(),
        fills: planned.fills(),
        outer: &planned.outer,
        parent: &planned.parent.get().residuals,
        view: &s.residuals,
        log: &s.view.spec.log,
    };
    if !c.eligible(name) {
        return Ok(None);
    }
    let presented = s.engine(py, |v| v.realized())?;
    let found = c
        .collapsed(name, presented)
        .map_err(|e| to_py(py, e, None))?;
    Ok(found.map(|o| o.through(planned.parent.clone_ref(py))))
}
