//! The rows a plan plans over: the presented rows, or, where it re-plans
//! a plan's own dimension, that plan's members (`collapse_working_df`),
//! as the core finds them (`assemble::over`), their parent the spool's
//! state; and what the plan reads of their sources here.

use dasrust_core::assemble::frames::{self, Sources};
use dasrust_core::assemble::over::{self, Collapsing};
use pyo3::prelude::*;

use super::reads::Reads;
use super::report::enveloped;
use super::{Source, State};
use crate::errors::{Raised, host};

/// What a plan along a dimension plans over and its members load through.
pub type Over = over::Over<Py<State>>;

/// The rows of a plan, and what it read of their sources.
pub type Frames<'a, 'py> = frames::Frames<Py<State>, Reads<'a, 'py>>;

/// The rows a plan along `name` plans over, but for those a selection
/// emptied: a plan's own members where it re-plans its dimension
/// (`collapse`), else the presented rows.
pub fn over<'a, 'py>(
    py: Python<'py>,
    s: &'a Bound<'py, State>,
    name: &str,
) -> PyResult<Frames<'a, 'py>> {
    let over = match collapse(py, s, name)? {
        Some(c) => c,
        None => presented(py, s, name)?,
    };
    unemptied(py, s, over, name)
}

/// The rows without those a selection emptied, which hold nothing for a
/// plan along `name` to plan, the coordinates it cut on other dimensions
/// stated as they load; no `name`, and the rows are only left out.
pub fn unemptied<'a, 'py>(
    py: Python<'py>,
    s: &'a Bound<'py, State>,
    over: Over,
    name: &str,
) -> PyResult<Frames<'a, 'py>> {
    let s = s.get();
    let mut frames = Frames::new(over, s.residuals(py)?, Reads::new(py, s));
    let told = |n: &str| enveloped(py, s, n).map_err(host);
    frames.unemptied(name, false, told).raised(py)?;
    if !name.is_empty() {
        frames.beside(name).raised(py)?;
    }
    Ok(frames)
}

/// The presented rows a plan plans over, as their view states them.
pub fn presented(py: Python<'_>, s: &Bound<'_, State>, name: &str) -> PyResult<Over> {
    let rel = s.get().framed_rows(py)?;
    let cands = s.get().engine(py, |v| v.ordered())?;
    let (under, parent) = (s.get().residuals(py)?, s.clone().unbind());
    Ok(over::presented((rel, cands), under, name, parent))
}

/// The relation a re-chunk along a plan's own dimension plans over, where
/// it may: the plan's members (`Collapsing::collapsed`).
fn collapse(py: Python<'_>, s: &Bound<'_, State>, name: &str) -> PyResult<Option<Over>> {
    let s = s.get();
    let Source::Plan(planned) = &s.source else {
        return Ok(None);
    };
    let c = Collapsing {
        plan: &planned.plan,
        pieces: planned.windows.is_some(),
        fills: planned.fills(),
        outer: &planned.outer,
        parent: planned.parent.get().residuals(py)?,
        view: s.residuals(py)?,
        log: &s.view.spec.log,
    };
    if !c.eligible(name) {
        return Ok(None);
    }
    let presented = s.engine(py, |v| v.realized())?;
    let before = Reads::new(py, s).cut_before(&presented, name).raised(py)?;
    let found = c.collapsed(name, presented, before.contains(&true));
    Ok(found
        .raised(py)?
        .map(|o| o.through(planned.parent.clone_ref(py))))
}
