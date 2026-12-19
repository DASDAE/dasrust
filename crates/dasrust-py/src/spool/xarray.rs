//! What converting a spool to xarray refuses before it reads anything, as
//! dascore's `spool_to_xarray` does: pending enrichment, whose attrs the
//! tree would leave out, selections the arrays cannot be sized after, and
//! labels the index states no step for.

use std::collections::HashSet;

use dasrust_core::relation::defs::Def;
use dasrust_core::values::text::py_list;
use pyo3::prelude::*;

use super::{Source, state};
use crate::errors::dascore;

/// Refuse a spool with pending enrichment, or with a selection other than
/// by samples on `dims`, the dimensions its rows name.
#[pyfunction]
pub fn refuse_pending(spool: &Bound<'_, PyAny>, dims: HashSet<String>) -> PyResult<()> {
    let py = spool.py();
    if spool.getattr("_enrich_kwargs")?.is_truthy()? {
        let msg = "Cannot convert a spool with pending inventory enrichment: the tree would \
                   omit the enriched attributes. Convert the spool before enriching it.";
        return Err(dascore(py, "PatchConversionError", msg));
    }
    let s = state(spool)?;
    for sel in s.get().residuals.log() {
        let (samples, relative) = (sel.samples, sel.relative);
        let names: HashSet<String> = sel.coords.iter().map(|(n, _)| n.to_string()).collect();
        if names.is_empty() || (samples && names.is_subset(&dims)) {
            continue;
        }
        let kind = match (samples, relative) {
            (true, _) => "sample selections on associated coordinates",
            (false, true) => "relative selections",
            (false, false) => "value selections",
        };
        let mut names: Vec<String> = names.into_iter().collect();
        names.sort();
        let msg = format!(
            "Cannot convert a spool with pending {kind} (on {}): such bounds are candidacy, \
             not sample positions, so the lazy arrays cannot be sized. Convert first and \
             select on the tree, or select dimensions with samples=True.",
            py_list(&names)
        );
        return Err(dascore(py, "PatchConversionError", msg));
    }
    Ok(())
}

/// Row `i` of a chunk along a dimension as a patch, refused where it holds
/// labels of no step on one of `dims`, the dimensions some row states no
/// step for: none can size it. `low` and `high` are the row's ends. The
/// index is asked first, as building the patch reads its file, with the
/// warnings the read gives.
#[pyfunction]
pub fn sized_output<'py>(
    chunked: &Bound<'py, PyAny>,
    i: usize,
    dims: HashSet<String>,
    low: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if !states_no_step(chunked, i, &dims)? {
        let patch = chunked.get_item(i)?;
        if !holds_no_step(&patch, &dims)? {
            return Ok(patch);
        }
    }
    let msg = format!(
        "Cannot size a lazy array: a patch spanning {low} to {high} records no sampling step \
         for one of its dimensions, or no dtype, in the spool index; an index made before \
         dtypes were recorded needs spool.update()."
    );
    Err(dascore(chunked.py(), "PatchConversionError", &msg))
}

/// Whether the index states that row `i` holds labels of no step on one of
/// `dims`. Only members no selection is pending on are judged: a whole one
/// alone in its row on the plan's dimension, and on another, which a plan
/// leaves as it is, members of one definition.
fn states_no_step(chunked: &Bound<'_, PyAny>, i: usize, dims: &HashSet<String>) -> PyResult<bool> {
    let s = state(chunked)?;
    let Source::Plan(planned) = &s.get().source else {
        return Ok(false);
    };
    let windowed = planned.windows.as_ref().is_some_and(|w| !w.is_empty());
    if windowed || !planned.outer.is_empty() || !planned.parent.get().residuals.is_empty() {
        return Ok(false);
    }
    let outputs = s.get().engine(chunked.py(), |v| v.realized())?;
    let output = (outputs.rows.patch_row.value(i) - 1) as usize;
    let (plan, rows) = (&planned.plan, &planned.plan.rows);
    let members = &plan.members[output];
    let whole = members.len() == 1 && !members[0].modified;
    Ok(dims.iter().any(|name| {
        let def = |row: usize| {
            let held = rows.coords_named(name).find(|c| c.held(row))?;
            Some(rows.defs.get(held.def.value(row)))
        };
        let Some(first) = members.first().and_then(|m| def(m.row)) else {
            return false;
        };
        (whole || *name != plan.dim)
            && one_run_of_no_step(first)
            && members[1..]
                .iter()
                .all(|m| def(m.row).is_some_and(|d| d.key == first.key))
    }))
}

/// Whether a definition is of one run of labels, neither a grid's nor one
/// label repeated.
fn one_run_of_no_step(def: &Def) -> bool {
    let grid = def.step.is_some() || def.terms.is_some() || def.float.is_some();
    !grid && def.min != def.max && def.run_count.unwrap_or(1) == 1
}

/// Whether a patch holds one run of labels of no step on one of `dims`.
fn holds_no_step(patch: &Bound<'_, PyAny>, dims: &HashSet<String>) -> PyResult<bool> {
    for name in patch.getattr("dims")?.extract::<Vec<String>>()? {
        if dims.contains(&name) {
            let coord = patch.call_method1("get_coord", (name,))?;
            // text has no runs to count
            let runs = coord.getattr_opt("runs_count")?;
            let one = runs.map_or(Ok(1), |n| n.extract::<usize>())? == 1;
            if one && coord.getattr("step")?.is_none() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
