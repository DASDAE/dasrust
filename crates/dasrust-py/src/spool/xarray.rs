//! What converting a spool to xarray refuses, as dascore's
//! `spool_to_xarray` does: before it reads anything, pending enrichment,
//! whose attrs the tree would leave out, and selections the arrays cannot
//! be sized after; then each output of labels without a step.

use std::collections::HashSet;

use dasrust_core::index::update::same_decode;
use dasrust_core::relation::CoordCol;
use dasrust_core::values::text::py_list;
use pyo3::prelude::*;

use super::chunk::Planned;
use super::indexed::changed;
use super::{Source, state};
use crate::errors::{Raised, dascore};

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
    for sel in s.get().residuals(py)?.log() {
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
/// step for: none can size it. `low` and `high` are the row's ends. A file
/// the index settles is refused unread, without the warnings of its read.
#[pyfunction]
pub fn sized_output<'py>(
    chunked: &Bound<'py, PyAny>,
    i: usize,
    dims: HashSet<String>,
    low: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if !file_of_no_step(chunked, i, &dims)? {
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

/// Whether row `i` is one whole file of a directory, no selection on it,
/// with one run of labels of no step in the index on one of `dims`. Of any
/// other row, joined or selected or of several spools, the index does not
/// say what its patch holds; nor of a file changed since, or one another
/// spool of the directory scanned under a snap which is not this one's.
fn file_of_no_step(chunked: &Bound<'_, PyAny>, i: usize, dims: &HashSet<String>) -> PyResult<bool> {
    let (py, s) = (chunked.py(), state(chunked)?);
    let Source::Plan(planned) = &s.get().source else {
        return Ok(false);
    };
    let outputs = s.get().engine(py, |v| v.realized())?;
    let output = (outputs.rows.patch_row.value(i) - 1) as usize;
    holds_file_of_no_step(py, planned, output, dims)
}

/// `file_of_no_step` of output `output` of a plan, or of the one output of
/// the plan below that it holds.
fn holds_file_of_no_step(
    py: Python<'_>,
    planned: &Planned,
    output: usize,
    dims: &HashSet<String>,
) -> PyResult<bool> {
    let parent = planned.parent.get();
    let (rows, members) = (&planned.plan.rows, &planned.plan.members[output]);
    let whole = parent.residuals(py)?.is_empty() && planned.outer.is_empty();
    let [member] = &members[..] else {
        return Ok(false);
    };
    if !whole || member.modified || planned.windows.is_some() || planned.fills() {
        return Ok(false);
    }
    let dir = match &parent.source {
        Source::Directory(dir) => dir,
        Source::Plan(below) => {
            let output = (rows.rows.patch_row.value(member.row) - 1) as usize;
            return holds_file_of_no_step(py, below, output, dims);
        }
        _ => return Ok(false),
    };
    // a name may ride another dimension in this file
    let of_no_step = |c: &CoordCol| {
        c.held(member.row)
            && c.dims.value(member.row) == &*c.name
            && rows.defs.get(c.def.value(member.row)).one_run_of_no_step()
    };
    let stated = |name: &String| rows.coords_named(name).any(of_no_step);
    if !dims.iter().any(stated) {
        return Ok(false);
    }
    Ok(same_decode(dir, &dir.metadata().raised(py)?) && !changed(py, planned, output)?)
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
