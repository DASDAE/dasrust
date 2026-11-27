//! What converting a spool to xarray refuses before it reads anything, as
//! dascore's `spool_to_xarray` does: pending enrichment, whose attrs the
//! tree would leave out, and selections the arrays cannot be sized after.

use std::collections::HashSet;

use daso3_core::values::text::py_list;
use pyo3::prelude::*;

use super::state;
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
    for residual in state(spool)?.get().residuals.bind(py) {
        let (selected, samples, relative): (Bound<'_, PyAny>, bool, bool) = residual.extract()?;
        let names: HashSet<String> = selected
            .try_iter()?
            .map(|x| x?.extract())
            .collect::<PyResult<_>>()?;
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
