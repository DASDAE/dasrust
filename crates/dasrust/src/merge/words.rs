//! What the planner refuses in this API's words, where it speaks of an
//! argument of dascore's `chunk`: what is wrong with the merge, and what to
//! do in this API.

use dasrust_core::coords::intervals::OVERLAP;
use dasrust_core::error::Error;
use dasrust_core::plan::along::LACKING;
use dasrust_core::plan::cells::{Key, values};
use dasrust_core::plan::chunk::{TOO_SHORT, UNALIGNED};
use dasrust_core::plan::framing::present;
use dasrust_core::plan::police::CONFLICT;
use dasrust_core::relation::Relation;
use dasrust_core::values::text::py_repr;

/// The refusal of a plan of these rows, reworded where it names what only
/// Python has.
pub(super) fn own(error: Error, rel: &Relation) -> Error {
    let said: Vec<String> = error.args.iter().map(|arg| arg.text(false)).collect();
    let said: Vec<&str> = said.iter().map(String::as_str).collect();
    let words = match (error.template.as_str(), &said[..]) {
        (CONFLICT, [_, "data_units"]) => format!(
            "Cannot merge patches whose data are in different units: {}. Give them one unit, or \
             group by data_units to merge those of each apart.",
            units(rel).join(", ")
        ),
        (CONFLICT, [_, name]) => format!(
            "Cannot merge patches that hold conflicting values of {}. Merge under the conflict \
             policy \"drop\" or \"keep_first\" to allow them.",
            py_repr(name)
        ),
        (LACKING, [count, _, dim, ..]) => format!(
            "Cannot merge along {dim} patches that lack this dimension ({count} of them). Set \
             on_missing_dim to \"drop\" to leave them out."
        ),
        (OVERLAP, _) => "The overlap of windows must be less than their length.".to_string(),
        (TOO_SHORT, [dim, _, length, unit]) => format!(
            "No stretch of patches along {dim} is as long as a window of {length}{unit}. {INSTEAD}"
        ),
        (UNALIGNED, [dim, length, unit]) => format!(
            "No stretch of patches along {dim} holds a whole window of {length}{unit} that \
             starts at a multiple of the windows' distance (align). {INSTEAD}"
        ),
        _ => return error,
    };
    Error::text(error.kind, words)
}

/// What to ask for where no stretch fills a window.
const INSTEAD: &str = "Use a shorter length, a larger tolerance to join stretches across their \
    gaps, or keep_partial to keep parts of windows.";

/// The units of these rows' data, each once.
fn units(rel: &Relation) -> Vec<String> {
    let held = values(rel, "data_units", false);
    let mut out: Vec<String> = vec![];
    for i in present(rel) {
        let shown = match &held[i] {
            Key::Str(units) => py_repr(units),
            _ => "none".to_string(),
        };
        if !out.contains(&shown) {
            out.push(shown);
        }
    }
    out
}
