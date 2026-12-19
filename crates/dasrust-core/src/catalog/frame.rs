//! Which attrs dascore's contents frame leaves out: an attr named as one
//! of the frame's columns, a base column or a coordinate's units or
//! envelope, which the column takes (`_apply_attr_columns`). A merge plans
//! with the rows as the frame holds them, so it never compares such an
//! attr, which the members' attrs then decide as they combine.

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow_array::Array;

use crate::catalog::view::Meta;
use crate::relation::Relation;

/// The columns every frame has, before its coordinates'.
pub const BASE_COLUMNS: [&str; 13] = [
    "source_path",
    "source_format",
    "source_version",
    "source_patch_key",
    "dims",
    "dtype",
    "data_size",
    "time_min",
    "time_max",
    "time_step",
    "distance_min",
    "distance_max",
    "distance_step",
];

/// Whether a coordinate dtype has an envelope a query can meet.
pub fn stateable(dtype: &str) -> bool {
    let d = dtype.trim_start_matches(['<', '>', '|', '=']);
    !(d.is_empty() || d.starts_with("bool") || d == "?" || d == "b1")
}

/// The coordinate names the candidates hold, sorted, and whether the
/// index states each one's envelope (a dtype it states).
pub fn coordinate_names(cands: &Relation) -> Vec<(Arc<str>, bool)> {
    let nc = cands.len();
    let names: BTreeSet<Arc<str>> = (cands.coords.iter())
        .filter(|c| (0..nc).any(|i| c.held(i)))
        .map(|c| c.name.clone())
        .collect();
    names
        .into_iter()
        .map(|name| {
            let stateable = cands.coords_named(&name).any(|c| {
                (0..nc).any(|i| c.held(i) && c.dtype.is_valid(i) && stateable(c.dtype.value(i)))
            });
            (name, stateable)
        })
        .collect()
}

/// The attr names the rows hold, in order.
pub fn attr_names(rel: &Relation) -> Vec<Arc<str>> {
    let mut out: Vec<Arc<str>> = vec![];
    for a in &rel.attrs {
        if !out.contains(&a.name) {
            out.push(a.name.clone());
        }
    }
    out
}

/// The attrs the presented frame leaves out, each named as one of its
/// columns or as a coordinate's units, in the rows' order.
pub fn collisions(rel: &Relation, cands: &Relation) -> Vec<String> {
    left_out(attr_names(rel), &coordinate_names(cands))
}

/// Whether the frame of some candidates of a base could leave an attr out:
/// some attr of the base is named as a column of one of its coordinates.
pub fn may_leave_out(meta: &Meta) -> bool {
    let names: Vec<(Arc<str>, bool)> = meta.coords.iter().map(|c| (c.name.clone(), true)).collect();
    let attrs = meta.attrs.iter().map(|a| a.name.clone()).collect();
    !left_out(attrs, &names).is_empty()
}

/// The rows as the frame of `cands` holds them: the attrs it leaves out
/// dropped.
pub fn framed(rel: &Relation, cands: &Relation) -> Option<Relation> {
    let collided = collisions(rel, cands);
    if collided.is_empty() {
        return None;
    }
    let mut out = rel.clone();
    out.attrs
        .retain(|a| !collided.iter().any(|c| **c == *a.name));
    Some(out)
}

/// The attrs a frame of coordinates `names` (each with whether the index
/// states its envelope) leaves out.
fn left_out(attrs: Vec<Arc<str>>, names: &[(Arc<str>, bool)]) -> Vec<String> {
    // only a coordinate the index states an envelope for has columns
    let column = |attr: &str| {
        BASE_COLUMNS.contains(&attr)
            || (names.iter().filter(|(_, stateable)| *stateable)).any(|(name, _)| {
                let envelope = !matches!(&**name, "time" | "distance");
                attr.strip_suffix("_units") == Some(&**name)
                    || (envelope
                        && (["_min", "_max", "_step"].iter())
                            .any(|end| attr.strip_suffix(end) == Some(&**name)))
            })
    };
    (attrs.into_iter())
        .filter(|a| column(a))
        .map(|a| a.to_string())
        .collect()
}
