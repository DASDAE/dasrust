//! What selections by label say of the rows (dascore's `_text_labels`). A
//! row states the ends of a text coordinate, so one of a single label is
//! kept or left out as it is. Any other is cut as its patch loads: until
//! then the row keeps the range of the dimension, which bounds what is left
//! of it, and states nothing else of what lies along it.

use std::collections::BTreeMap;

use arrow_array::BooleanArray;

use super::{Sel, Selection};
use crate::error::{Error, Kind, Result};
use crate::relation::{Relation, text_at};
use crate::values::text::py_repr;

/// The rows that selections by label may cut, by the dimensions they cut:
/// those holding a selected coordinate whose ends are not one label.
pub fn cuts<'a>(rel: &'a Relation, log: &[Selection]) -> BTreeMap<&'a str, Vec<usize>> {
    let mut out: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let selected = log.iter().flat_map(|s| &s.coords);
    for (name, _) in selected.filter(|(_, sel)| matches!(sel, Sel::Labels)) {
        for col in rel.coords.iter().filter(|c| c.name == *name) {
            let one = |i: usize| col.lo.text(i).is_some() && col.lo.text(i) == col.hi.text(i);
            for i in (0..rel.len()).filter(|&i| col.held(i) && !one(i)) {
                out.entry(text_at(&col.dims, i)).or_default().push(i);
            }
        }
    }
    out
}

/// Whether two lists of dimensions, comma joined, share one.
fn meet(a: &str, b: &str) -> bool {
    a.split(',').any(|x| b.split(',').any(|y| x == y))
}

/// Refuse a selection that counts samples only loading can tell: one by
/// samples or relative along a dimension labels selected before may cut.
pub fn countable(rel: &Relation, log: &[Selection]) -> Result<()> {
    for (at, counted) in log.iter().enumerate() {
        if !(counted.samples || counted.relative) {
            continue;
        }
        let cuts = cuts(rel, &log[..at]);
        for (name, _) in &counted.coords {
            let along = |(dims, rows): (&&str, &Vec<usize>)| {
                let on = |i: usize| {
                    let mut held = rel.coords.iter().filter(|c| c.name == *name && c.held(i));
                    held.any(|c| meet(text_at(&c.dims, i), dims))
                };
                rows.iter().any(|&i| on(i))
            };
            if cuts.iter().any(along) {
                let message = format!(
                    "Cannot select {} with samples=True or relative=True after a selection by \
                     label which may cut the same dimension. Select by label last, or call \
                     Spool.load_coords between the two.",
                    py_repr(name)
                );
                return Err(Error::text(Kind::InvalidSpoolQuery, message));
            }
        }
    }
    Ok(())
}

/// State what labels may cut as unknown, but for the range of a dimension.
pub fn state(rel: &mut Relation, log: &[Selection]) {
    let cuts: Vec<(String, Vec<usize>)> = (cuts(rel, log).into_iter())
        .map(|(dims, rows)| (dims.to_string(), rows))
        .collect();
    for (dims, rows) in cuts {
        let marked = |flags: &BooleanArray| {
            let mut out: Vec<bool> = flags.values().iter().collect();
            rows.iter().for_each(|&i| out[i] = true);
            BooleanArray::from(out)
        };
        rel.rows.modified = marked(&rel.rows.modified);
        rel.rows.forgot = marked(&rel.rows.forgot);
        for c in 0..rel.coords.len() {
            let col = &rel.coords[c];
            let on = |&i: &usize| col.held(i) && meet(text_at(&col.dims, i), &dims);
            let there: Vec<usize> = rows.iter().copied().filter(on).collect();
            match dims.split(',').any(|x| x == &*col.name) {
                true => rel.unspace(c, &there),
                false => rel.forget(c, &there),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::tests::{after, chosen, ends, grid, nums, row, samples};
    use super::*;
    use crate::coords::Coord;
    use crate::coords::string::StringCoord;
    use crate::values::{DType, Store};

    /// Labels of one letter each.
    fn text(labels: &str) -> Coord {
        let bytes = labels.chars().flat_map(|c| (c as u32).to_le_bytes());
        let store = Store::new(DType::Str(1), false, vec![labels.len()], bytes.collect());
        Coord::Text(Arc::new(StringCoord::new(Arc::new(store)).unwrap()))
    }

    /// A patch along `x`: text of one label and of several, and numbers.
    fn patch() -> Relation {
        row(vec![
            ("x", grid(0.0, 0.5, 4)),
            ("net", text("aaaa")),
            ("station", text("aabc")),
            ("y", grid(9.0, -1.0, 4)),
        ])
    }

    fn step(rel: &Relation, name: &str) -> bool {
        rel.coords_named(name).next().unwrap().step.get(0).is_some()
    }

    #[test]
    fn a_patch_of_one_label_is_left_as_it_is() {
        let out = after(&patch(), &[chosen("net", Sel::Labels)]);
        assert!(!out.rows.modified.value(0) && step(&out, "x"));
        assert_eq!(ends(&out, "y"), nums(6.0, 9.0));
    }

    #[test]
    fn labels_that_may_cut_leave_the_range_of_the_dimension() {
        let out = after(&patch(), &[chosen("station", Sel::Labels)]);
        assert!(out.rows.modified.value(0) && out.rows.forgot.value(0));
        assert_eq!(ends(&out, "x"), nums(0.0, 1.5));
        assert!(!step(&out, "x"));
        for rider in ["net", "station", "y"] {
            assert!(out.unknown(rider)[0], "{rider}");
        }
    }

    #[test]
    fn samples_are_counted_before_labels_may_cut_them() {
        let rel = patch();
        let by = |name| chosen(name, Sel::Labels);
        let first = || samples("y", None, Some(2));
        assert!(countable(&rel, &[first(), by("station")]).is_ok());
        assert!(countable(&rel, &[by("net"), first()]).is_ok());
        let refused = countable(&rel, &[by("station"), first()]).unwrap_err();
        assert_eq!(refused.kind, Kind::InvalidSpoolQuery);
    }
}
