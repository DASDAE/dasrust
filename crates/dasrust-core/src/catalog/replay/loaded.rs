//! What stating coordinates as they load must read (`Spool.load_coords`): the
//! coordinates asked for, where a row holds them unknown, and what a cut of
//! the dimensions they lie on left there, which the rows restated could not
//! tell otherwise.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use super::labels::cuts;
use super::{Sel, Selection};
use crate::catalog::residual::trimmed_by;
use crate::relation::{Relation, text_at};

/// Rows by the dimensions, comma joined, that something may have cut.
pub type Cut = BTreeMap<String, BTreeSet<usize>>;

/// Coordinates, each with the rows it is read at.
pub type Read = Vec<(Arc<str>, Vec<usize>)>;

/// The dimensions what is read of `names` lies on: those of the rows holding
/// one unknown, those labels may cut, and any a selection cuts with these.
pub fn dimensions(rel: &Relation, names: &[Arc<str>], log: &[Selection]) -> HashSet<String> {
    let split = |dims: &str| dims.split(',').map(String::from).collect::<Vec<_>>();
    let mut out: HashSet<String> = cuts(rel, log).into_keys().flat_map(split).collect();
    for name in names {
        let unknown = rel.unknown(name);
        for col in rel.coords_named(name) {
            let lost = (0..rel.len()).filter(|&i| unknown[i] && col.held(i));
            out.extend(lost.flat_map(|i| split(text_at(&col.dims, i))));
        }
    }
    if out.is_empty() {
        return out;
    }
    let along = |s: &Selection| {
        s.coords
            .iter()
            .map(|(n, _)| dims_of(rel, n))
            .collect::<Vec<_>>()
    };
    let cut: Vec<HashSet<String>> = log.iter().flat_map(along).collect();
    while let Some(more) = cut
        .iter()
        .find(|x| !x.is_disjoint(&out) && !x.is_subset(&out))
    {
        out.extend(more.iter().cloned());
    }
    out
}

/// The dimensions a selection of `name` cuts.
pub fn dims_of(rel: &Relation, name: &str) -> HashSet<String> {
    let one = Selection {
        coords: vec![(name.into(), Sel::Opaque)],
        samples: false,
        relative: false,
        bare: vec![false],
    };
    trimmed_by(&[one], rel)
}

/// The coordinates to read, each with its rows, and the rows whose dimensions
/// may be cut, of which every coordinate a cut changed is among them. A
/// dimension is read where labels may cut it, and under an unknown coordinate
/// where a selection of another one may leave gaps in it, where one of its own
/// picked labels of text by position, or where the row does not identify it.
pub fn wanted(rel: &Relation, names: &[Arc<str>], log: &[Selection]) -> (Read, Cut) {
    let selected: BTreeSet<&str> = log.iter().flat_map(Selection::names).collect();
    let counted: BTreeSet<&str> = (log.iter().filter(|s| s.samples))
        .flat_map(Selection::names)
        .collect();
    let n = rel.len();
    let identified = |i: usize, dim: &str| {
        let column = rel.coords.iter().position(|c| *c.name == *dim && c.held(i));
        column.is_some_and(|c| rel.identity(c, i).is_some())
    };
    // the ends a row states of text are not those of the samples picked
    let picked = |i: usize, dim: &str| {
        let mut held = rel.coords_named(dim).filter(|c| c.held(i));
        counted.contains(dim) && held.any(|c| c.lo.text(i).is_some())
    };
    let mut cut: Cut = cuts(rel, log)
        .into_iter()
        .map(|(dims, rows)| (dims.to_string(), rows.into_iter().collect()))
        .collect();
    // labels along several dimensions may cut each
    let several: Vec<String> = cut.keys().filter(|k| k.contains(',')).cloned().collect();
    for dims in several {
        let rows = cut[&dims].clone();
        for dim in dims.split(',') {
            cut.entry(dim.into()).or_default().extend(&rows);
        }
    }
    let mut out: Read = vec![];
    for name in names {
        let unknown = rel.unknown(name);
        let lost: Vec<usize> = (0..n).filter(|&i| unknown[i]).collect();
        for col in rel.coords_named(name) {
            for &i in lost.iter().filter(|&&i| col.held(i)) {
                for dim in text_at(&col.dims, i).split(',') {
                    let alone = selected.iter().all(|x| *x == dim) && !picked(i, dim);
                    if rel.has_dim(i, dim) && !(alone && identified(i, dim)) {
                        cut.entry(dim.to_string()).or_default().insert(i);
                    }
                }
            }
        }
        out.push((name.clone(), lost));
    }
    let rows = &rel.rows;
    for (dims, at) in &mut cut {
        let touched = |i: &usize| {
            let told = !(rows.modified.value(*i) || rows.forgot.value(*i));
            rel.has_dim(*i, dims) && !(told && identified(*i, dims))
        };
        at.extend((0..n).filter(touched));
        let at: Vec<usize> = at.iter().copied().collect();
        out.extend(dims.split(',').map(|dim| (dim.into(), at.clone())));
        // the ends such a row states of a coordinate selected beside the
        // dimension may be the selection's
        for name in selected.iter().filter(|x| **x != dims.as_str()) {
            let on = |i: &usize| {
                let mut held = rel.coords_named(name).filter(|c| c.held(*i));
                held.any(|c| {
                    let along = text_at(&c.dims, *i);
                    along == dims.as_str() || along.split(',').any(|x| x == dims.as_str())
                })
            };
            out.push(((*name).into(), at.iter().copied().filter(on).collect()));
        }
    }
    (out, cut)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{chosen, grid, row};
    use super::*;

    fn dims(names: &[&str]) -> HashSet<String> {
        names.iter().map(|x| x.to_string()).collect()
    }

    /// A patch along `x`, with `y` beside it.
    fn patch() -> Relation {
        row(vec![("x", grid(0.0, 0.5, 4)), ("y", grid(9.0, -1.0, 4))])
    }

    #[test]
    fn a_selection_cuts_the_dimension_its_coordinate_lies_on() {
        let rel = patch();
        assert_eq!(dims_of(&rel, "y"), dims(&["x"]));
        assert_eq!(dims_of(&rel, "x"), dims(&["x"]));
    }

    #[test]
    fn nothing_known_is_read() {
        let (rel, log) = (patch(), [chosen("y", Sel::Samples(Some(0), Some(2)))]);
        assert!(dimensions(&rel, &["y".into()], &log).is_empty());
        let (read, cut) = wanted(&rel, &["y".into()], &log);
        assert!(cut.is_empty() && read.iter().all(|(_, rows)| rows.is_empty()));
    }

    #[test]
    fn labels_that_may_cut_are_read_with_their_dimension() {
        let (rel, log) = (patch(), [chosen("y", Sel::Labels)]);
        assert_eq!(dimensions(&rel, &[], &log), dims(&["x"]));
        let (read, cut) = wanted(&rel, &[], &log);
        assert_eq!(cut["x"], BTreeSet::from([0]));
        let names: Vec<&str> = read.iter().map(|(name, _)| &**name).collect();
        assert_eq!(names, ["x", "y"]);
    }
}
