//! `Spool.cut`: windows joined across the patches they reach. A group of
//! rows holding the same dimensions is cut into each window's pieces along
//! the dimension its rows start in the most places, then a pass along each
//! dimension joins the pieces of one window alike on the others, as chunk
//! merges; the outputs state their window and come in window order.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Float64Array, StringArray};

use crate::plan::cells::{Key, envelope_values};
use crate::plan::output::{Member, Output, Plan};
use crate::relation::defs::{Bound, RunRow};
use crate::relation::{AttrCol, AttrValues, Kind, Relation};

/// The attrs a cut states: a window's row, or an annotation set's feature
/// and lone row. A cut states its own kind's and blanks the other's.
pub const STAMPS: [&str; 3] = ["window", "feature_id", "annotation"];

/// The dimension a group's pieces are planned along: the one whose rows
/// start in the most places, then the one the most windows bound, then
/// the first named.
pub fn main_dim(rel: &Relation, have: &[String], bounded: &[usize]) -> usize {
    let starts = |x: &str| distinct_starts(rel, x);
    let mut best = 0;
    let mut key = (0, 0);
    for (k, x) in have.iter().enumerate() {
        let this = (starts(x), bounded[k]);
        if k == 0 || this > key {
            (best, key) = (k, this);
        }
    }
    best
}

/// How many distinct least labels rows state along `name` (`nunique`).
pub fn distinct_starts(rel: &Relation, name: &str) -> usize {
    let keys = envelope_values(rel, &format!("{name}_min"), None, true).unwrap_or_default();
    let mut seen: std::collections::HashSet<Key> = keys.into_iter().collect();
    seen.remove(&Key::Missing);
    seen.len()
}

/// Whether any of these envelopes starts at or before the end of one
/// starting before it.
pub fn overlapping(mut ends: Vec<(Bound, Bound)>) -> bool {
    ends.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut reach: Option<Bound> = None;
    for (lo, hi) in ends {
        if reach.as_ref().is_some_and(|r| lo <= *r) {
            return true;
        }
        reach = Some(match reach {
            Some(r) if r > hi => r,
            _ => hi,
        });
    }
    false
}

/// Whether each row's keys are another row's too (`duplicated(keep=False)`).
pub fn shared(keys: &[Vec<Key>]) -> Vec<bool> {
    let mut count: HashMap<&[Key], usize> = HashMap::new();
    for k in keys {
        *count.entry(k.as_slice()).or_default() += 1;
    }
    keys.iter().map(|k| count[k.as_slice()] > 1).collect()
}

/// One run of a row a hole cuts it at: its envelope clipped to the row's,
/// its step, and its first label, which its samples count from.
#[derive(Clone, Debug)]
pub struct Segment {
    pub lo: Bound,
    pub hi: Bound,
    pub step: Option<Bound>,
    pub first: Bound,
}

/// Each row's pieces between the holes of its runs along `name`: per
/// piece, its row and, where the row has several runs, the run it is
/// (`with_runs`). A row lying in a hole has none.
pub fn segments(
    rel: &Relation,
    name: &str,
    read: &HashMap<usize, Vec<RunRow>>,
) -> Vec<(usize, Option<Segment>)> {
    let mut out = vec![];
    for i in 0..rel.len() {
        let col = rel.coords_named(name).find(|c| c.held(i));
        let runs = read
            .get(&i)
            .or_else(|| col.map(|c| &rel.defs.get(c.def.value(i)).runs));
        let held = col.and_then(|c| Some((c.lo.get(i)?, c.hi.get(i)?)));
        let (Some((lo, hi)), Some(runs)) = (held, runs.filter(|r| r.len() >= 2)) else {
            out.push((i, None));
            continue;
        };
        for run in runs {
            let (Some(a), Some(b)) = (&run.min, &run.max) else {
                continue;
            };
            let (first, step) = (a.clone(), run.step.clone());
            let (lo, hi) = (a.clone().max(lo.clone()), b.clone().min(hi.clone()));
            if lo <= hi {
                out.push((
                    i,
                    Some(Segment {
                        lo,
                        hi,
                        step,
                        first,
                    }),
                ));
            }
        }
    }
    out
}

/// The rows with `name`'s envelope and step those of the run each was cut
/// to, where it was, and those marked cut.
pub fn split(rel: Relation, name: &str, runs: &[Option<Segment>]) -> Relation {
    let cuts: Vec<_> = runs
        .iter()
        .map(|r| r.as_ref().map(|s| (s.lo.clone(), s.hi.clone())))
        .collect();
    let mut rel = super::windows::narrowed(rel, name, &cuts);
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let step = (0..runs.len()).map(|k| match &runs[k] {
            Some(s) if col.held(k) => s.step.clone(),
            _ => col.step.get(k),
        });
        col.step = crate::relation::Bounds::of(col.family, step);
    }
    rel
}

/// Plans of parts of one relation's rows as one plan, each part's outputs
/// numbered after those before (`stack_plans`).
pub fn stacked(parts: Vec<Plan>) -> Plan {
    let mut parts = parts.into_iter();
    let mut out = parts.next().expect("a plan to stack");
    for plan in parts {
        let offset = out.outputs.iter().map(|o| o.id + 1).max().unwrap_or(0);
        out.outputs.extend(plan.outputs.into_iter().map(|o| Output {
            id: o.id + offset,
            ..o
        }));
        out.members.extend(plan.members.into_iter().map(|m| Member {
            output: m.output + offset,
            ..m
        }));
        out.warnings.extend(plan.warnings);
    }
    out
}

/// The plan with only the outputs fed by rows `keep` marks, numbered
/// afresh in order.
pub fn only(mut plan: Plan, keep: &[bool]) -> Plan {
    let kept: std::collections::HashSet<i64> = plan
        .members
        .iter()
        .filter(|m| keep[m.row])
        .map(|m| m.output)
        .collect();
    plan.outputs.retain(|o| kept.contains(&o.id));
    plan.members.retain(|m| kept.contains(&m.output));
    let ids: HashMap<i64, i64> = plan
        .outputs
        .iter()
        .enumerate()
        .map(|(k, o)| (o.id, k as i64))
        .collect();
    for o in plan.outputs.iter_mut() {
        o.id = ids[&o.id];
    }
    for m in plan.members.iter_mut() {
        m.output = ids[&m.output];
    }
    plan
}

/// The rows, those `keep` leaves out marked emptied, which a plan of them
/// passes over.
pub fn among(rel: &Relation, keep: &[bool]) -> Relation {
    let mut out = rel.clone();
    let emptied = (0..rel.len()).map(|i| Some(rel.rows.emptied.value(i) || !keep[i]));
    out.rows.emptied = arrow_array::BooleanArray::from_iter(emptied);
    out
}

/// One stamped attr's value per row: a cut's, or a split's value.
#[derive(Clone)]
pub enum Stamp {
    /// Whole numbers, null where blank.
    Num(Vec<Option<i64>>),
    /// Numbers, null where blank.
    Float(Vec<Option<f64>>),
    /// Booleans, null where blank.
    Bool(Vec<Option<bool>>),
    /// Text, null where blank.
    Str(Vec<Option<String>>),
}

impl Stamp {
    /// The values at these positions.
    pub fn picked(&self, of: &[usize]) -> Stamp {
        fn pick<T: Clone>(v: &[T], of: &[usize]) -> Vec<T> {
            of.iter().map(|&k| v[k].clone()).collect()
        }
        match self {
            Stamp::Num(v) => Stamp::Num(pick(v, of)),
            Stamp::Float(v) => Stamp::Float(pick(v, of)),
            Stamp::Bool(v) => Stamp::Bool(pick(v, of)),
            Stamp::Str(v) => Stamp::Str(pick(v, of)),
        }
    }
}

/// The rows without the cut attrs they held.
pub fn unstamped(mut rel: Relation) -> Relation {
    rel.attrs.retain(|a| !STAMPS.contains(&&*a.name));
    rel
}

/// The rows with these attrs, any they held of the names replaced.
pub fn stamped(mut rel: Relation, stamps: &[(&str, Stamp)]) -> Relation {
    rel.attrs
        .retain(|a| !stamps.iter().any(|(name, _)| *name == &*a.name));
    for (name, values) in stamps {
        let (kind, values) = match values {
            Stamp::Num(v) => (
                Kind::Num,
                AttrValues::Num(Float64Array::from_iter(
                    v.iter().map(|x| x.map(|x| x as f64)),
                )),
            ),
            Stamp::Float(v) => (Kind::Num, AttrValues::Num(Float64Array::from_iter(v))),
            Stamp::Bool(v) => (
                Kind::Bool,
                AttrValues::Bool(arrow_array::BooleanArray::from_iter(v)),
            ),
            Stamp::Str(v) => (Kind::Str, AttrValues::Str(StringArray::from_iter(v.iter()))),
        };
        rel.attrs.push(AttrCol {
            name: Arc::from(*name),
            kind,
            units: None,
            values,
        });
    }
    rel
}

/// The rows in window order, each window's in the order of their least
/// labels along `dims`, a row lacking one last.
pub fn ranked(rel: &Relation, rank: &[usize], dims: &[String]) -> Vec<usize> {
    let mins: Vec<Vec<Option<Bound>>> = dims
        .iter()
        .map(|x| {
            (0..rel.len())
                .map(|i| rel.coords_named(x).find(|c| c.held(i))?.lo.get(i))
                .collect()
        })
        .collect();
    let mut order: Vec<usize> = (0..rel.len()).collect();
    order.sort_by(|&a, &b| {
        rank[a].cmp(&rank[b]).then_with(|| {
            for m in &mins {
                let o = match (&m[a], &m[b]) {
                    (Some(x), Some(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => std::cmp::Ordering::Equal,
                };
                if o.is_ne() {
                    return o;
                }
            }
            std::cmp::Ordering::Equal
        })
    });
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(v: &[i64]) -> Vec<Vec<Key>> {
        v.iter().map(|&x| vec![Key::Ticks(x, false)]).collect()
    }

    fn ends(v: &[(f64, f64)]) -> Vec<(Bound, Bound)> {
        v.iter()
            .map(|&(a, b)| (Bound::Num(a), Bound::Num(b)))
            .collect()
    }

    #[test]
    fn shared_marks_every_row_of_a_repeated_key() {
        assert_eq!(shared(&keys(&[1, 2, 1, 3])), vec![true, false, true, false]);
    }

    #[test]
    fn overlapping_is_a_start_at_or_before_an_earlier_end() {
        // adjacent rows meet at no sample; a shared end is an overlap
        assert!(!overlapping(ends(&[(5.0, 9.0), (0.0, 4.0)])));
        assert!(overlapping(ends(&[(4.0, 9.0), (0.0, 4.0)])));
        assert!(overlapping(ends(&[(0.0, 1.0), (3.0, 5.0), (4.0, 6.0)])));
        // a row nested in an earlier, longer one
        assert!(overlapping(ends(&[(0.0, 10.0), (11.0, 12.0), (2.0, 3.0)])));
    }
}
