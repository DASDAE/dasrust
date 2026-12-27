//! `Spool.cut`: windows joined across the patches they reach. A group of
//! rows holding the same dimensions is cut into each window's pieces along
//! the dimension its rows start in the most places, then a pass along each
//! dimension joins the pieces of one window alike on the others, as chunk
//! merges; the outputs state their window and come in window order.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, Float64Array, StringArray};

use crate::plan::along;
use crate::plan::cells::{Key, envelope_values};
use crate::plan::output::{Member, Output, Plan};
use crate::plan::windows::{Piece, envelope, narrowed};
use crate::relation::defs::Bound;
use crate::relation::{AttrCol, AttrValues, CoordCol, Family, Kind, Relation};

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

/// Whether some row has a dimension `name` of text.
pub fn holds_text(rel: &Relation, name: &str) -> bool {
    let mut texts = rel.coords_named(name).filter(|c| c.family == Family::Str);
    texts.any(|c| (0..rel.len()).any(|i| c.held(i) && rel.has_dim(i, name)))
}

/// How many distinct least labels rows state along `name` (`nunique`).
pub fn distinct_starts(rel: &Relation, name: &str) -> usize {
    let keys = envelope_values(rel, &format!("{name}_min"), None, true).unwrap_or_default();
    let mut seen: HashSet<Key> = keys.into_iter().collect();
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

/// One run of a row a hole cuts it at: its first and last labels inside
/// the row's envelope, its step, and the label its samples count from,
/// where one is known (`along::first`).
#[derive(Clone, Debug)]
pub struct Segment {
    pub lo: Bound,
    pub hi: Bound,
    pub step: Option<Bound>,
    pub first: Option<Bound>,
}

/// Each row's pieces between the holes of its runs along `name`: per
/// piece, its row and, where the row lists runs, the run it is
/// (`with_runs`). A row lying in a hole has none.
pub fn segments(rel: &Relation, name: &str) -> Vec<(usize, Option<Segment>)> {
    let mut out = vec![];
    for i in 0..rel.len() {
        let col = rel.coords_named(name).find(|c| c.held(i));
        let held = col.map(|c| (c, rel.defs.get(c.def.value(i))));
        let Some((col, def)) = held.filter(|(c, d)| !d.runs.is_empty() && !c.lo.is_null(i)) else {
            out.push((i, None));
            continue;
        };
        out.extend(along::segments(col, def, i).map(|(run, (lo, hi))| {
            let (step, first) = (run.step.clone(), along::first(def, run));
            (
                i,
                Some(Segment {
                    lo,
                    hi,
                    step,
                    first,
                }),
            )
        }));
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
    let mut rel = narrowed(rel, name, &cuts);
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let step = (0..runs.len()).map(|k| match &runs[k] {
            Some(s) if col.held(k) => s.step.clone(),
            _ => col.step.get(k),
        });
        col.step = crate::relation::Bounds::of(col.family, step);
    }
    rel
}

/// By dimension, the patches (`patch_row`) a cut trims there.
pub type Parts = HashMap<String, HashSet<i64>>;

/// The patches of which a row begins elsewhere along `name` than the one of
/// `whole` it was cut from, as a hole, or the labels its source holds, cut
/// it there.
pub fn parts(rel: &Relation, whole: &Relation, name: &str) -> HashSet<i64> {
    let begins = |rel: &Relation, i: usize| envelope(rel, name, i).map(|(lo, _)| lo);
    let moved = (0..rel.len()).filter(|&i| begins(rel, i) != begins(whole, i));
    moved.map(|i| rel.rows.patch_row.value(i)).collect()
}

/// The rows, the coordinates riding `name` alone unknown where a row is
/// only a part, along `name`, of the one of `whole` it was cut from.
pub fn parted(mut rel: Relation, whole: &Relation, name: &str) -> Relation {
    let parts: Vec<usize> = (0..rel.len())
        .filter(|&i| envelope(&rel, name, i) != envelope(whole, name, i))
        .collect();
    for c in 0..rel.coords.len() {
        let col = &rel.coords[c];
        let rides = |i: &usize| {
            &*col.name != name
                && col.held(*i)
                && col.dims.is_valid(*i)
                && col.dims.value(*i) == name
        };
        let on: Vec<usize> = parts.iter().copied().filter(rides).collect();
        rel.forget(c, &on);
    }
    rel
}

/// The rows of a cut as its members load and its outputs state them: along
/// the dimensions `names` as they were `planned`, with their places in the
/// source and the coordinates off those dimensions as the rows had them
/// `before`, but unknown where a row is only a part along one of `parts`.
pub fn published(
    planned: &Relation,
    before: &Relation,
    names: &[String],
    parts: &Parts,
) -> Relation {
    let mut out = planned.clone();
    out.defs = before.defs.clone();
    for (col, was) in out.coords.iter_mut().zip(&before.coords) {
        match names.iter().any(|n| **n == *col.name) {
            true => (col.def, col.complete) = (was.def.clone(), was.complete.clone()),
            false => *col = was.clone(),
        }
    }
    let mut out = (parts.keys()).fold(out, |out, x| parted(out, before, x));
    out.rows.patch_row = before.rows.patch_row.clone();
    out
}

/// The rows of pieces as the rows they were cut from, those at `of` in
/// `rows`, were planned: the coordinates off the dimensions `names`, and
/// the definitions of those the pieces leave whole. The first is the one
/// they are planned along, and `trimmed` those they are cut on.
pub fn riding(
    pieces: &Relation,
    (rows, of): (&Relation, &[usize]),
    (names, trimmed): (&[String], &HashSet<String>),
) -> Relation {
    let dimension = |c: &CoordCol| names.iter().position(|n| **n == *c.name);
    let mut out = pieces.clone();
    out.coords.retain(|c| dimension(c).is_some());
    let defs = Arc::make_mut(&mut out.defs);
    let mut codes: HashMap<u32, u32> = HashMap::new();
    for mut col in rows.take(of).coords {
        let at = dimension(&col);
        if at == Some(0) || trimmed.contains(&*col.name) {
            continue;
        }
        let mut moved = |code: u32| {
            *(codes.entry(code)).or_insert_with(|| defs.own(rows.defs.get(code).clone()))
        };
        col.def = col.def.iter().map(|code| code.map(&mut moved)).collect();
        let same = |c: &&mut CoordCol| c.name == col.name && c.family == col.family;
        match at {
            None => out.coords.push(col),
            Some(_) => {
                if let Some(piece) = out.coords.iter_mut().find(same) {
                    piece.def = col.def;
                }
            }
        }
    }
    out
}

/// Each window's pieces in the order their rows begin in along `name`: at
/// the greatest label, negated, where a row falls; those beginning together
/// in the order of their sources.
pub fn begun(rel: &Relation, name: &str, pieces: &mut [Piece]) {
    let begins: Vec<Option<Bound>> = (0..rel.len())
        .map(|i| {
            let col = rel.coords_named(name).find(|c| c.held(i))?;
            match (col.step.get(i), col.hi.get(i)) {
                (Some(Bound::Num(step)), Some(Bound::Num(hi))) if step < 0.0 => {
                    Some(Bound::Num(-hi))
                }
                (Some(Bound::Ticks(step)), Some(Bound::Ticks(hi))) if step < 0 => {
                    Some(Bound::Ticks(-hi))
                }
                _ => col.lo.get(i),
            }
        })
        .collect();
    let source = |i: usize| rel.rows.patch_row.value(i);
    let within = |a: usize, b: usize| {
        let first = begins[a].partial_cmp(&begins[b]);
        let first = first.unwrap_or(std::cmp::Ordering::Equal);
        first.then(source(a).cmp(&source(b)))
    };
    pieces.sort_by(|a, b| a.window.cmp(&b.window).then(within(a.row, b.row)));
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
    let kept: HashSet<i64> = plan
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
    use crate::relation::codec::tests::numeric;
    use crate::relation::{Bounds, strings};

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

    #[test]
    fn a_windows_pieces_come_in_the_order_their_rows_begin_in() {
        let rel = numeric(&[
            (1, 0, &[("x", 5.0, 9.0, 1.0, 5)]),
            (3, 1, &[("x", 0.0, 4.0, 1.0, 5)]),
            (2, 2, &[("x", 0.0, 9.0, 1.0, 10)]),
        ]);
        let made = |rel: &Relation| {
            let piece = |(window, row)| Piece {
                window,
                row,
                cuts: vec![],
            };
            let mut pieces: Vec<Piece> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)]
                .into_iter()
                .map(piece)
                .collect();
            begun(rel, "x", &mut pieces);
            pieces.iter().map(|p| (p.window, p.row)).collect::<Vec<_>>()
        };
        // the second and the third begin together, as their sources come
        assert_eq!(made(&rel), [(0, 2), (0, 1), (0, 0), (1, 2), (1, 0)]);
        // falling rows begin at their greatest labels
        let mut falls = rel.clone();
        falls.coords[0].step = Bounds::of(Family::Num, [-1.0; 3].map(|x| Some(Bound::Num(x))));
        assert_eq!(made(&falls), [(0, 0), (0, 2), (0, 1), (1, 0), (1, 2)]);
    }

    /// Rows of `x` from 0 to each of `ends`, with `y`, which lies on the
    /// dimension `on` names for each row.
    fn ridden(ends: &[(f64, f64)], on: &[&str]) -> Relation {
        let held: Vec<_> = ends
            .iter()
            .map(|&(lo, hi)| [("x", lo, hi, 1.0, 10), ("y", 0.0, 1.0, 1.0, 2)])
            .collect();
        let rows: Vec<_> = (0..held.len())
            .map(|i| (i as i64 + 1, i as i64, &held[i][..]))
            .collect();
        let mut rel = numeric(&rows);
        rel.coords[1].dims = strings(on.iter().map(|x| Some(*x)));
        rel
    }

    #[test]
    fn a_part_of_a_row_leaves_its_riders_unknown() {
        // the whole row, a part of one, and a part whose y lies elsewhere
        let on = ["x", "x", "t"];
        let whole = ridden(&[(0.0, 9.0); 3], &on);
        let out = parted(
            ridden(&[(0.0, 9.0), (0.0, 4.0), (0.0, 4.0)], &on),
            &whole,
            "x",
        );
        assert_eq!(out.unknown("y"), [false, true, false]);
    }

    #[test]
    fn a_cut_trims_the_patches_a_row_of_which_begins_elsewhere() {
        let whole = ridden(&[(0.0, 9.0); 3], &["x"; 3]);
        // the last ends sooner than its source says, but begins with it
        let cut = ridden(&[(0.0, 9.0), (5.0, 9.0), (0.0, 7.0)], &["x"; 3]);
        assert_eq!(parts(&cut, &whole, "x"), HashSet::from([2]));
    }

    #[test]
    fn a_cut_states_riders_as_before_but_of_parts() {
        let names = ["x".to_string()];
        let (cut, mut whole) = (ridden(&[(0.0, 4.0)], &["x"]), ridden(&[(0.0, 9.0)], &["x"]));
        whole.coords[0].incomplete(&[0]);
        let cut_on = Parts::from([("x".to_string(), HashSet::new())]);
        for (trims, unknown) in [(Parts::new(), false), (cut_on, true)] {
            let out = published(&cut, &whole, &names, &trims);
            assert_eq!(envelope(&out, "x", 0), envelope(&cut, "x", 0));
            assert_eq!(out.unknown("y"), [unknown]);
            // what the row may miss it may miss still
            assert!(!out.coords[0].complete.value(0));
        }
    }

    #[test]
    fn pieces_ride_as_their_rows_were_planned() {
        let named = |rel: &Relation, name: &str| -> Vec<Arc<str>> {
            let col = rel.coords_named(name).next().unwrap();
            let codes = col.def.iter().flatten();
            codes.map(|code| rel.defs.get(code).key.clone()).collect()
        };
        let rows = ridden(&[(0.0, 9.0), (10.0, 19.0)], &["t"; 2]);
        // the second row's piece and the first's, by definitions of their own
        let pieces = ridden(&[(10.0, 19.0), (0.0, 9.0)], &["t"; 2]);
        let names = ["t".to_string(), "x".to_string()];
        let cut = HashSet::from(["x".to_string()]);
        for (trimmed, x) in [(HashSet::new(), ["1", "0"]), (cut, ["0", "1"])] {
            let out = riding(&pieces, (&rows, &[1, 0]), (&names, &trimmed));
            assert_eq!(named(&out, "y"), ["sum:y1".into(), "sum:y0".into()]);
            assert_eq!(named(&out, "x"), x.map(|k| format!("sum:x{k}").into()));
        }
    }

    #[test]
    fn text_is_held_by_any_row() {
        let mut rel = ridden(&[(0.0, 9.0)], &["x"]);
        assert!(!holds_text(&rel, "x"));
        rel.coords[0].family = Family::Str;
        assert!(holds_text(&rel, "x") && !holds_text(&rel, "y"));
    }
}
