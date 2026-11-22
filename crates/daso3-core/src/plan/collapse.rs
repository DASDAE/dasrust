//! A plan's members as the rows a re-plan of its dimension plans over
//! (`planned.collapse_working_df`): each its source row with the
//! dimension's envelope its window, in the units the plan states it in.

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};

use super::chunk::Member;
use crate::relation::defs::Bound;
use crate::relation::{Bounds, Relation};

/// The member rows `rows` (one per member, in member order) with the
/// dimension's envelope each window and marked where a window cut it. A
/// row whose source spells the dimension in other units than the plan
/// states the window in takes the plan's units and the window's step;
/// which rows did is returned, as their source's labels no longer place
/// the window.
pub fn trimmed(mut rel: Relation, name: &str, windows: &[&Member]) -> (Relation, Vec<bool>) {
    let n = rel.len();
    let modified: Vec<bool> = (0..n)
        .map(|k| rel.rows.modified.value(k) || windows[k].modified)
        .collect();
    rel.rows.modified = BooleanArray::from(modified);
    let mut restated = vec![false; n];
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let held = |k: usize| col.held(k);
        let pick = |b: &Bounds, end: fn(&Member) -> Option<&Bound>| -> Bounds {
            match b {
                Bounds::Num(a) => Bounds::Num(Float64Array::from_iter((0..n).map(|k| {
                    match end(windows[k]) {
                        Some(Bound::Num(x)) if held(k) => Some(*x),
                        _ => a.is_valid(k).then(|| a.value(k)),
                    }
                }))),
                Bounds::Ticks(a) => {
                    Bounds::Ticks(Int64Array::from_iter((0..n).map(|k| {
                        match end(windows[k]) {
                            Some(Bound::Ticks(x)) if held(k) => Some(*x),
                            _ => a.is_valid(k).then(|| a.value(k)),
                        }
                    })))
                }
                other => other.clone(),
            }
        };
        let own = |k: usize| col.units.is_valid(k).then(|| col.units.value(k));
        let moved: Vec<bool> = (0..n)
            .map(|k| {
                held(k)
                    && windows[k]
                        .units
                        .as_deref()
                        .is_some_and(|u| own(k).is_some_and(|o| o != u))
            })
            .collect();
        let lo = pick(&col.lo, |m| Some(&m.lo));
        let hi = pick(&col.hi, |m| Some(&m.hi));
        let step = if moved.iter().any(|&x| x) {
            let steps = pick(&col.step, |m| m.step.as_ref());
            // a step only the moved rows take from their windows
            match (&col.step, steps) {
                (Bounds::Num(a), Bounds::Num(b)) => {
                    Bounds::Num(Float64Array::from_iter((0..n).map(|k| {
                        if moved[k] {
                            b.is_valid(k).then(|| b.value(k))
                        } else {
                            a.is_valid(k).then(|| a.value(k))
                        }
                    })))
                }
                (_, other) => other,
            }
        } else {
            col.step.clone()
        };
        let units: StringArray = (0..n)
            .map(|k| {
                if moved[k] {
                    windows[k].units.as_deref()
                } else {
                    own(k)
                }
            })
            .collect();
        col.lo = lo;
        col.hi = hi;
        col.step = step;
        col.units = units;
        for (k, m) in moved.into_iter().enumerate() {
            restated[k] |= m;
        }
    }
    (rel, restated)
}

/// The rows as planning numbers them: by position, as a frame of members
/// carries no row ids of its own (`_ensure_patch_row`).
pub fn numbered(rel: &Relation) -> Relation {
    let mut out = rel.clone();
    out.rows.patch_row = Int64Array::from_iter_values(0..rel.len() as i64);
    out
}
