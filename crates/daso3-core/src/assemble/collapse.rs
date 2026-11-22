//! A plan's members as the rows a re-plan of its dimension plans over
//! (`planned.collapse_working_df`): each its source row with the
//! dimension's envelope its window, in the units the plan states it in,
//! restricted to the outputs a view presents and its selections replayed.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};

use super::{Mode, Planned};
use crate::catalog::replay::Selection;
use crate::catalog::view::{Memory, Spec, View};
use crate::index::error::Result;
use crate::plan::chunk::Member;
use crate::relation::defs::Bound;
use crate::relation::{Bounds, Relation};

/// The rows a re-plan of a plan's dimension plans over, and what is known
/// of each: per row, planning knows its source's first label; the frame
/// it came from kept its untrimmed envelope; its envelope is in units the
/// plan restated; and, where the plan tracks it, it keeps its source's
/// own range.
pub struct Members {
    pub rel: Arc<Relation>,
    pub cands: Arc<Relation>,
    pub sourced: Vec<bool>,
    pub enveloped: Vec<bool>,
    pub restated: Vec<bool>,
    pub ranged: Option<Vec<bool>>,
}

/// The members of the outputs `presented` holds, in plan order, each
/// trimmed to its window, with a view's selection `log` replayed onto them.
pub fn members(plan: &Planned, presented: &Relation, log: &[Selection]) -> Result<Members> {
    let present: HashSet<i64> = presented.rows.patch_row.values().iter().copied().collect();
    let mut picked: Vec<usize> = vec![];
    let mut windows: Vec<&Member> = vec![];
    for (output, held) in plan.members.iter().enumerate() {
        if !present.contains(&(output as i64 + 1)) {
            continue;
        }
        for m in held {
            picked.push(m.row);
            windows.push(m);
        }
    }
    let mut members = plan.rows.take(&picked);
    let mut restated: Vec<bool> = picked.iter().map(|&i| plan.restated[i]).collect();
    if plan.mode == Mode::Chunk {
        let (rows, moved) = trimmed(members, &plan.dim, &windows);
        members = rows;
        restated.iter_mut().zip(moved).for_each(|(r, m)| *r |= m);
    }
    // a frame of members is ordered as it stands, which says where each
    // row the selections keep came from
    members.rows.ordinal = Int64Array::from_iter_values(0..members.len() as i64);
    let spec = Spec {
        log: log.to_vec(),
        ..Spec::default()
    };
    let view = View::new(Arc::new(Memory::of(members)), spec);
    let (rel, cands) = (view.realized()?, view.ordered()?);
    let at: Vec<usize> = (0..rel.len())
        .map(|j| rel.rows.ordinal.value(j) as usize)
        .collect();
    let from: Vec<usize> = at.iter().map(|&k| picked[k]).collect();
    let restated: Vec<bool> = at.iter().map(|&k| restated[k]).collect();
    let enveloped: Vec<bool> = from.iter().map(|&i| plan.enveloped[i]).collect();
    let ranged: Option<Vec<bool>> = plan
        .ranged
        .as_ref()
        .map(|r| from.iter().map(|&i| r[i]).collect());
    // a source's labels place no window restated in the plan's units
    let sourced = (0..rel.len())
        .map(|j| !restated[j] && (enveloped[j] || ranged.as_ref().is_some_and(|r| r[j])))
        .collect();
    Ok(Members {
        rel,
        cands,
        sourced,
        enveloped,
        restated,
        ranged,
    })
}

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
