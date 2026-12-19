//! A plan's members as the rows a re-plan of its dimension plans over
//! (`planned.collapse_working_df`): each its source row with the
//! dimension's envelope its window, in the units the plan states it in,
//! restricted to the outputs a view presents and its selections replayed.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};

use super::Planned;
use crate::catalog::replay::{Selection, unclipped};
use crate::catalog::view::{Memory, Spec, View};
use crate::error::Result;
use crate::plan::along::Origin;
use crate::plan::output::Member;
use crate::plan::output::Mode;
use crate::relation::defs::Bound;
use crate::relation::{Bounds, Relation};

/// The rows a re-plan of a plan's dimension plans over, and what is known
/// of each: per row, where planning counts its samples from; where it
/// states they count from; its envelope is in units the plan restated;
/// and, where the plan tracks it, it keeps its source's own range.
pub struct Members {
    pub rel: Arc<Relation>,
    pub cands: Arc<Relation>,
    pub starts: Vec<Origin>,
    pub origins: Vec<Origin>,
    pub restated: Vec<bool>,
    pub ranged: Option<Vec<bool>>,
    /// Each row's output in the plan, which states its runs.
    pub outputs: Vec<usize>,
}

/// The members of the outputs `presented` holds, in plan order, each
/// trimmed to its window, with a view's selection `log` replayed onto them.
pub fn members(plan: &Planned, presented: &Relation, log: &[Selection]) -> Result<Members> {
    let present: HashSet<i64> = presented.rows.patch_row.values().iter().copied().collect();
    let mut picked: Vec<usize> = vec![];
    let mut windows: Vec<&Member> = vec![];
    let mut outputs: Vec<usize> = vec![];
    for (output, held) in plan.members.iter().enumerate() {
        if !present.contains(&(output as i64 + 1)) {
            continue;
        }
        for m in held {
            picked.push(m.row);
            windows.push(m);
            outputs.push(output);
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
    let view = View::new(Arc::new(Memory::of(members)), Spec::default());
    let cands = view.ordered()?;
    let rel = match log {
        [] => cands.clone(),
        _ => Arc::new(unclipped((*cands).clone(), &cands, log)?),
    };
    let at: Vec<usize> = (0..rel.len())
        .map(|j| rel.rows.ordinal.value(j) as usize)
        .collect();
    let from: Vec<usize> = at.iter().map(|&k| picked[k]).collect();
    let restated: Vec<bool> = at.iter().map(|&k| restated[k]).collect();
    // a member cut from a segment counts from the segment's first label
    let origins: Vec<Origin> = at
        .iter()
        .map(|&k| match &windows[k].segment {
            Some(o) => o.clone(),
            None => plan.origins[picked[k]].clone(),
        })
        .collect();
    let ranged: Option<Vec<bool>> = plan
        .ranged
        .as_ref()
        .map(|r| from.iter().map(|&i| r[i]).collect());
    // a source's range places the samples only where it states a step
    let starts = (0..rel.len())
        .map(|j| {
            let stepped = rel
                .coords_named(&plan.dim)
                .find(|c| c.held(j))
                .is_some_and(|c| rel.defs.get(c.def.value(j)).exact);
            match ranged.as_ref().is_some_and(|r| r[j]) && stepped {
                true => Origin::Source,
                false => origins[j].clone(),
            }
        })
        .collect();
    Ok(Members {
        outputs: at.iter().map(|&k| outputs[k]).collect(),
        rel,
        cands,
        starts,
        origins,
        restated,
        ranged,
    })
}

/// The member rows `rows` (one per member, in member order) with the
/// dimension's envelope and step each window's and marked where a window
/// cut it. A row whose source spells the dimension in other units than
/// the plan states the window in takes the plan's units; which rows did
/// is returned, as their source's labels no longer place the window.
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
        // a segment of a row's runs keeps its run's step
        let step = pick(&col.step, |m| m.step.as_ref());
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
