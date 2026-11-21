//! Envelopes narrowed to the runs they reach (dascore's `clip_to_runs`):
//! after a value range, a row whose coordinate holds several runs may
//! start or end in a hole between two; its envelope shrinks to the runs
//! it still reaches, and a row reaching none lies in a hole and drops.

use std::cmp::Ordering;

use super::ends::{Ends, get};
use super::{Sel, Selection, State};
use crate::relation::defs::Bound;

fn cmp(a: &Bound, b: &Bound) -> Option<Ordering> {
    match (a, b) {
        (Bound::Num(x), Bound::Num(y)) => x.partial_cmp(y),
        (Bound::Ticks(x), Bound::Ticks(y)) => Some(x.cmp(y)),
        (Bound::Str(x), Bound::Str(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

fn greater(a: Bound, b: Bound) -> Bound {
    if cmp(&a, &b) == Some(Ordering::Less) {
        b
    } else {
        a
    }
}

fn lesser(a: Bound, b: Bound) -> Bound {
    if cmp(&a, &b) == Some(Ordering::Greater) {
        b
    } else {
        a
    }
}

/// Clip every row to the runs of each coordinate a value range trims.
pub fn clip(state: &mut State, log: &[Selection]) {
    let mut names: Vec<&str> = vec![];
    for s in log.iter().filter(|s| !(s.samples || s.relative)) {
        for (name, sel) in &s.coords {
            if matches!(sel, Sel::Range(_)) && !names.contains(&&**name) {
                names.push(name);
            }
        }
    }
    if names.is_empty() || !state.rel.defs.holds_runs() {
        return;
    }
    for name in names {
        let n = state.len();
        let mut keep = vec![true; n];
        for c in state.columns(name) {
            let col = &state.rel.coords[c];
            let (mut los, mut his) = (Ends::of(&col.lo), Ends::of(&col.hi));
            for i in (0..n).filter(|&i| col.held(i)) {
                let def = state.rel.defs.get(col.def.value(i));
                let (Some(lo), Some(hi)) = (get(&col.lo, i), get(&col.hi, i)) else {
                    continue;
                };
                if def.runs.len() < 2 {
                    continue;
                }
                let reached: Vec<(Bound, Bound)> = def
                    .runs
                    .iter()
                    .filter_map(|run| {
                        let low = greater(run.min.clone()?, lo.clone());
                        let high = lesser(run.max.clone()?, hi.clone());
                        (cmp(&low, &high) != Some(Ordering::Greater)).then_some((low, high))
                    })
                    .collect();
                let Some(first) = reached.first() else {
                    keep[i] = false;
                    continue;
                };
                let low = reached
                    .iter()
                    .fold(first.0.clone(), |a, (b, _)| lesser(a, b.clone()));
                let high = reached
                    .iter()
                    .fold(first.1.clone(), |a, (_, b)| greater(a, b.clone()));
                los.set(i, &low);
                his.set(i, &high);
            }
            let col = &mut state.rel.coords[c];
            col.lo = los.finish();
            col.hi = his.finish();
        }
        state.keep(&keep);
    }
}
