//! Envelopes narrowed to the runs they reach (dascore's `clip_to_runs`):
//! after a value range, a row whose coordinate holds several runs may
//! start or end in a hole between two; its envelope shrinks to the runs
//! it still reaches, and a row reaching none lies in a hole and drops.
//! A row past `max_index_runs` is clipped to the runs read from its source.

use std::cmp::Ordering;

use super::ends::Ends;
use super::{Sel, Selection, SourceRuns, State};
use crate::relation::defs::Bound;

/// Clip every row to the runs of each coordinate a value range trims.
pub fn clip(state: &mut State, log: &[Selection], read: &SourceRuns) {
    let mut names: Vec<&str> = vec![];
    for s in log.iter().filter(|s| !(s.samples || s.relative)) {
        for (name, sel) in &s.coords {
            if matches!(sel, Sel::Range(_)) && !names.contains(&&**name) {
                names.push(name);
            }
        }
    }
    if names.is_empty() || (read.is_empty() && !state.rel.defs.holds_runs()) {
        return;
    }
    for name in names {
        let sourced = read.get(name);
        let n = state.len();
        let mut keep = vec![true; n];
        for c in state.columns(name) {
            let col = &state.rel.coords[c];
            let (mut los, mut his) = (Ends::of(&col.lo), Ends::of(&col.hi));
            for i in (0..n).filter(|&i| col.held(i)) {
                let def = state.rel.defs.get(col.def.value(i));
                let (Some(lo), Some(hi)) = (col.lo.get(i), col.hi.get(i)) else {
                    continue;
                };
                let runs = sourced
                    .and_then(|x| x.get(&state.at[i]))
                    .unwrap_or(&def.runs);
                if runs.len() < 2 {
                    continue;
                }
                let reached: Vec<(Bound, Bound)> = runs
                    .iter()
                    .filter_map(|run| {
                        let low = run.min.clone()?.max(lo.clone());
                        let high = run.max.clone()?.min(hi.clone());
                        (low.partial_cmp(&high) != Some(Ordering::Greater)).then_some((low, high))
                    })
                    .collect();
                let Some(first) = reached.first() else {
                    keep[i] = false;
                    continue;
                };
                let low = reached
                    .iter()
                    .fold(first.0.clone(), |a, (b, _)| a.min(b.clone()));
                let high = reached
                    .iter()
                    .fold(first.1.clone(), |a, (_, b)| a.max(b.clone()));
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
