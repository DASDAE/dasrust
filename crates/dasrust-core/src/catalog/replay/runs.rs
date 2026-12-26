//! Envelopes narrowed to the runs they reach (`clip_to_runs`): after a value
//! range, a row whose coordinate holds several runs may start or end in a
//! hole between two; its envelope shrinks to the runs it still reaches, and
//! a row reaching none lies in a hole and drops. A row past
//! `max_index_runs` is clipped to the runs read from its source.

use super::{Sel, Selection, SourceRuns};
use crate::relation::Relation;

/// Clip every row kept to the runs of each coordinate a value range trims.
pub fn clip(rel: &mut Relation, keep: &mut [bool], log: &[Selection], read: &SourceRuns) {
    let mut names: Vec<&str> = vec![];
    for s in log.iter().filter(|s| !(s.samples || s.relative)) {
        for (name, sel) in &s.coords {
            if matches!(sel, Sel::Range(_)) && !names.contains(&&**name) {
                names.push(name);
            }
        }
    }
    if read.is_empty() && !rel.defs.holds_runs() {
        return;
    }
    let defs = rel.defs.clone();
    for name in names {
        let sourced = read.get(name);
        for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
            let mut ends = vec![];
            for (i, keep) in keep.iter_mut().enumerate() {
                if !*keep || !col.held(i) {
                    continue;
                }
                let def = defs.get(col.def.value(i));
                let runs = sourced.and_then(|x| x.get(&i)).unwrap_or(&def.runs);
                let (Some(lo), Some(hi)) = (col.lo.get(i), col.hi.get(i)) else {
                    continue;
                };
                if runs.len() < 2 {
                    continue;
                }
                let reached = runs.iter().filter_map(|run| run.inside(&lo, &hi));
                match reached.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))) {
                    Some(reached) => ends.push((i, reached)),
                    None => *keep = false,
                }
            }
            if !ends.is_empty() {
                col.restate_ends(&ends);
            }
        }
    }
}
