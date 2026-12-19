//! A spool's members merged along a dimension, as dascore's
//! `spool.chunk(dim=None)` merges them: members that touch or overlap
//! along it, of one kind and with equal other coordinates, become one
//! patch; a gap starts another. The core's planner decides what each
//! output reads and in what order; each output is assembled here when a
//! read of the merged spool reaches it, its data joined lazily, so its
//! samples are read only when viewed or loaded. What this crate does not
//! merge yet is refused with `Error::Unmerged` (`docs/design/rust-api.md`,
//! §2.7).

mod attrs;
mod grid;
mod labels;
mod output;
mod plan;

pub use plan::{KINDS, SAMPLING_TOLERANCE};

use dasrust_core::assemble::Planned;
use dasrust_core::error::Kind;
use dasrust_core::relation::Relation;

use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::spool::{Source, Spool};

/// A merged spool's outputs, each assembled from its members, the parent
/// spool's, when a read reaches it, as dascore assembles a chunk's: an
/// output that cannot merge is refused only where it is read.
pub(crate) struct Merged {
    plan: Planned,
    parent: Spool,
}

impl Source for Merged {
    fn patch(&self, row: i64) -> Result<Patch> {
        let output = (row.checked_sub(1).and_then(|k| usize::try_from(k).ok()))
            .filter(|&k| k < self.plan.members.len())
            .ok_or_else(|| Error::select(Kind::Index, format!("No patch is row {row}.")))?;
        let member = |at: usize| (self.parent).member(self.plan.rows.rows.patch_row.value(at));
        output::assembled(&self.plan, output, member)
    }
}

/// The spool's members merged along `dim`: the outputs, an output a
/// stretch of members that touch or overlap, and their rows, in the
/// planner's order. Planning refuses what dascore's planning refuses.
pub(crate) fn merged(spool: &Spool, dim: &str) -> Result<(Merged, Relation)> {
    let (plan, rows) = plan::planned(spool.planning(dim)?, dim)?;
    let parent = spool.clone();
    Ok((Merged { plan, parent }, rows))
}
