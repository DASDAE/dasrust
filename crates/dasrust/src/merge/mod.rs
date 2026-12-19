//! A spool's members merged along a dimension, as dascore's
//! `spool.chunk(dim=None)` merges them: members that touch or overlap
//! along it, of one kind and with equal other coordinates, become one
//! patch; a gap starts another. The core's planner decides what each
//! output reads and in what order; each output is assembled here, its
//! data joined lazily, so it is read only when viewed or loaded. What this
//! crate does not merge yet is refused with `Error::Unmerged`
//! (`docs/design/rust-api.md`, §2.7).

mod attrs;
mod grid;
mod labels;
mod output;
mod plan;

pub use plan::{KINDS, SAMPLING_TOLERANCE};

use crate::error::Result;
use crate::patch::Patch;
use crate::spool::Spool;

/// The spool's members merged along `dim`, an output a stretch of members
/// that touch or overlap, in the planner's order; each output's data are
/// lazy until viewed or loaded.
pub(crate) fn merge(spool: &Spool, dim: &str) -> Result<Vec<Patch>> {
    let plan = plan::planned(spool.planning(dim)?, dim)?;
    let member = |row: usize| spool.member(plan.rows.rows.patch_row.value(row));
    (0..plan.members.len())
        .map(|output| output::assembled(&plan, output, member))
        .collect()
}
