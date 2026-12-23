//! A spool's members merged along a dimension, as dascore's
//! `spool.chunk(dim=None)` merges them: members that touch or overlap
//! along it, of one kind and with equal other coordinates, become one
//! patch, or one for each window of it (`chunk(dim=length)`); a gap between
//! members starts another. The core's planner decides what each output
//! reads and in what order; each output is assembled here when a read of
//! the merged spool reaches it, its data joined lazily, so its samples are
//! read only when viewed or loaded. What this crate does not merge yet is
//! refused with `Error::Unmerged` (`docs/design/rust-api.md`, §2.7).

mod attrs;
mod concat;
mod grid;
mod labels;
mod options;
mod output;
mod plan;
mod windows;

pub use concat::Concatenate;
pub use options::{Conflict, Merge, Missing, Tolerance};
pub use plan::{KINDS, SAMPLING_TOLERANCE};

use dasrust_core::assemble::Planned;
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::error::Kind;
use dasrust_core::plan::output::{Member, Mode};
use dasrust_core::relation::Relation;

use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::spool::{Source, Spool};

/// A merged spool's outputs, each assembled from its members, the parent
/// spool's, when a read reaches it, as dascore assembles a chunk's: an
/// output that cannot merge is refused only where it is read.
pub(crate) struct Merged {
    plan: Planned,
    /// The spool whose members the plan's rows are, made with every
    /// selection they take.
    parent: Spool,
    /// The selections a collapsed plan's members take after their first
    /// merge's parent's, as a later collapse replays them; none otherwise.
    outer: Residuals,
    /// Each output's regrid operation, worked out once when an assembly's
    /// attrs are first read.
    regrids: Vec<grid::Regrid>,
    /// How far each output's grid moves labels at most, in steps; none of a
    /// concatenation, which has no grid.
    shifts: Vec<f64>,
}

impl Merged {
    pub(crate) fn plan(&self) -> &Planned {
        &self.plan
    }

    pub(crate) fn parent(&self) -> &Spool {
        &self.parent
    }

    pub(crate) fn outer(&self) -> &Residuals {
        &self.outer
    }

    /// The output row `i` of `rows` is.
    fn output(&self, rows: &Relation, i: usize) -> Result<usize> {
        let row = rows.rows.patch_row.value(i);
        (row.checked_sub(1).and_then(|k| usize::try_from(k).ok()))
            .filter(|&k| k < self.plan.members.len())
            .ok_or_else(|| Error::select(Kind::Index, format!("No patch is row {row}.")))
    }

    /// `Spool::label_shifts` of these rows.
    pub(crate) fn label_shifts(&self, rows: &Relation) -> Result<Option<Vec<f64>>> {
        let shift = |i| Ok(self.shifts[self.output(rows, i)?]);
        let chunked = self.plan.mode == Mode::Chunk;
        chunked
            .then(|| (0..rows.len()).map(shift).collect())
            .transpose()
    }
}

impl Source for Merged {
    fn patch(&self, rows: &Relation, i: usize) -> Result<Patch> {
        let output = self.output(rows, i)?;
        // a collapsed plan's member is read cut to its trims
        // (`PlanResolver._load_member`)
        let member = |m: &Member| match self.plan.raw {
            true => (self.parent).member_cut(&self.plan.rows, m.row, &self.plan.trims(m)),
            false => (self.parent).member(&self.plan.rows, m.row),
        };
        match self.plan.mode {
            Mode::Concat => concat::assembled(&self.plan, output, member),
            Mode::Chunk => output::assembled(&self.plan, (output, &self.regrids[output]), member),
        }
    }

    fn merged(&self) -> Option<&Merged> {
        Some(self)
    }
}

/// The spool's members merged along `dim` by these options: the outputs,
/// an output a stretch of members that touch or overlap, or a window of
/// one, and their rows, in the planner's order. Planning refuses what dascore's planning
/// refuses.
pub(crate) fn merged(spool: &Spool, dim: &str, options: &Merge) -> Result<(Merged, Relation)> {
    let resolved = options.resolved()?;
    let planning = spool.planning(dim)?;
    let made_by = (planning.parent.clone(), planning.over.outer.clone());
    let (plan, rows, shifts) = plan::planned(planning, dim, (&resolved, options))?;
    Ok((made(plan, made_by, shifts), rows))
}

/// The spool's members joined end to end along `dim` by these options, and
/// the outputs' rows.
pub(crate) fn concatenated(
    spool: &Spool,
    dim: &str,
    options: &Concatenate,
) -> Result<(Merged, Relation)> {
    let planning = spool.planning(dim)?;
    let made_by = (planning.parent.clone(), planning.over.outer.clone());
    let (plan, rows) = concat::planned(planning, dim, options)?;
    Ok((made(plan, made_by, vec![]), rows))
}

fn made(plan: Planned, (parent, outer): (Spool, Residuals), shifts: Vec<f64>) -> Merged {
    let regrids = plan.members.iter().map(|_| Default::default()).collect();
    Merged {
        plan,
        parent,
        outer,
        regrids,
        shifts,
    }
}
