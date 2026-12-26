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
mod groups;
mod labels;
mod options;
mod output;
mod plan;
mod windows;
mod words;

pub use concat::Concatenate;
pub use options::{Conflict, Merge, Missing, Tolerance};
pub use plan::{KINDS, SAMPLING_TOLERANCE};
pub(crate) use windows::scaled;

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

    /// The same outputs, each with the labels that its members hold: not on
    /// its grid, where `placed` puts it.
    pub(crate) fn unplaced(&self) -> Merged {
        let stretches = vec![None; self.plan.stretches.len()];
        let plan = Planned {
            stretches,
            ..self.plan.clone()
        };
        made(plan, (self.parent.clone(), self.outer.clone()))
    }

    /// Output row `i` of `rows`, as `unplaced` gives it, on its grid.
    pub(crate) fn placed(&self, rows: &Relation, i: usize, patch: Patch) -> Result<Patch> {
        let output = self.output(rows, i)?;
        grid::placed(&self.plan, output, patch, &self.regrids[output])
    }

    /// The output row `i` of `rows` is.
    fn output(&self, rows: &Relation, i: usize) -> Result<usize> {
        let row = rows.rows.patch_row.value(i);
        (row.checked_sub(1).and_then(|k| usize::try_from(k).ok()))
            .filter(|&k| k < self.plan.members.len())
            .ok_or_else(|| Error::select(Kind::Index, format!("No patch is row {row}.")))
    }
}

impl Source for Merged {
    fn patch(&self, rows: &Relation, i: usize) -> Result<Patch> {
        let output = self.output(rows, i)?;
        // a collapsed plan's member is read cut to its trims
        // (`PlanResolver._load_member`)
        let member = |m: &Member| {
            let (plan, parent) = (&self.plan, &self.parent);
            match plan.raw {
                true => parent.member_cut(&plan.rows, m.row, &plan.trims(m, |x| parent.told(x))?),
                false => parent.member(&plan.rows, m.row),
            }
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
/// one, and their rows, in the order of the stretches' first labels.
/// Planning refuses what dascore's planning refuses.
pub(crate) fn merged(spool: &Spool, dim: &str, options: &Merge) -> Result<(Merged, Relation)> {
    let resolved = options.resolved()?;
    let planning = spool.planning(dim)?;
    let made_by = (planning.parent.clone(), planning.frames.over.outer.clone());
    let (plan, rows) = plan::planned(planning, dim, (&resolved, options))?;
    Ok((made(plan, made_by), rows))
}

/// The spool's members joined end to end along `dim` by these options, and
/// the outputs' rows.
pub(crate) fn concatenated(
    spool: &Spool,
    dim: &str,
    options: &Concatenate,
) -> Result<(Merged, Relation)> {
    let planning = spool.planning(dim)?;
    let made_by = (planning.parent.clone(), planning.frames.over.outer.clone());
    let (plan, rows) = concat::planned(planning, dim, options)?;
    Ok((made(plan, made_by), rows))
}

fn made(plan: Planned, (parent, outer): (Spool, Residuals)) -> Merged {
    let regrids = plan.members.iter().map(|_| Default::default()).collect();
    Merged {
        plan,
        parent,
        outer,
        regrids,
    }
}
