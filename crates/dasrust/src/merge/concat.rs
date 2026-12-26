//! A spool's members joined end to end along a dimension, as dascore's
//! `spool.concatenate(dim=None)` joins them: those of one kind, with equal
//! other dimensions, in the order of the dimension's labels, or, of text, in
//! the spool's; wherever they lie, with no gap looked for, no overlap cut
//! and no grid fitted. The core plans it; each output is assembled here when
//! a read of the spool reaches it, its data joined lazily.

use std::collections::{BTreeSet, HashMap};

use dasrust_core::assemble::{Planned, collapse};
use dasrust_core::coords::Coord;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::build::{Input, get_coord_manager};
use dasrust_core::manager::{CoordManager, Entry};
use dasrust_core::plan::output::{Member, Mode};
use dasrust_core::plan::{concat, derived};
use dasrust_core::relation::Relation;
use dasrust_core::values::Num;
use dasrust_core::values::text::{py_list, py_repr};

use super::options::Conflict;
use super::output::{alike_units, ridden, same, trimmed};
use super::plan::{KINDS, Table};
use super::{attrs, grid};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::Data;
use crate::error::{Error, Result};
use crate::ids;
use crate::patch::Patch;
use crate::spool::{Planning, token};

/// The options of `Spool::concatenate`, dascore's defaults by `Default`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Concatenate {
    count: Option<usize>,
    conflict: Conflict,
    group: Option<Vec<String>>,
}

impl Concatenate {
    /// The most members of one output; without it every one of a kind.
    pub fn count(mut self, members: usize) -> Concatenate {
        self.count = Some(members);
        self
    }

    /// What an attr the members disagree on does.
    pub fn conflict(mut self, conflict: Conflict) -> Concatenate {
        self.conflict = conflict;
        self
    }

    /// The attrs whose values part members into separate outputs, instead of
    /// dascore's `patch_kind_attrs`.
    pub fn group<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Concatenate {
        self.group = Some(names.into_iter().map(Into::into).collect());
        self
    }
}

/// The plan joining a spool's rows along `dim`, as the bindings plan
/// `concatenate` over theirs, and the outputs' rows.
pub(super) fn planned(
    planning: Planning,
    dim: &str,
    options: &Concatenate,
) -> Result<(Planned, Relation)> {
    let Planning {
        over, residuals, ..
    } = planning;
    if options.count == Some(0) {
        let message = "The number of patches per concatenated output must be at least 1.";
        return Err(CoreError::text(Kind::Parameter, message).into());
    }
    let conflict = options.conflict.policy();
    let kinds: Vec<String> = KINDS.iter().map(|kind| kind.to_string()).collect();
    // a collapse's members join as segments of their outputs' runs
    let runs = match over.raw {
        true => over.index_runs(dim),
        false => HashMap::new(),
    };
    let args = concat::Args {
        name: dim,
        count: options.count,
        conflict,
        group: options.group.as_deref(),
        kind_names: &kinds,
        runs: &runs,
    };
    let mut units = Table::default();
    let plan = match over.raw {
        true => {
            let (rel, cands) = (
                collapse::numbered(&over.rel),
                collapse::numbered(&over.cands),
            );
            concat::plan(&rel, &cands, &args, &mut units)
        }
        false => concat::plan(&over.rel, &over.cands, &args, &mut units),
    };
    if let Some(why) = units.declined {
        return Err(Error::unmerged(why));
    }
    let plan = plan?;
    if plan.outputs.iter().any(|output| output.new_dim) {
        return Err(Error::NeedsDascore {
            why: "a concatenation along a new dimension is made only by dascore".into(),
        });
    }
    let stale = over.trimmed(&residuals);
    let rows = derived::outputs(
        (&over.rel, &over.parents()),
        &plan,
        dim,
        &stale,
        over.ranged.as_deref(),
        &token(),
        conflict,
    )?;
    let planned = Planned {
        mode: Mode::Concat,
        count: options.count,
        conflict,
        rows: over.rel,
        dim: dim.into(),
        raw: over.raw,
        ranged: over.ranged,
        origins: over.origins,
        restated: over.restated,
        stretches: vec![None; plan.outputs.len()],
        members: plan.members_by_output(),
    };
    Ok((planned, rows))
}

/// Output `output` of the plan, `member` making each member of a row of the
/// plan's.
pub(super) fn assembled(
    plan: &Planned,
    output: usize,
    member: impl Fn(&Member) -> Result<Patch>,
) -> Result<Patch> {
    let members = (plan.members[output].iter())
        .map(|m| trimmed(plan, m, &member(m)?))
        .collect::<Result<Vec<_>>>()?;
    alike_units(plan, &members)?;
    let dim = plan.dim.as_str();
    let coords = joined_coords(dim, &members)?;
    let held: Vec<_> = members.iter().map(Patch::attrs).collect();
    let attrs = attrs::settled(&held, plan.conflict, |parents| {
        ids::concatenated(parents, (dim, plan.count), plan.conflict)
    })?;
    let axis = members[0].coords().axis(dim)?;
    let parts: Vec<&Data> = members.iter().map(Patch::data).collect();
    let data = Data::joined(&parts, axis)?;
    Patch::new(data, coords, attrs.recorded("concatenate".into()))
}

/// The members' coordinates joined along `dim`, those off it carried where
/// every member that holds one holds it alike; refused where one is held
/// otherwise, or along `dim` by some alone. A private one is never refused:
/// off `dim` it is kept where every member holds it alike, as the inverse of
/// a transform needs it, and else it is left out.
fn joined_coords(dim: &str, members: &[Patch]) -> Result<CoordManager> {
    let first = members[0].coords();
    let mut names: Vec<&str> = (first.entries.iter())
        .map(|entry| entry.name.as_str())
        .collect();
    let others = members[1..].iter().flat_map(|p| &p.coords().entries);
    let others: BTreeSet<&str> = others
        .map(|entry| entry.name.as_str())
        .filter(|name| !names.contains(name))
        .collect();
    names.extend(others);
    let order: Vec<usize> = (0..members.len()).collect();
    let (mut inputs, mut unlike) = (vec![], vec![]);
    for name in names {
        let held = members.iter().filter_map(|p| p.coords().entry(name));
        let held: Vec<&Entry> = held.collect();
        let one = held[0].clone();
        let axis = one.dims.iter().position(|held| held == dim);
        let private = name.starts_with('_');
        let by_all = held.len() == members.len();
        let alike = held.iter().all(|other| {
            other.dims == one.dims && (axis.is_some() || same(&other.coord, &one.coord))
        });
        let coord = match axis {
            _ if name == dim => along(dim, members, &order)?,
            _ if private && (axis.is_some() || !alike || !by_all) => continue,
            _ if !alike || axis.is_some() && !by_all => {
                unlike.push(name);
                continue;
            }
            Some(axis) => ridden(&one, axis, members, &order)?,
            None => one.coord.clone(),
        };
        inputs.push(Input::of(&Entry { coord, ..one }));
    }
    if !unlike.is_empty() {
        unlike.sort_unstable();
        let message = format!(
            "Cannot concatenate along {}: the coordinates {} cannot be reconciled — the patches \
             hold different values, attach them to different dimensions, or some patch does not \
             state them. Drop them before concatenating.",
            py_repr(dim),
            py_list(&unlike)
        );
        return Err(CoreError::text(Kind::CoordMerge, message).into());
    }
    let dims = first.dims.clone();
    Ok(get_coord_manager(
        &inputs,
        Some(dims),
        None,
        &[],
        MAX_INDEX_RUNS,
    )?)
}

/// The members' labels along `dim` one after another: as the ranges they
/// are, where those lie in the members' order, else as labels.
fn along(dim: &str, members: &[Patch], order: &[usize]) -> Result<Coord> {
    let entry = members[0].coords().entry(dim).expect("the dimension");
    let mut firsts: Vec<Num> = vec![];
    for member in members {
        let Coord::Numeric(held) = member.coords().coord(dim)? else {
            return ridden(entry, 0, members, order);
        };
        for run in held.segments()? {
            firsts.push(run.min()?);
        }
    }
    if let Some(joined) = grid::ranged(dim, members)? {
        let down = joined.reverse_sorted()?;
        let ordered = |pair: &[Num]| match down {
            true => pair[0].ge(pair[1]),
            false => pair[0].le(pair[1]),
        };
        if firsts.windows(2).all(ordered) {
            return Ok(Coord::Numeric(joined));
        }
    }
    ridden(entry, 0, members, order)
}
