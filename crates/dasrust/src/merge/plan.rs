//! A merge's plan: the core's chunk planner over each group of a spool's
//! rows, as `chunk` plans them under the options given, whole stretches or
//! windows of them, and dascore's kind attrs and sampling tolerance. Units
//! are read by the core's table, and a member whose labels would be
//! converted is declined where its output is assembled.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::assemble;
use dasrust_core::assemble::frames::Taken;
use dasrust_core::assemble::over::Over;
use dasrust_core::error::{Error as CoreError, Kind, Result as CoreResult};
use dasrust_core::plan::along::{Origin, Units};
use dasrust_core::plan::chunk::{self, Args, Host, Length, PartInfo};
use dasrust_core::plan::output::Plan;
use dasrust_core::plan::report::{LabelKind, Tolerances};
use dasrust_core::plan::seams::Tolerance;
use dasrust_core::relation::Relation;
use dasrust_core::units::{self};
use dasrust_core::values::Column;

use super::Merge;
use super::groups::{groups, lone_labels, together};
use super::options::Resolved;
use super::windows::{Unread, Windows};
use super::words::own;
use crate::error::{Error, Result};
use crate::spool::{Planning, token};

/// dascore's `patch_kind_attrs`: attrs patches of one kind share, which a
/// merge never joins across.
pub const KINDS: [&str; 5] = [
    "acquisition_key",
    "data_category",
    "tag",
    "network",
    "station",
];

/// dascore's `sampling_group_tolerance`: steps further apart than this,
/// relatively, are never merged.
pub const SAMPLING_TOLERANCE: f64 = 0.05;

/// The plan merging a spool's rows along `dim`, as the bindings plan `chunk`
/// over theirs: its outputs, each one's members (rows of
/// the planning's relation) and its slice of its stretch's grid; and the
/// outputs' rows, as a spool of them presents them (`_output_records`).
pub(crate) fn planned(
    planning: Planning,
    dim: &str,
    (options, merge): (&Resolved, &Merge),
) -> Result<(assemble::Planned, Relation)> {
    // (the tolerances are refused before the windows, as dascore reads them)
    options.checked(dim)?;
    let windows = Windows::of(merge, dim)?;
    let Planning { mut frames, parent } = planning;
    frames.cut(dim, Taken::Exact)?;
    // windows cut a row with no step by its labels
    let labels = match windows {
        Some(_) => frames.labels(dim)?,
        None => HashMap::new(),
    };
    let stale = frames.stale();
    let mut over = frames.over;
    over.working = lone_labels(&over.working, dim);
    let trimmed: Vec<String> = stale.iter().cloned().collect();
    let groups = groups(&over, &parent, (dim, options.group.as_deref()), &trimmed)?;
    let args = Args {
        name: dim,
        merge: windows.is_none(),
        keep_partial: windows.as_ref().is_some_and(|w| w.keep_partial),
        align: windows.as_ref().is_some_and(|w| w.align),
        conflict: options.conflict,
        group: Some(&[]),
        kind_names: &[],
        max_drift: Some(options.drift(dim)),
        sampling_tolerance: SAMPLING_TOLERANCE,
        raise_missing: options.raise_missing,
        origins: &[],
        labels: &HashMap::new(),
        per_partition: windows.as_ref().is_some_and(|w| w.in_units),
        data_size: windows.as_ref().is_some_and(|w| w.data_size),
        samples: None,
        trimmed: &trimmed,
        fill: false,
    };
    let mut host = Plain {
        dim,
        options,
        windows: windows.as_ref(),
        tolerance: None,
        units: Table::default(),
    };
    let planned = each(&over, groups, labels, &args, &mut host);
    if let Some(why) = host.units.declined {
        return Err(Error::unmerged(why));
    }
    let plan = together(&over, dim, planned?).coalesced();
    Ok(over.planned(&plan, (dim, &stale), (None, options.conflict), &token())?)
}

/// Each group's plan, made of its rows as a spool of their own, beside them;
/// refused where no group feeds an output.
fn each(
    over: &Over<()>,
    groups: Vec<Vec<usize>>,
    mut labels: HashMap<usize, Column>,
    args: &Args<'_>,
    host: &mut Plain<'_>,
) -> CoreResult<Vec<(Vec<usize>, Plan)>> {
    let alone = groups.len() == 1;
    let named = (host.options.group.as_deref(), over.columns.as_slice());
    let (mut plans, mut fed) = (vec![], Ok(()));
    for rows in groups {
        let rel = match alone {
            true => over.working.clone(),
            false => Arc::new(over.working.take(&rows)),
        };
        let origins: Vec<Origin> = rows.iter().map(|&i| over.origins[i].clone()).collect();
        let read = |(k, i): (usize, &usize)| Some((k, labels.remove(i)?));
        let args = Args {
            origins: &origins,
            labels: &rows.iter().enumerate().filter_map(read).collect(),
            ..*args
        };
        let plan = chunk::plan(&rel, &over.columns, &args, host, &mut false);
        let said = |e| host.windows.iter().fold(e, |e, w| w.named(e));
        match plan.map_err(|e| own(said(e), &rel, named)) {
            Err(none) if none.kind == Kind::NoOutput => fed = fed.and(Err(none)),
            plan => plans.push((rows, plan?)),
        }
    }
    if plans.iter().all(|(_, plan)| plan.outputs.is_empty()) {
        fed?;
    }
    Ok(plans)
}

/// The planner's host without Python: dascore's defaults, and units read
/// by the core's table (`units`), so the planner groups a dimension's
/// units by what they reduce to and places their rows in one of them, as
/// dascore's planner does; a unit the core leaves to pint is declined, and
/// planning stops there. Converting a member's labels is assembly's, which
/// declines it (`output`).
struct Plain<'a> {
    dim: &'a str,
    options: &'a Resolved,
    windows: Option<&'a Windows>,
    /// The tolerance, once the planner has read it.
    tolerance: Option<Tolerance>,
    units: Table,
}

/// Units read by the core's table, and why the first it leaves to pint was
/// declined.
#[derive(Default)]
pub(super) struct Table {
    pub declined: Option<String>,
}

impl Table {
    fn decline(&mut self, why: String) -> CoreError {
        let error = CoreError::text(Kind::NotImplemented, why.clone());
        self.declined.get_or_insert(why);
        error
    }
}

impl Units for Plain<'_> {
    fn base(&mut self, unit: &str) -> CoreResult<String> {
        self.units.base(unit)
    }

    fn convert(&mut self, values: &[f64], from: &str, to: &str) -> CoreResult<Vec<f64>> {
        self.units.convert(values, from, to)
    }
}

impl Units for Table {
    fn base(&mut self, unit: &str) -> CoreResult<String> {
        match units::simplest(Some(unit)) {
            Some(base) => Ok(base.unwrap_or_default()),
            None => Err(self.decline(format!(
                "the members state the dimension in {unit:?}, which this crate cannot read"
            ))),
        }
    }

    fn convert(&mut self, values: &[f64], from: &str, to: &str) -> CoreResult<Vec<f64>> {
        match units::factors(Some(from), Some(to)) {
            Some(None) => Ok(values.to_vec()),
            Some(Some([mult, add, then])) => {
                let (mult, add, then) = (mult.float(), add.float(), then.float());
                Ok(values.iter().map(|x| (x * mult + add) * then).collect())
            }
            None => Err(self.decline(format!(
                "labels in {from:?} would be converted to {to:?}, which this crate cannot read"
            ))),
        }
    }
}

impl Tolerances for Plain<'_> {
    fn begin(&mut self) -> CoreResult<f64> {
        let (tolerance, max_shift) = self.options.checked(self.dim)?;
        self.tolerance = tolerance;
        Ok(max_shift)
    }

    /// A tolerance in steps, whatever the labels and their units.
    fn resolve(&mut self, _: LabelKind, _: Option<Option<&str>>) -> CoreResult<Option<Tolerance>> {
        Ok(self.tolerance)
    }
}

impl Host for Plain<'_> {
    /// Asked of a policy other than "raise", under which dascore converts
    /// members of several data units to the first one's.
    fn converted_dtype(&mut self, _: &str, from: &str, to: &str) -> CoreResult<Option<Arc<str>>> {
        Err(self
            .units
            .decline(format!("data in {from:?} would be converted to {to:?}")))
    }

    /// Asked only of dtypes the engine cannot read, which no patch here
    /// holds: numpy, which would read them, is not here.
    fn promoted_dtype(&mut self, _: &[Arc<str>], _: bool) -> CoreResult<Option<Arc<str>>> {
        Ok(None)
    }

    /// Asked only of a merge into windows.
    fn lengths(&mut self, part: &PartInfo<'_>) -> CoreResult<(Length, Option<Length>)> {
        let windows = self.windows.expect("whole stretches have no length");
        windows.lengths(self.dim, part).map_err(|e| match e {
            Unread::Refused(error) => error,
            Unread::Pint(why) => self.units.decline(why),
        })
    }
}
