//! A merge's plan: the core's chunk planner over a spool's rows, as `chunk`
//! plans them under the options given, whole stretches or windows of them,
//! and dascore's kind attrs and sampling tolerance. Units are read by the
//! core's table,
//! and a member whose labels would be converted is declined where its
//! output is assembled.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use dasrust_core::assemble::over::Over;
use dasrust_core::assemble::{self, collapse};
use dasrust_core::coords::Coord;
use dasrust_core::error::{Error as CoreError, Kind, Result as CoreResult};
use dasrust_core::plan::along::Units;
use dasrust_core::plan::cells::frame_columns;
use dasrust_core::plan::chunk::{self, Args, Host, Length, PartInfo};
use dasrust_core::plan::derived;
use dasrust_core::plan::labels::stepless_rows;
use dasrust_core::plan::output::{Member, Mode};
use dasrust_core::plan::report::{LabelKind, Tolerances};
use dasrust_core::plan::seams::Tolerance;
use dasrust_core::relation::defs::RunRow;
use dasrust_core::relation::{CoordCol, Family, Relation};
use dasrust_core::units::{self, registry::Reads};
use dasrust_core::values::Column;
use dasrust_core::values::text::py_repr;

use super::Merge;
use super::options::Resolved;
use super::windows::{Unread, Windows};
use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::spool::{Planning, Spool, Stated, stated, token};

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
/// outputs' rows, as a spool of them presents them (`_output_records`); and
/// how far each one's grid moves labels at most, in steps. A selection by
/// samples resolves against each whole patch, so its rows are not cut where
/// planning joins them.
pub(crate) fn planned(
    planning: Planning,
    dim: &str,
    (options, merge): (&Resolved, &Merge),
) -> Result<(assemble::Planned, Relation, Vec<f64>)> {
    // (the tolerances are refused before the windows, as dascore reads them)
    options.checked(dim)?;
    let windows = Windows::of(merge, dim)?;
    let Planning {
        over,
        residuals,
        runs,
        parent,
    } = planning;
    let labels = match windows {
        Some(_) => unstepped(&over, &parent, dim, (!residuals.local(), &runs))?,
        None => HashMap::new(),
    };
    let stale: Vec<String> = over.trimmed(&residuals).into_iter().collect();
    let (group, texts) = grouped(options.group.as_deref(), &over);
    let apart = match texts.is_empty() {
        true => vec![],
        false => told_apart(&over, &parent, (dim, &texts), &stale)?,
    };
    let kinds: Vec<String> = KINDS.iter().map(|k| k.to_string()).collect();
    let args = Args {
        name: dim,
        merge: windows.is_none(),
        keep_partial: windows.as_ref().is_some_and(|w| w.keep_partial),
        conflict: options.conflict,
        group: group.as_deref(),
        kind_names: &kinds,
        apart: &apart,
        max_drift: options.max_drift,
        sampling_tolerance: SAMPLING_TOLERANCE,
        raise_missing: options.raise_missing,
        starts: &over.starts,
        runs: &runs,
        labels: &labels,
        cut: !residuals.local(),
        per_partition: windows.as_ref().is_some_and(|w| w.in_units),
        data_size: windows.as_ref().is_some_and(|w| w.data_size),
        trimmed: &stale,
        fill: false,
    };
    let mut host = Plain {
        dim,
        options,
        windows: windows.as_ref(),
        tolerance: None,
        declined: None,
    };
    // a collapse's members are planned by position, as a frame of members
    // carries no row ids of its own
    let planned = match over.raw {
        true => {
            let (rel, cands) = (
                collapse::numbered(&over.rel),
                collapse::numbered(&over.cands),
            );
            chunk::plan(&rel, &cands, &args, &mut host, &mut false)
        }
        false => chunk::plan(&over.rel, &over.cands, &args, &mut host, &mut false),
    };
    if let Some(why) = host.declined {
        return Err(Error::unmerged(why));
    }
    let named = |e| windows.iter().fold(e, |e, w| w.named(e));
    let plan = planned.map_err(named)?;
    // (of each run, where a row holds several the plan reads as one)
    let shifts = plan.grouped().into_iter().map(furthest).collect();
    let plan = plan.coalesced();
    let stale: HashSet<String> = stale.into_iter().collect();
    let ranged = over.ranged.as_deref();
    let parents = over.parents();
    let rows = derived::outputs(
        (&over.rel, &parents),
        &plan,
        dim,
        &stale,
        ranged,
        &token(),
        options.conflict,
    )?;
    let planned = assemble::Planned {
        mode: Mode::Chunk,
        count: None,
        conflict: options.conflict,
        rows: over.rel,
        dim: dim.to_string(),
        raw: over.raw,
        ranged: over.ranged,
        origins: over.origins,
        restated: over.restated,
        stretches: plan.outputs.iter().map(|o| o.stretch.clone()).collect(),
        members: plan.members_by_output(),
    };
    Ok((planned, rows, shifts))
}

/// How far an output's grid moves its members' labels at most, in steps.
fn furthest(members: Vec<&Member>) -> f64 {
    let moved = members.iter().filter_map(|m| m.record.map(|r| r.shift));
    moved.fold(0.0, f64::max)
}

/// The labels of the rows that state no step along `dim`, which a window is
/// cut by: of each member, as it is read. Text has none, and the planner
/// refuses it.
fn unstepped(
    over: &Over<()>,
    parent: &Spool,
    dim: &str,
    (cut, runs): (bool, &HashMap<usize, Vec<RunRow>>),
) -> Result<HashMap<usize, Column>> {
    let rows = stepless_rows(&over.rel, dim, cut, runs);
    let read = |row| {
        let member = parent.member(&over.rel, row)?;
        let held = member.coords().coord(dim)?.numeric();
        held.map(|held| Ok((row, held.labels()?.clone())))
            .transpose()
    };
    rows.into_iter()
        .filter_map(|row| read(row).transpose())
        .collect()
}

/// The names a merge groups by: those the planner takes (the frame's
/// columns, and names it refuses), and the text coordinates among them, or
/// those of a range a plan forgot, whose members tell.
fn grouped(names: Option<&[String]>, over: &Over<()>) -> (Option<Vec<String>>, Vec<String>) {
    let Some(names) = names else {
        return (None, vec![]);
    };
    let columns = frame_columns(&over.rel, &over.cands);
    let forgot = |c: &CoordCol| (0..over.rel.len()).any(|i| c.held(i) && c.lo.is_null(i));
    let text = |name: &String| {
        let mut cols = over.rel.coords_named(name);
        cols.any(|c| c.family == Family::Str || forgot(c))
    };
    let texts: Vec<String> = names.iter().filter(|x| text(x)).cloned().collect();
    let framed = (names.iter()).filter(|x| columns.contains(x) || !texts.contains(x));
    (Some(framed.cloned().collect()), texts)
}

/// A row's labels of a text coordinate; None where it holds none.
type Labels = Option<Arc<[Box<[u8]>]>>;

/// The rows of a merge along `dim` told apart by the labels of these text
/// coordinates, all of a row's as one, those holding none together: dense
/// codes, by row. A row's labels are read from its member where its
/// envelope does not state them, once for the rows of one definition that
/// no selection cuts (`stale` names the dimensions one does).
fn told_apart(
    over: &Over<()>,
    parent: &Spool,
    (dim, names): (&str, &[String]),
    stale: &[String],
) -> Result<Vec<i64>> {
    let rel = &over.rel;
    let along = |col: &CoordCol, i: usize, on: &dyn Fn(&str) -> bool| {
        col.held(i) && col.dims.value(i).split(',').any(on)
    };
    let mut coords: Vec<(&str, Vec<&CoordCol>)> = vec![];
    for name in names {
        let cols: Vec<&CoordCol> = rel.coords_named(name).collect();
        if (cols.iter()).any(|c| (0..rel.len()).any(|i| along(c, i, &|d| d == dim))) {
            return Err(ungrouped(name, &format!("lies along {}", py_repr(dim))));
        }
        coords.push((name, cols));
    }
    let mut whole: HashMap<u32, Labels> = HashMap::new();
    let mut codes = HashMap::new();
    let mut out = vec![];
    for i in 0..rel.len() {
        let mut member = None;
        let mut key: Vec<Labels> = vec![];
        // (one without the dimension is refused or left out, by its policy)
        let merged = rel.coords_named(dim).any(|c| c.held(i));
        for (name, cols) in coords.iter().filter(|_| merged) {
            let col = match stated(cols, i) {
                Stated::None => {
                    key.push(None);
                    continue;
                }
                Stated::One(label) => {
                    key.push(Some([label.as_bytes().into()].into()));
                    continue;
                }
                Stated::Unknown(col) => col,
            };
            let def = col.def.value(i);
            let cut = along(col, i, &|d| stale.iter().any(|s| s == d));
            let shared = !over.raw && !cut && rel.defs.get(def).data_id().is_some();
            if let Some(labels) = whole.get(&def).filter(|_| shared) {
                key.push(labels.clone());
                continue;
            }
            let made = match &mut member {
                Some(made) => made,
                None => member.insert(parent.member(rel, i)?),
            };
            let labels = labels_of(made, name)?;
            if shared {
                whole.insert(def, labels.clone());
            }
            key.push(labels);
        }
        let next = codes.len() as i64;
        out.push(*codes.entry(key).or_insert(next));
    }
    Ok(out)
}

/// A member's labels of a text coordinate; those all alike as one, as an
/// envelope states them (how many there are, its other dimensions tell).
fn labels_of(member: &Patch, name: &str) -> Result<Labels> {
    let labels = match member.coords().entry(name).map(|e| &e.coord) {
        None => return Ok(None),
        Some(Coord::Text(text)) => text.values(),
        Some(Coord::Numeric(_)) => return Err(ungrouped(name, "holds no text")),
    };
    let alike = labels.windows(2).all(|pair| pair[0] == pair[1]);
    let count = if alike {
        labels.len().min(1)
    } else {
        labels.len()
    };
    Ok(Some(labels[..count].into()))
}

/// The refusal of a coordinate no merge groups by.
fn ungrouped(name: &str, why: &str) -> Error {
    let message = format!(
        "Cannot group by the coordinate {}, which {why}.",
        py_repr(name)
    );
    CoreError::text(Kind::InvalidSpoolQuery, message).into()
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
    declined: Option<String>,
}

impl Plain<'_> {
    fn decline(&mut self, why: String) -> CoreError {
        let error = CoreError::text(Kind::NotImplemented, why.clone());
        self.declined.get_or_insert(why);
        error
    }
}

impl Units for Plain<'_> {
    fn base(&mut self, unit: &str) -> CoreResult<String> {
        match units::simplest(Some(unit), &mut Reads::default()) {
            Some(base) => Ok(base.unwrap_or_default()),
            None => Err(self.decline(format!(
                "the members state the dimension in {unit:?}, which this crate cannot read"
            ))),
        }
    }

    fn convert(&mut self, values: &[f64], from: &str, to: &str) -> CoreResult<Vec<f64>> {
        match units::factors(Some(from), Some(to), &mut Reads::default()) {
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
        Err(self.decline(format!("data in {from:?} would be converted to {to:?}")))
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
            Unread::Pint(why) => self.decline(why),
        })
    }
}
