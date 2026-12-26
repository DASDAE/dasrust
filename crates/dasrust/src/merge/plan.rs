//! A merge's plan: the core's chunk planner over a spool's rows, as `chunk`
//! plans them under the options given, whole stretches or windows of them,
//! and dascore's kind attrs and sampling tolerance. Units are read by the
//! core's table,
//! and a member whose labels would be converted is declined where its
//! output is assembled.

use std::collections::HashMap;
use std::sync::Arc;

use dasrust_core::assemble;
use dasrust_core::assemble::over::Over;
use dasrust_core::error::{Error as CoreError, Kind, Result as CoreResult};
use dasrust_core::plan::along::Units;
use dasrust_core::plan::cells::frame_columns;
use dasrust_core::plan::chunk::{self, Args, Host, Length, PartInfo};
use dasrust_core::plan::report::{LabelKind, Tolerances};
use dasrust_core::plan::seams::Tolerance;
use dasrust_core::relation::{CoordCol, Family, Relation};
use dasrust_core::units::{self};
use dasrust_core::values::text::py_repr;

use super::Merge;
use super::options::Resolved;
use super::windows::{Unread, Windows};
use crate::error::{Error, Result};
use crate::spool::{Held, Planning, Spool, Texts, token};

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
    frames.cut(dim, false)?;
    // windows cut a row with no step by its labels
    let labels = match windows {
        Some(_) => frames.labels(dim)?,
        None => HashMap::new(),
    };
    let stale = frames.stale();
    let over = frames.over;
    let trimmed: Vec<String> = stale.iter().cloned().collect();
    let (group, texts) = grouped(options.group.as_deref(), &over);
    let apart = match texts.is_empty() {
        true => vec![],
        false => told_apart(&over, &parent, (dim, &texts), &trimmed)?,
    };
    let kinds: Vec<String> = KINDS.iter().map(|k| k.to_string()).collect();
    let args = Args {
        name: dim,
        merge: windows.is_none(),
        keep_partial: windows.as_ref().is_some_and(|w| w.keep_partial),
        align: windows.as_ref().is_some_and(|w| w.align),
        conflict: options.conflict,
        group: group.as_deref(),
        kind_names: &kinds,
        apart: &apart,
        max_drift: options.drift(dim),
        sampling_tolerance: SAMPLING_TOLERANCE,
        raise_missing: options.raise_missing,
        origins: &over.origins,
        labels: &labels,
        per_partition: windows.as_ref().is_some_and(|w| w.in_units),
        data_size: windows.as_ref().is_some_and(|w| w.data_size),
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
    let planned = chunk::plan(&over.working, &over.cands, &args, &mut host, &mut false);
    if let Some(why) = host.units.declined {
        return Err(Error::unmerged(why));
    }
    let named = |e| windows.iter().fold(e, |e, w| w.named(e));
    let plan = planned.map_err(named)?.coalesced();
    Ok(over.planned(&plan, (dim, &stale), (None, options.conflict), &token())?)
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
        let held = |c: &CoordCol| (0..over.rel.len()).any(|i| c.held(i));
        cols.any(|c| (c.family == Family::Str && held(c)) || forgot(c))
    };
    let texts: Vec<String> = names.iter().filter(|x| text(x)).cloned().collect();
    let framed = (names.iter()).filter(|x| columns.contains(x) || !texts.contains(x));
    (Some(framed.cloned().collect()), texts)
}

/// A row's labels of a text coordinate; None where it holds none.
type Labels = Option<Arc<[Box<[u8]>]>>;

/// The rows of a merge along `dim` told apart by the labels of these text
/// coordinates, all of a row's as one, those holding none together: dense
/// codes, by row. `stale` names the dimensions a selection cuts.
fn told_apart(
    over: &Over<()>,
    parent: &Spool,
    (dim, names): (&str, &[String]),
    stale: &[String],
) -> Result<Vec<i64>> {
    let rel = &over.rel;
    let along =
        |col: &CoordCol, i: usize| col.held(i) && col.dims.value(i).split(',').any(|d| d == dim);
    let mut coords: Vec<(&str, Vec<&CoordCol>)> = vec![];
    for name in names {
        let cols: Vec<&CoordCol> = rel.coords_named(name).collect();
        if (cols.iter()).any(|c| (0..rel.len()).any(|i| along(c, i))) {
            return Err(ungrouped(name, &format!("lies along {}", py_repr(dim))));
        }
        coords.push((name, cols));
    }
    // the members of a collapse's rows are cut by where each lies in its
    // output
    let apart = if over.raw { stale } else { &[] };
    let mut texts = Texts::of(parent, rel, apart);
    let mut codes = HashMap::new();
    let mut out = vec![];
    for i in 0..rel.len() {
        let mut key: Vec<Labels> = vec![];
        // (one without the dimension is refused or left out, by its policy)
        let merged = rel.coords_named(dim).any(|c| c.held(i));
        for (name, cols) in coords.iter().filter(|_| merged) {
            key.push(match texts.get((name, cols), i)? {
                Held::None => None,
                Held::One(label) => Some([label.as_bytes().into()].into()),
                Held::Text(text) => Some(text.labels.clone()),
                Held::Numbers => return Err(ungrouped(name, "holds no text")),
            });
        }
        let next = codes.len() as i64;
        out.push(*codes.entry(key).or_insert(next));
    }
    Ok(out)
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
