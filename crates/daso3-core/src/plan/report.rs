//! Gap and coverage reports (`chunk_plan.build_gap_frame`,
//! `build_coverage_frame`): the rows a spool presents, cut into the cells
//! `chunk` would plan, each cell's seams judged as `chunk` judges them; a
//! gap is each seam that opens a stretch.

use super::along::{self, Item, Origin, Read, Units};
use super::cells::{Key, cell_codes_of, ngroup, structure, values};
use super::kinds;
use super::seams::{GAP, SeamInput, Tolerance, seams};
use crate::coords::lattice::Label;
use crate::error::{Arg, Error, Kind, Result};
use crate::relation::{Family, Relation};
use crate::values::NumError;
use crate::values::text::{pd_time, py_float, py_repr};

/// The numpy kind a dimension's envelopes are held in, which decides the
/// dtype a tolerance or a length is read in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelKind {
    /// `datetime64[ns]`.
    Instant,
    /// `timedelta64[ns]`.
    Duration,
    /// `int64`.
    Int,
    /// `float64`.
    Float,
}

impl LabelKind {
    /// The kind of a family's envelopes; numbers counted in ticks are ints.
    pub fn of(family: Family, ticks: bool) -> LabelKind {
        match family {
            Family::Time => LabelKind::Instant,
            Family::Dur => LabelKind::Duration,
            _ if ticks => LabelKind::Int,
            _ => LabelKind::Float,
        }
    }

    pub fn is_time(self) -> bool {
        matches!(self, LabelKind::Instant | LabelKind::Duration)
    }

    /// numpy's name for the kind's dtype.
    pub fn dtype(self) -> &'static str {
        match self {
            LabelKind::Instant => "datetime64[ns]",
            LabelKind::Duration => "timedelta64[ns]",
            LabelKind::Int => "int64",
            LabelKind::Float => "float64",
        }
    }
}

/// What resolves a tolerance in one cell's own units, which needs pint.
pub trait Tolerances {
    /// Read the tolerance and `max_shift` the caller gave, once the
    /// relation is ready; the seam slack in steps.
    fn begin(&mut self) -> Result<f64>;
    /// The tolerance for a cell whose envelopes are of `kind` in `units`
    /// (None for none, `Some(None)` where the frame has no units column at
    /// all).
    fn resolve(
        &mut self,
        kind: LabelKind,
        units: Option<Option<&str>>,
    ) -> Result<Option<Tolerance>>;
}

/// How a report groups and judges rows.
pub struct Args<'a> {
    pub name: &'a str,
    /// The group names given, or None for the config's kind names.
    pub group: Option<&'a [String]>,
    pub kind_names: &'a [String],
    pub sampling_tolerance: f64,
    /// `on_missing_dim` is "raise"; None where it is neither policy.
    pub raise_missing: Option<bool>,
    /// The frame keeps the dimension's untrimmed envelopes.
    pub enveloped: bool,
    /// Runs read from the sources of rows whose definitions the index
    /// stores without them, by row.
    pub runs: &'a std::collections::HashMap<usize, Vec<crate::relation::defs::RunRow>>,
}

/// A report's numbers in a cell: whole ticks, or floats.
#[derive(Clone, Debug, PartialEq)]
pub enum Labels {
    Ticks(Vec<i64>),
    Floats(Vec<f64>),
}

/// One cell of a report.
#[derive(Clone, Debug)]
pub struct Cell {
    pub group_id: i64,
    /// The family its rows hold the dimension in.
    pub family: Family,
    /// Its rows, as relation positions in the frame's order.
    pub rows: Vec<usize>,
    /// Its labels count integers in ticks, which a float frame holds.
    pub int_ticks: bool,
    pub gap_min: Labels,
    pub gap_max: Labels,
    /// The step of the row opening each gap: ticks, or a float.
    pub gap_step: Vec<f64>,
    pub gap_step_ticks: Vec<Option<i64>>,
    pub missing: Vec<f64>,
    /// The cell's envelope as the frame states it, and its middle step.
    pub low: f64,
    pub high: f64,
    pub low_ticks: Option<i64>,
    pub high_ticks: Option<i64>,
    pub step: f64,
    pub step_ticks: Option<i64>,
}

/// A report over a relation.
#[derive(Clone, Debug)]
pub struct Report {
    /// The columns each gap row carries, as the frame names them.
    pub carried: Vec<String>,
    /// Each relation row's units of the dimension, re-spelled one per
    /// dimensionality.
    pub units: Vec<Option<std::sync::Arc<str>>>,
    pub cells: Vec<Cell>,
}

impl Cell {
    /// How many gaps it opens.
    pub fn gap_count(&self) -> usize {
        self.missing.len()
    }

    /// The size of its `k`th gap, in ticks where its numbers are: times
    /// past an i64 refused as numpy refuses them, integers wrapped as it
    /// wraps them.
    pub fn gap_size(&self, k: usize) -> Result<(Option<i64>, f64)> {
        match (&self.gap_min, &self.gap_max) {
            (Labels::Ticks(a), Labels::Ticks(b)) => {
                let kind = match self.family {
                    Family::Time => Some("datetime64"),
                    Family::Dur => Some("timedelta64"),
                    _ => None,
                };
                let size = match kind {
                    Some(kind) => b[k].checked_sub(a[k]).ok_or(NumError::TimeArithmetic {
                        op: "subtract",
                        a: kind,
                        b: kind,
                    })?,
                    None => b[k].wrapping_sub(a[k]),
                };
                Ok((Some(size), size as f64))
            }
            (Labels::Floats(a), Labels::Floats(b)) => Ok((None, b[k] - a[k])),
            _ => unreachable!("a cell's ends are of one kind"),
        }
    }

    /// Its gaps' total size in ticks, where its numbers are ticks.
    pub fn tick_total(&self) -> Result<Option<i64>> {
        if !matches!(self.gap_min, Labels::Ticks(_)) {
            return Ok(None);
        }
        let mut sum = 0i64;
        for k in 0..self.gap_count() {
            sum = sum.wrapping_add(self.gap_size(k)?.0.expect("ticks"));
        }
        Ok(Some(sum))
    }
}

impl Report {
    /// Each gap as the gap frame orders them, by cell then lower edge: its
    /// cell and its place there.
    pub fn gaps(&self) -> Vec<(usize, usize)> {
        let mut out = vec![];
        for (c, cell) in self.cells.iter().enumerate() {
            out.extend((0..cell.gap_count()).map(|k| (c, k)));
        }
        out
    }
}

/// The group names a plan or report partitions by: given names must be
/// frame columns; the config's are kept where they are (`_resolve_group_attrs`).
pub fn group_names(
    group: Option<&[String]>,
    kind: &[String],
    columns: &[String],
) -> Result<Vec<String>> {
    let mut out: Vec<String> = vec![];
    match group {
        Some(given) => {
            let missing: Vec<&String> = given.iter().filter(|x| !columns.contains(x)).collect();
            if !missing.is_empty() {
                let listed: Vec<String> = missing.iter().map(|x| py_repr(x)).collect();
                return Err(Error::text(
                    Kind::InvalidSpoolQuery,
                    format!(
                        "group attribute(s) [{}] do not exist on any patch in the spool.",
                        listed.join(", ")
                    ),
                ));
            }
            for x in given {
                if !out.contains(x) {
                    out.push(x.clone());
                }
            }
        }
        None => {
            for x in kind.iter().filter(|x| columns.contains(x)) {
                if !out.contains(x) {
                    out.push(x.clone());
                }
            }
        }
    }
    Ok(out)
}

/// The planner's rows with their steps, lone samples planned at their
/// cell's step (`_adopt_lone_steps`): each item's step, and whether it was
/// adopted.
pub fn adopt(items: &[Item], cells: &[i64]) -> (Vec<f64>, Vec<bool>) {
    let mut steps: Vec<f64> = items.iter().map(|x| x.env.step).collect();
    let mut adopted = vec![false; items.len()];
    if !steps.iter().any(|x| x.is_nan()) {
        return (steps, adopted);
    }
    let n = cells.iter().map(|&c| c + 1).max().unwrap_or(0) as usize;
    let mut stated: Vec<Vec<f64>> = vec![vec![]; n];
    for (k, &c) in cells.iter().enumerate() {
        if !steps[k].is_nan() {
            stated[c as usize].push(steps[k]);
        }
    }
    let median: Vec<f64> = stated
        .into_iter()
        .map(|mut v| {
            if v.is_empty() {
                return f64::NAN;
            }
            v.sort_by(|a, b| a.order(*b));
            let m = v.len();
            if m % 2 == 1 {
                v[m / 2]
            } else {
                (v[m / 2 - 1] + v[m / 2]) / 2.0
            }
        })
        .collect();
    for (k, &c) in cells.iter().enumerate() {
        if steps[k].is_nan() && !median[c as usize].is_nan() {
            steps[k] = median[c as usize];
            adopted[k] = true;
        }
    }
    (steps, adopted)
}

/// Each item's cell label, as dense codes in order of first appearance:
/// its kind, structure and sampling (`_cell_labels`).
pub fn cell_labels<T: Label>(
    rel: &Relation,
    read: &Read,
    items: &[Item],
    group: &[String],
    sampling_tolerance: f64,
) -> Vec<i64> {
    let positions: Vec<usize> = items.iter().map(|x| x.pos).collect();
    let group_values: Vec<Vec<Key>> = group.iter().map(|g| values(rel, g, false)).collect();
    let kinds: Vec<Vec<Key>> = positions
        .iter()
        .map(|&i| group_values.iter().map(|v| v[i].clone()).collect())
        .collect();
    let kind = ngroup(&kinds);
    let mut keys = structure(rel, read, &positions);
    for (k, key) in keys.iter_mut().enumerate() {
        key.insert(0, Key::Ticks(kind[k], false));
    }
    let base = ngroup(&keys);
    let step: Vec<f64> = items.iter().map(|x| to_float(read, x.env.step)).collect();
    let start: Vec<T> = items.iter().map(|x| along::ends::<T>(&x.env).0).collect();
    let stop: Vec<T> = items.iter().map(|x| along::ends::<T>(&x.env).1).collect();
    cell_codes_of(&base, &step, &start, &stop, sampling_tolerance)
}

/// A step as dascore's `to_float` gives it: seconds for times.
fn to_float(read: &Read, step: f64) -> f64 {
    match read.family {
        Some(Family::Time | Family::Dur) => step / 1e9,
        _ => step,
    }
}

/// The relation's gaps and coverage along a dimension, by cell.
pub fn report(
    rel: &Relation,
    cands: &Relation,
    args: &Args<'_>,
    units: &mut dyn Units,
    tolerances: &mut dyn Tolerances,
) -> Result<Report> {
    let columns = super::cells::frame_columns(rel, cands);
    let group = group_names(args.group, args.kind_names, &columns)?;
    let name = args.name;
    if !columns.iter().any(|x| *x == format!("{name}_min")) {
        let dims = dims_of_columns(&columns);
        let missing: Vec<String> = ["_max", "_min", "_step"]
            .iter()
            .map(|e| py_repr(&format!("{name}{e}")))
            .collect();
        return Err(Error::parameter(format!(
            "Cannot report on {}: no [{}] in the relation. Valid dimensions or columns are {}.",
            py_repr(name),
            missing.join(", "),
            dims
        )));
    }
    let emitted = [
        "span",
        "gap_total",
        "gap_size",
        "covered",
        "coverage",
        "missing",
        "group_id",
    ];
    let mut collide: Vec<String> = group
        .iter()
        .filter(|g| {
            emitted.contains(&g.as_str())
                || [
                    format!("{name}_min"),
                    format!("{name}_max"),
                    format!("{name}_step"),
                ]
                .contains(g)
        })
        .cloned()
        .collect();
    collide.sort();
    if !collide.is_empty() {
        let listed: Vec<String> = collide.iter().map(|x| py_repr(x)).collect();
        return Err(Error::parameter(format!(
            "Cannot group a report by [{}]: the name(s) collide with the columns the report emits.",
            listed.join(", ")
        )));
    }
    let Some(raise) = args.raise_missing else {
        let template = "on_missing_dim must be 'raise' or 'drop', got {!r}";
        return Err(Error::new(Kind::Parameter, template, vec![Arg::Input(0)]));
    };
    let present: Vec<usize> = (0..rel.len())
        .filter(|&i| !rel.rows.emptied.value(i))
        .collect();
    // a frame keeping its untrimmed envelopes states where each row starts
    let origin = match args.enveloped {
        true => Origin::Source,
        false => Origin::Unknown,
    };
    let origins = vec![origin; rel.len()];
    let read = along::prepared(rel, name, &origins, units, &present)?;
    let rows = along::usable(rel, &read, &present, raise, "dimension", "gap reporting")?;
    // each kind's rows report as a spool of their own
    let mut passes = vec![];
    for part in kinds::parts(rel, &rows) {
        let own = match read.family {
            None if !part.is_empty() => along::prepared(rel, name, &origins, units, &part)?,
            _ => read.clone(),
        };
        passes.push((own, part));
    }
    let mut carried: Vec<String> = group
        .iter()
        .filter(|g| columns.contains(g))
        .cloned()
        .collect();
    // the frame has a units column for a coordinate some row holds
    let held = cands
        .coords_named(name)
        .any(|c| (0..cands.len()).any(|i| c.held(i)));
    let mut extras = vec!["dims".to_string()];
    if held {
        extras.push(format!("{name}_units"));
    }
    for extra in extras {
        if !carried.contains(&extra) {
            carried.push(extra);
        }
    }
    let max_shift = tolerances.begin()?;
    let mut out = Report {
        carried,
        units: read.units.clone(),
        cells: vec![],
    };
    for (read, kept) in &passes {
        for &i in kept {
            out.units[i] = read.units[i].clone();
        }
        let from = out.cells.len() as i64;
        let at = Pass {
            group: &group,
            carried: &out.carried,
            max_shift,
        };
        let cells = cells(rel, read, kept, &at, args, units, tolerances)?;
        out.cells.extend(cells.into_iter().map(|c| Cell {
            group_id: c.group_id + from,
            ..c
        }));
    }
    Ok(out)
}

/// What the cells of each family share.
struct Pass<'a> {
    group: &'a [String],
    carried: &'a [String],
    max_shift: f64,
}

/// The cells of rows holding the dimension in one family, numbered from 0.
fn cells(
    rel: &Relation,
    read: &Read,
    rows: &[usize],
    at: &Pass<'_>,
    args: &Args<'_>,
    units: &mut dyn Units,
    tolerances: &mut dyn Tolerances,
) -> Result<Vec<Cell>> {
    let group = at.group;
    let cutting = along::Cutting {
        cut: true,
        modified: false,
        read: args.runs,
    };
    let items = along::items(rel, read, rows, &cutting, units)?;
    if items.is_empty() {
        return Ok(vec![]);
    }
    let ticks = matches!(read.family, Some(Family::Time | Family::Dur));
    let codes = if ticks {
        cell_labels::<i64>(rel, read, &items, group, args.sampling_tolerance)
    } else {
        cell_labels::<f64>(rel, read, &items, group, args.sampling_tolerance)
    };
    let (steps, _) = adopt(&items, &codes);
    // cells by their least envelope, then what they state
    let n_cells = codes.iter().map(|&c| c + 1).max().unwrap_or(0) as usize;
    let mut members: Vec<Vec<usize>> = vec![vec![]; n_cells];
    for (k, &c) in codes.iter().enumerate() {
        members[c as usize].push(k);
    }
    let stated: Vec<Vec<String>> = members
        .iter()
        .map(|m| stated_text(rel, read, at.carried, items[m[0]].pos))
        .collect();
    // times compare in ticks, which a float would round
    let least = |m: &Vec<usize>| -> (Option<i64>, f64) {
        let ticks = m
            .iter()
            .filter_map(|&k| items[k].env.ticks.map(|t| t.0))
            .min();
        let float = m.iter().map(|&k| items[k].env.lo).fold(f64::NAN, f64::min);
        (ticks, float)
    };
    let mins: Vec<(Option<i64>, f64)> = members.iter().map(least).collect();
    let mut order: Vec<usize> = (0..n_cells).collect();
    order.sort_by(|&a, &b| {
        let by_min = match (mins[a].0, mins[b].0) {
            (Some(x), Some(y)) => x.cmp(&y),
            _ => mins[a].1.order(mins[b].1),
        };
        by_min.then_with(|| stated[a].cmp(&stated[b]))
    });
    let mut out = vec![];
    for (group_id, &c) in order.iter().enumerate() {
        out.push(judge(
            read,
            &items,
            &members[c],
            &steps,
            at.max_shift,
            tolerances,
            group_id as i64,
        )?);
    }
    Ok(out)
}

/// The dimension names a frame's columns state (`get_dim_names_from_columns`).
fn dims_of_columns(columns: &[String]) -> String {
    let mut names: Vec<String> = columns
        .iter()
        .filter_map(|c| c.strip_suffix("_min"))
        .filter(|c| columns.contains(&format!("{c}_max")))
        .map(py_repr)
        .collect();
    names.sort();
    names.dedup();
    format!("[{}]", names.join(", "))
}

/// The carried values of a row as `str` gives them of the frame's
/// cells, which order cells sharing a least envelope.
fn stated_text(rel: &Relation, read: &Read, carried: &[String], i: usize) -> Vec<String> {
    carried
        .iter()
        .map(|c| {
            // a units column holds None where none is stated
            if *c == format!("{}_units", read.name) {
                return read.units[i].as_deref().unwrap_or("None").to_string();
            }
            shown_text(rel, c, i)
        })
        .collect()
}

/// A frame cell as `str` gives it: missing text is "", a missing number
/// NaN, as the frame holds them.
fn shown_text(rel: &Relation, name: &str, i: usize) -> String {
    use crate::relation::AttrValues;
    use arrow_array::Array;
    let r = &rel.rows;
    if name == "dims" {
        return if r.dims.is_valid(i) {
            r.dims.value(i).to_string()
        } else {
            "None".into()
        };
    }
    let parts: Vec<_> = rel.attrs_named(name).collect();
    if parts.is_empty()
        && let Some(shown) = envelope_text(rel, name, i)
    {
        return shown;
    }
    for a in &parts {
        if a.values.is_valid(i) {
            return match &a.values {
                AttrValues::Str(v) => v.value(i).to_string(),
                AttrValues::Num(v) => py_float(v.value(i)),
                AttrValues::Bool(v) => if v.value(i) { "True" } else { "False" }.into(),
                AttrValues::Ticks(v) => pd_time(v.value(i), a.kind == crate::relation::Kind::Dur),
            };
        }
    }
    match parts.as_slice() {
        [one] if matches!(one.values, AttrValues::Str(_)) => String::new(),
        [one] if matches!(one.values, AttrValues::Bool(_)) => "<NA>".into(),
        [one] if matches!(one.values, AttrValues::Ticks(_)) => "NaT".into(),
        _ => "nan".into(),
    }
}

/// An envelope column (`distance_min`) at a row as `str` gives it, NaN
/// (NaT for times) where the row holds none; None for a name no
/// coordinate's envelope.
fn envelope_text(rel: &Relation, column: &str, i: usize) -> Option<String> {
    use crate::relation::Bounds;
    let (name, end) = ["_min", "_max", "_step"]
        .iter()
        .find_map(|e| column.strip_suffix(e).map(|n| (n, *e)))?;
    let first = rel.coords_named(name).next()?;
    let missing = match first.family {
        Family::Time | Family::Dur => "NaT",
        _ => "nan",
    };
    let Some(col) = rel.coords_named(name).find(|c| c.held(i)) else {
        return Some(missing.into());
    };
    let b = match end {
        "_min" => &col.lo,
        "_max" => &col.hi,
        _ => &col.step,
    };
    // a step of times is a duration
    let duration = col.family == Family::Dur || end == "_step";
    Some(match b {
        _ if b.is_null(i) => missing.into(),
        Bounds::Num(a) => py_float(a.value(i)),
        Bounds::Ticks(a) => pd_time(a.value(i), duration),
        Bounds::Str(a) => a.value(i).to_string(),
    })
}

/// One cell's seams and envelope.
fn judge(
    read: &Read,
    items: &[Item],
    sub: &[usize],
    steps: &[f64],
    max_shift: f64,
    tolerances: &mut dyn Tolerances,
    group_id: i64,
) -> Result<Cell> {
    let family = read.family.expect("a cell holds envelopes");
    let positions: Vec<usize> = sub.iter().map(|&k| items[k].pos).collect();
    let int_ticks = family == Family::Num && along::counts_ticks(read, &positions);
    let kind = LabelKind::of(family, false);
    let first_units = read.units[items[sub[0]].pos].as_deref();
    let tolerance = tolerances.resolve(kind, Some(first_units))?;
    let ticks = matches!(family, Family::Time | Family::Dur) || int_ticks;
    let mut cell = if ticks {
        judge_as::<i64>(read, items, sub, steps, max_shift, tolerance)?
    } else {
        judge_as::<f64>(read, items, sub, steps, max_shift, tolerance)?
    };
    cell.group_id = group_id;
    cell.family = family;
    cell.int_ticks = int_ticks;
    cell.rows = positions;
    Ok(cell)
}

fn judge_as<T: Label>(
    read: &Read,
    items: &[Item],
    sub: &[usize],
    steps: &[f64],
    max_shift: f64,
    tolerance: Option<Tolerance>,
) -> Result<Cell> {
    let m = sub.len();
    let low: Vec<T> = sub
        .iter()
        .map(|&k| along::ends::<T>(&items[k].env).0)
        .collect();
    let high: Vec<T> = sub
        .iter()
        .map(|&k| along::ends::<T>(&items[k].env).1)
        .collect();
    let cell_steps: Vec<f64> = sub.iter().map(|&k| steps[k]).collect();
    let known: Vec<bool> = sub.iter().map(|&k| !items[k].modified).collect();
    let positions: Vec<usize> = sub.iter().map(|&k| items[k].pos).collect();
    let firsts: Vec<_> = sub.iter().map(|&k| items[k].source).collect();
    let stated: Vec<Option<i64>> = sub
        .iter()
        .map(|&k| items[k].env.ticks.and_then(|t| t.2))
        .collect();
    let lattice = along::lattice::<T>(
        read,
        &positions,
        &low,
        (&cell_steps, &stated),
        &known,
        &firsts,
    );
    let patch_row: Vec<i64> = vec![0; m];
    let narrow: Vec<bool> = positions
        .iter()
        .map(|&i| read.coord_dtype[i].as_deref() == Some("float32"))
        .collect();
    let descending: Vec<bool> = cell_steps.iter().map(|&s| s < 0.0).collect();
    let input = SeamInput {
        cells: &vec![0; m],
        low: &low,
        high: &high,
        descending: &descending,
        patch_row: &patch_row,
        narrow: &narrow,
        lattice: &lattice,
        tolerance: &[tolerance],
        max_shift,
    };
    let judged = seams(&input)?;
    // the gaps a kept row opens, by their lower edge
    let mut opened: Vec<usize> = (0..m)
        .filter(|&j| judged.joined[j] == GAP && judged.keep[j])
        .collect();
    opened.sort_by(|&a, &b| judged.gap_min[a].order(judged.gap_min[b]));
    let as_labels = |v: Vec<T>| -> Labels {
        if T::TICKS {
            Labels::Ticks(v.iter().map(|x| x.as_i128() as i64).collect())
        } else {
            Labels::Floats(v.iter().map(|x| x.f()).collect())
        }
    };
    // a time step a row states keeps its ticks, which a float rounds
    let step_ticks_of = |j: usize| -> Option<i64> {
        let s = cell_steps[j];
        let stated = items[sub[j]].env.ticks?.2;
        stated.or((!s.is_nan()).then_some(s as i64))
    };
    let row_step = |j: usize| (cell_steps[j], step_ticks_of(j));
    let gap_min = as_labels(opened.iter().map(|&j| judged.gap_min[j]).collect());
    let gap_max = as_labels(opened.iter().map(|&j| judged.gap_max[j]).collect());
    let gap_step: Vec<f64> = opened.iter().map(|&j| row_step(j).0).collect();
    let gap_step_ticks: Vec<Option<i64>> = opened.iter().map(|&j| row_step(j).1).collect();
    let missing: Vec<f64> = opened.iter().map(|&j| judged.missing[j]).collect();
    // the cell's envelope, in the frame's own values
    let lows: Vec<f64> = sub.iter().map(|&k| items[k].env.lo).collect();
    let highs: Vec<f64> = sub.iter().map(|&k| items[k].env.hi).collect();
    let low_ticks = sub
        .iter()
        .filter_map(|&k| items[k].env.ticks.map(|t| t.0))
        .min();
    let high_ticks = sub
        .iter()
        .filter_map(|&k| items[k].env.ticks.map(|t| t.1))
        .max();
    // the lower middle step, compared in ticks where a float would tie them
    let mut sorted: Vec<usize> = (0..m).collect();
    sorted.sort_by(|&a, &b| match (step_ticks_of(a), step_ticks_of(b)) {
        (Some(x), Some(y)) => x.cmp(&y),
        _ => cell_steps[a].order(cell_steps[b]),
    });
    let middle = sorted[(m - 1) / 2];
    let step_ticks = step_ticks_of(middle);
    Ok(Cell {
        group_id: 0,
        family: Family::Num,
        rows: vec![],
        int_ticks: false,
        gap_min,
        gap_max,
        gap_step,
        gap_step_ticks,
        missing,
        low: lows
            .iter()
            .copied()
            .fold(f64::NAN, |a, b| if a.is_nan() || b < a { b } else { a }),
        high: highs
            .iter()
            .copied()
            .fold(f64::NAN, |a, b| if a.is_nan() || b > a { b } else { a }),
        low_ticks,
        high_ticks,
        step: cell_steps[middle],
        step_ticks,
    })
}
