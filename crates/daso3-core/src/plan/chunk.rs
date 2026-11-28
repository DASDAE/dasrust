//! `chunk` over a relation (`chunk_plan.build_chunk_plan`): the rows of a
//! dimension cut into cells and stretches, each stretch's grid fitted and
//! cut into windows, every window mapped onto the rows feeding it, and the
//! attrs each output carries policed.

use std::sync::Arc;

use arrow_array::Array;

use super::along::{self, Item, Origin, Read, Units};
use super::cells::{Key, frame_columns, values};
use super::grids::Grid;
use super::kinds;
use super::lattice::Label;
use super::planner::{Cut, Kinds, Piece, Planner, Rows};
use super::report::{LabelKind, Tolerances, adopt, cell_labels, group_names};
use super::seams::{self, SeamInput};
use crate::coords::exact_grid::ExactGrid;
use crate::error::{Arg, Category, Error, Kind, Result, Warning, escape};
use crate::relation::defs::Bound;
use crate::relation::defs::Terms;
use crate::relation::{Family, Relation};
use crate::values::Num;
use crate::values::exact::rint;
use crate::values::text::{py_float, py_repr};
use crate::values::{DType, Frac};

/// How conflicting attrs within an output are settled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conflict {
    Raise,
    Drop,
    KeepFirst,
}

impl Conflict {
    /// A policy by dascore's name for it; any other raises.
    pub fn named(name: &str) -> Conflict {
        match name {
            "drop" => Conflict::Drop,
            "keep_first" => Conflict::KeepFirst,
            _ => Conflict::Raise,
        }
    }

    /// The policy's name as dascore spells it.
    pub fn name(self) -> &'static str {
        match self {
            Conflict::Raise => "raise",
            Conflict::Drop => "drop",
            Conflict::KeepFirst => "keep_first",
        }
    }
}

/// What `chunk` was asked, past what the bindings resolved.
pub struct Args<'a> {
    pub name: &'a str,
    /// No length: each stretch is one output.
    pub merge: bool,
    pub keep_partial: bool,
    pub conflict: Conflict,
    pub group: Option<&'a [String]>,
    pub kind_names: &'a [String],
    pub sampling_tolerance: f64,
    pub raise_missing: bool,
    /// Per relation row, where the frame states its samples count from:
    /// its untrimmed envelope, a plan member's source range
    /// (`_with_source_range`) or the segment it was cut from.
    pub starts: &'a [Origin],
    /// Runs read from the sources of rows whose definitions the index
    /// stores without them, by row.
    pub runs: &'a std::collections::HashMap<usize, Vec<crate::relation::defs::RunRow>>,
    /// The labels read from the sources of rows stating no step on the
    /// dimension, as each loads, by row (`with_labels`).
    pub labels: &'a std::collections::HashMap<usize, crate::values::Column>,
    /// Rows are cut at their runs: not under a sample or relative
    /// selection, which resolves against the whole patch.
    pub cut: bool,
    /// The length or overlap is a quantity, resolved per partition.
    pub per_partition: bool,
    /// The length is a data size.
    pub data_size: bool,
    /// The dimensions a view's selections trim, whose identities are stale.
    pub trimmed: &'a [String],
    /// A fill (`Spool.fill_gaps`): the seams `tolerance` joins are filled,
    /// each stretch on its first row's grid.
    pub fill: bool,
}

/// A length or overlap as the bindings resolve it: a number of the
/// dimension, or a data size in bytes, its sign kept.
#[derive(Clone, Copy, Debug)]
pub enum Length {
    Num(Num),
    Bytes(f64),
}

/// What a partition's length is resolved against.
pub struct PartInfo<'a> {
    pub units: Option<&'a str>,
    /// The numpy kind of the frame's envelopes.
    pub kind: LabelKind,
}

/// What resolves the caller's arguments, which needs Python.
pub trait Host: Units + Tolerances {
    /// The length and overlap, for a partition where they are quantities,
    /// else once for every partition.
    fn lengths(&mut self, part: &PartInfo<'_>) -> Result<(Length, Option<Length>)>;
}

/// An output's slice of its stretch's grid, as assembly relabels with it:
/// the grid's terms, the slice's first position and size, and the dtype
/// its labels are stated in.
#[derive(Clone, Debug, PartialEq)]
pub enum Stretch {
    /// The stretch has no grid; the output keeps the labels as recorded.
    Labels,
    Exact {
        grid: ExactGrid,
        first: i64,
        size: i64,
        dtype: Arc<str>,
    },
    Float {
        origin: f64,
        step: f64,
        count: i64,
        first: i64,
        size: i64,
        dtype: Arc<str>,
    },
}

/// One output of a chunk plan.
#[derive(Clone, Debug)]
pub struct Output {
    pub id: i64,
    /// The family its rows hold the dimension in.
    pub family: Family,
    /// The relation row its partition's carried columns are read from.
    pub first: usize,
    pub lo: Bound,
    pub hi: Bound,
    pub step: Option<Bound>,
    /// An exact grid's `(num, den, phase, len)` the envelope cannot state.
    pub grid: Option<Terms>,
    pub stretch: Option<Stretch>,
    pub dtype: Arc<str>,
    /// The stated numeric dtype of the dimension, where every row states one.
    pub coord_dtype: Option<Arc<str>>,
    pub units: Option<Arc<str>>,
    /// Which policed columns it carries.
    pub carried: Vec<bool>,
    /// Its one whole member's size.
    pub size: Option<i64>,
}

/// One member: a slice of a relation row feeding an output.
#[derive(Clone, Debug)]
pub struct Member {
    pub output: i64,
    pub row: usize,
    pub lo: Bound,
    pub hi: Bound,
    pub step: Option<Bound>,
    pub modified: bool,
    pub units: Option<Arc<str>>,
    /// Where planning cut its row at the row's runs, where its segment's
    /// samples count from (`_{dim}_source_envelope`).
    pub segment: Option<Origin>,
    /// What a chunk's plan records of it; other plans' members have none.
    pub record: Option<Record>,
}

/// What a chunk plan says of a member (`_describe_pieces`): why it starts
/// where it does, how far its stretch's grid moved its labels at most, in
/// steps, and how many of its samples an earlier row's overlap dropped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    pub reason: Reason,
    pub shift: f64,
    pub dropped: i64,
}

/// Why a member starts where it does: where its row's kept samples do, as
/// its row met the row before it, or where a window starts inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Stretch,
    Gap,
    Seam,
    Tolerance,
    Window,
}

impl Reason {
    /// The reason as dascore's plan names it.
    pub fn name(self) -> &'static str {
        match self {
            Reason::Stretch => "stretch",
            Reason::Gap => "gap",
            Reason::Seam => "seam",
            Reason::Tolerance => "tolerance",
            Reason::Window => "window",
        }
    }

    /// The reason of a row's first kept sample, from how the seam test
    /// joined it.
    fn joined(code: u8) -> Reason {
        match code {
            seams::STRETCH => Reason::Stretch,
            seams::SEAM => Reason::Seam,
            seams::TOLERANCE => Reason::Tolerance,
            _ => Reason::Gap,
        }
    }
}

/// A data size resolved into a length over one partition, as dascore's
/// plan records it (`params["size"]["partitions"]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Size {
    /// The id of the partition's first output.
    pub first_output: i64,
    pub dtype: Arc<str>,
    pub itemsize: i64,
    /// Samples in one slab across the dimension.
    pub slab: i64,
    /// Samples along it the size holds, at least one.
    pub samples: i64,
    pub packing: f64,
    /// One sample already exceeds the size.
    pub clamped: bool,
}

/// A chunk plan.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// The frame columns policed per partition, in frame order.
    pub policed: Vec<String>,
    /// The group attrs it partitions by.
    pub group: Vec<String>,
    pub outputs: Vec<Output>,
    /// Where the outputs of each kind but the first begin, where kinds
    /// plan apart.
    pub kinds: Vec<usize>,
    pub members: Vec<Member>,
    pub warnings: Vec<Warning>,
    /// A seam only `tolerance` joins is wider than 1.5 steps.
    pub tolerance_spread: bool,
    /// Each partition's resolved data size, for a length given as one.
    pub sizes: Vec<Size>,
    /// A fill's plan, whose outputs hold samples no member does.
    pub fill: bool,
}

impl Plan {
    /// The plan with each output's consecutive members cut from one row's
    /// runs read as one member spanning them (`coalesce_runs`).
    pub fn coalesced(mut self) -> Plan {
        let mut out: Vec<Member> = Vec::with_capacity(self.members.len());
        for m in self.members.drain(..) {
            match out.last_mut() {
                Some(last) if last.output == m.output && last.row == m.row => {
                    last.lo = super::concat::min_bound(&last.lo, &m.lo);
                    last.hi = super::concat::max_bound(&last.hi, &m.hi);
                }
                _ => out.push(m),
            }
        }
        self.members = out;
        self
    }
}

/// The frame columns `conflict` polices: the public ones but the lineage
/// ids and the chunked dimension's own envelope.
pub fn policed(rel: &Relation, cands: &Relation, name: &str) -> Vec<String> {
    let skip = ["origin_id", "data_id", "patch_id", "processing_id"];
    frame_columns(rel, cands)
        .into_iter()
        .filter(|c| !skip.contains(&c.as_str()))
        .filter(|c| {
            !["_min", "_max", "_step", "_units"]
                .iter()
                .any(|s| c.strip_suffix(s) == Some(name))
        })
        .collect()
}

/// A frame column's values as group keys, as policing along `dim` reads
/// them: an envelope's, an attr's, a base column's.
pub fn column_values(rel: &Relation, column: &str, dim: &str, framed: bool) -> Vec<Key> {
    super::cells::envelope_values(rel, column, Some(dim), framed)
        .unwrap_or_else(|| values(rel, column, framed))
}

/// The coordinate an envelope column belongs to.
pub fn coordinate_of(column: &str) -> Option<&str> {
    ["_min", "_max", "_step"]
        .iter()
        .find_map(|e| column.strip_suffix(e))
}

/// Whether a row's dims own each policed column (`_coord_owner`).
pub fn owned(rel: &Relation, policed: &[String], i: usize, name: &str) -> Vec<bool> {
    let r = &rel.rows;
    let dims = if r.dims.is_valid(i) {
        r.dims.value(i)
    } else {
        ""
    };
    let mut names: Vec<&str> = dims.split(',').collect();
    names.push(name);
    policed
        .iter()
        .map(|c| {
            ["_min", "_max", "_step", "_units"]
                .iter()
                .any(|s| c.strip_suffix(s).is_some_and(|b| names.contains(&b)))
        })
        .collect()
}

/// A planner label back as the frame's value: ticks stay ticks for
/// times, integers counted in ticks are floats again.
fn bound<T: Label>(x: T, time: bool) -> Bound {
    if T::TICKS && time {
        Bound::Ticks(x.as_i128() as i64)
    } else {
        Bound::Num(x.f())
    }
}

/// A step as the frame's value.
fn step_bound(x: Option<Num>, time: bool) -> Option<Bound> {
    let x = x?;
    if x.is_null() {
        return None;
    }
    Some(if time {
        Bound::Ticks(x.int_value().map_or(x.as_f64() as i64, |t| t as i64))
    } else {
        Bound::Num(x.as_f64())
    })
}

/// numpy's `str` of a duration or a number, as an error message shows it.
fn shown(x: Num, time: bool) -> String {
    if time {
        format!("{} nanoseconds", x.as_f64() as i64)
    } else {
        match x.int_value() {
            Some(v) => v.to_string(),
            None => py_float(x.as_f64()),
        }
    }
}

/// The plan `chunk` makes of a relation.
/// `spread` is set where only `tolerance` joins a seam wider than 1.5
/// steps, which warns whether or not planning goes on to fail.
pub fn plan(
    rel: &Relation,
    cands: &Relation,
    args: &Args<'_>,
    host: &mut dyn Host,
    spread: &mut bool,
) -> Result<Plan> {
    let name = args.name;
    let columns = frame_columns(rel, cands);
    if !columns.contains(&format!("{name}_min")) && !rel.is_empty() {
        return Err(Error::chunk(format!(
            "No patch in the spool has a {} dimension to chunk.",
            py_repr(name)
        )));
    }
    let group = group_names(args.group, args.kind_names, &columns)?;
    let policed = policed(rel, cands, name);
    let present: Vec<usize> = (0..rel.len())
        .filter(|&i| !rel.rows.emptied.value(i))
        .collect();
    let read = along::prepared(rel, name, args.starts, host, &present)?;
    let rows = along::usable(
        rel,
        &read,
        &present,
        args.raise_missing,
        "chunk dimension",
        "chunking",
    )?;
    let parts = kinds::parts(rel, &rows);
    let mut at = Planning {
        group: &group,
        policed: &policed,
        quiet: parts.len() > 1,
    };
    if !at.quiet {
        // rows of one kind of a dimension the frame holds in several
        let read = match read.family {
            None if !rows.is_empty() => along::prepared(rel, name, args.starts, host, &rows)?,
            _ => read,
        };
        return plan_rows(rel, args, host, spread, &at, &read, &rows);
    }
    // each kind's rows plan as a spool of their own; only when none feeds
    // an output is that an error
    let mut plans = vec![];
    for part in &parts {
        let read = match read.family {
            Some(_) => read.clone(),
            None => along::prepared(rel, name, args.starts, host, part)?,
        };
        plans.push((plan_rows(rel, args, host, spread, &at, &read, part)?, read));
    }
    if plans.iter().all(|(p, _)| p.outputs.is_empty()) {
        at.quiet = false;
        return plan_rows(rel, args, host, spread, &at, &plans[0].1, &parts[0]);
    }
    let mut out = Plan {
        policed: policed.clone(),
        group: group.clone(),
        fill: args.fill,
        ..Default::default()
    };
    for (plan, _) in plans {
        let offset = out.outputs.iter().map(|o| o.id + 1).max().unwrap_or(0);
        // the sizes of the first kind feeding an output, as dascore keeps
        // the first plan's params (`stack_plans`)
        if out.outputs.is_empty() {
            out.sizes = plan.sizes;
        } else if !plan.outputs.is_empty() {
            out.kinds.push(out.outputs.len());
        }
        out.outputs.extend(plan.outputs.into_iter().map(|o| Output {
            id: o.id + offset,
            ..o
        }));
        out.members.extend(plan.members.into_iter().map(|m| Member {
            output: m.output + offset,
            ..m
        }));
        out.warnings.extend(plan.warnings);
        out.tolerance_spread |= plan.tolerance_spread;
    }
    *spread = out.tolerance_spread;
    Ok(out)
}

/// What planning one kind's rows shares with the others.
struct Planning<'a> {
    group: &'a [String],
    policed: &'a [String],
    /// No output fed is an empty plan, not an error.
    quiet: bool,
}

/// The plan of some rows, all holding the dimension in one family or none.
fn plan_rows(
    rel: &Relation,
    args: &Args<'_>,
    host: &mut dyn Host,
    spread: &mut bool,
    at: &Planning<'_>,
    read: &Read,
    rows: &[usize],
) -> Result<Plan> {
    let (group, policed) = (at.group, at.policed);
    let out = Plan {
        policed: policed.to_vec(),
        group: group.to_vec(),
        fill: args.fill,
        ..Default::default()
    };
    let cutting = along::Cutting {
        cut: args.cut,
        modified: true,
        read: args.runs,
    };
    let items = along::items(rel, read, rows, &cutting, host)?;
    if items.is_empty() {
        let _ = Tolerances::begin(host)?;
        return Ok(out);
    }
    let family = read.family.expect("rows hold the dimension");
    let time = matches!(family, Family::Time | Family::Dur);
    let positions: Vec<usize> = items.iter().map(|x| x.pos).collect();
    let ticks = time || along::counts_ticks(read, &positions);
    let quiet = at.quiet;
    if ticks {
        plan_as::<i64>(
            rel, read, &items, group, policed, args, host, out, time, spread, quiet,
        )
    } else {
        plan_as::<f64>(
            rel, read, &items, group, policed, args, host, out, time, spread, quiet,
        )
    }
}

#[expect(clippy::too_many_arguments)]
fn plan_as<T: Label>(
    rel: &Relation,
    read: &Read,
    items: &[Item],
    group: &[String],
    policed: &[String],
    args: &Args<'_>,
    host: &mut dyn Host,
    mut out: Plan,
    time: bool,
    spread: &mut bool,
    quiet: bool,
) -> Result<Plan> {
    let name = args.name;
    let family = read.family.expect("rows hold the dimension");
    // rows stating no step hold the labels read from their sources; those
    // converted to the plan's units are chosen in their own (`with_labels`
    // before `_normalize_chunk_units`), converting in their own float width
    // while the envelope converts their ends in float64
    let mut labels = std::collections::HashMap::new();
    for item in items {
        let Some(column) = args.labels.get(&item.pos) else {
            continue;
        };
        let read = match (&read.from[item.pos], &read.units[item.pos]) {
            (Some((from, env)), Some(to)) if !item.segment => {
                let inside: Vec<f64> = column
                    .nums()
                    .map(|x| x.as_f64())
                    .filter(|x| env.lo <= *x && *x <= env.hi)
                    .collect();
                if inside.is_empty() {
                    continue;
                }
                let ends = [inside.iter().copied().fold(f64::INFINITY, f64::min)]
                    .into_iter()
                    .chain([inside.iter().copied().fold(f64::NEG_INFINITY, f64::max)])
                    .collect::<Vec<_>>();
                let ends = host.convert(&ends, from, to)?;
                let narrow = column.dtype() == DType::Float(crate::values::FloatTy::F32);
                let values: Vec<f64> = host
                    .convert(&inside, from, to)?
                    .into_iter()
                    .map(|x| if narrow { x as f32 as f64 } else { x })
                    .collect();
                super::labels::Read {
                    labels: crate::values::Column::f64s(values),
                    converted: Some((ends[0], ends[1])),
                }
            }
            _ => super::labels::Read {
                labels: column.clone(),
                converted: None,
            },
        };
        labels.insert(item.pos, read);
    }
    let (items, held) = super::labels::narrowed::<T>(items, &labels);
    if items.is_empty() {
        let _ = Tolerances::begin(host)?;
        return Ok(out);
    }
    let items = &items[..];
    let n = items.len();
    let codes = cell_labels::<T>(rel, read, items, group, args.sampling_tolerance);
    let (steps, adopted) = adopt(items, &codes);
    let max_shift = Tolerances::begin(host)?;
    let kind = LabelKind::of(family, T::TICKS);
    let n_cells = codes.iter().map(|&c| c + 1).max().unwrap_or(0) as usize;
    let mut tolerance = vec![None; n_cells];
    let mut resolved = vec![false; n_cells];
    for (k, &c) in codes.iter().enumerate() {
        let c = c as usize;
        if !resolved[c] {
            resolved[c] = true;
            let units = read.units[items[k].pos].as_deref();
            tolerance[c] = host.resolve(kind, Some(units))?;
        }
    }
    let low: Vec<T> = items.iter().map(|x| along::ends::<T>(&x.env).0).collect();
    let high: Vec<T> = items.iter().map(|x| along::ends::<T>(&x.env).1).collect();
    let positions: Vec<usize> = items.iter().map(|x| x.pos).collect();
    let known: Vec<bool> = items.iter().map(|x| !x.modified).collect();
    let firsts: Vec<_> = items.iter().map(|x| x.source).collect();
    let stated: Vec<Option<i64>> = items
        .iter()
        .map(|x| x.env.ticks.and_then(|t| t.2))
        .collect();
    let lattice = along::lattice::<T>(read, &positions, &low, (&steps, &stated), &known, &firsts);
    let narrow: Vec<bool> = positions
        .iter()
        .map(|&i| read.coord_dtype[i].as_deref() == Some("float32"))
        .collect();
    let patch_row: Vec<i64> = positions
        .iter()
        .map(|&i| rel.rows.patch_row.value(i))
        .collect();
    let descending: Vec<bool> = steps.iter().map(|&s| s < 0.0).collect();
    let judged = seams::seams(&SeamInput {
        cells: &codes,
        low: &low,
        high: &high,
        descending: &descending,
        patch_row: &patch_row,
        narrow: &narrow,
        lattice: &lattice,
        tolerance: &tolerance,
        max_shift,
    })?;
    // where only `tolerance` joins a seam wider than 1.5 steps
    // (a fill spreads no labels)
    out.tolerance_spread = !args.fill
        && (0..n).any(|k| judged.by_tolerance[k] && judged.keep[k] && judged.seam[k] > 1.5 + 1e-9);
    *spread = out.tolerance_spread;
    // a time step a row states keeps its ticks, which a float rounds
    let as_num = |x: f64, item: &Item| {
        if time {
            Num::i64(item.env.ticks.and_then(|t| t.2).unwrap_or(x as i64))
        } else {
            Num::f64(x)
        }
    };
    let dtype_names: Vec<Option<Arc<str>>> = positions
        .iter()
        .map(|&i| {
            let d = &rel.rows.dtype;
            d.is_valid(i).then(|| Arc::from(d.value(i)))
        })
        .collect();
    let mut dtype_codes: Vec<Arc<str>> = vec![];
    let dtype: Vec<i64> = dtype_names
        .iter()
        .map(|d| {
            let d = d.clone().unwrap_or_else(|| Arc::from(""));
            match dtype_codes.iter().position(|x| *x == d) {
                Some(p) => p as i64,
                None => {
                    dtype_codes.push(d);
                    dtype_codes.len() as i64 - 1
                }
            }
        })
        .collect();
    let planner_rows = Rows {
        low: low.clone(),
        high: high.clone(),
        patch_row,
        modified: items.iter().map(|x| x.modified).collect(),
        adopted: adopted.clone(),
        step: steps
            .iter()
            .zip(items)
            .map(|(&s, item)| (!s.is_nan()).then(|| as_num(s, item)))
            .collect(),
        stretch: judged.stretch,
        lo: judged.lo,
        hi: judged.hi,
        keep: judged.keep,
        first: judged.first,
        last: judged.last,
        own: judged.own,
        pos: judged.pos,
        count: judged.count,
        forward: judged.forward,
        dropped: judged.dropped,
        joined: judged.joined,
        narrow,
        dtype: Some(dtype),
        grid: Some(positions.iter().map(|&i| read.grid[i]).collect()),
        // a grid counts in its file's units, which a row may not state in
        recorded: positions
            .iter()
            .map(|&i| {
                let same = read.source_units[i].is_none() || read.source_units[i] == read.units[i];
                read.float[i].clone().filter(|_| same)
            })
            .collect(),
        labels: held,
    };
    // a grid labels in the dtype every source stores its labels in
    let stored: Vec<Option<Arc<str>>> = positions
        .iter()
        .map(|&i| read.coord_dtype[i].clone())
        .collect();
    let stated = stored
        .first()
        .cloned()
        .flatten()
        .filter(|d| stored.iter().all(|x| x.as_deref() == Some(d)))
        .filter(|d| d.starts_with("int") || d.starts_with("uint") || d.starts_with("float"));
    let label = stated.as_deref().and_then(DType::named);
    let kinds = Kinds {
        time,
        label_ticks: time
            || label.as_ref().is_some_and(|d| d.is_int())
            || (stated.is_none() && T::TICKS),
        label_time: time,
        label_f32: label
            .as_ref()
            .is_some_and(|d| d.itemsize() == 4 && d.is_float()),
        frame_f32: false,
    };
    // the kept rows' lattices and own ends, in row order
    let kept: Vec<usize> = (0..n).filter(|&k| planner_rows.keep[k]).collect();
    let klat = lattice.take(&kept);
    let own_min: Vec<Option<T>> = kept.iter().map(|&k| known[k].then_some(low[k])).collect();
    let own_max: Vec<Option<T>> = kept.iter().map(|&k| known[k].then_some(high[k])).collect();
    let fill = args.fill.then_some(name);
    let planner = Planner::new(
        planner_rows,
        kinds,
        klat,
        (own_min, own_max),
        max_shift,
        fill,
    )?;
    let n_parts = planner.parts.starts.len();
    // each partition's length and overlap
    let mut deferred: Option<Error> = None;
    let mut stop_at = n_parts;
    let mut sizes: Vec<(usize, Size)> = vec![];
    let cuts: Option<Vec<Cut>> = if args.merge {
        None
    } else if !args.per_partition {
        let (length, overlap) = host.lengths(&PartInfo { units: None, kind })?;
        let length = plain(length);
        Some(vec![
            Cut {
                length,
                overlap: overlap.map(plain),
            };
            n_parts
        ])
    } else {
        let mut cuts = vec![];
        for part in 0..n_parts {
            match part_cut(rel, read, &planner, items, part, kind, host) {
                Ok((cut, size)) => {
                    cuts.push(cut);
                    sizes.extend(size.map(|x| (part, x)));
                }
                Err(e) => {
                    deferred = Some(e);
                    stop_at = part;
                    break;
                }
            }
        }
        while cuts.len() < n_parts {
            cuts.push(Cut {
                length: Num::i64(1),
                overlap: None,
            });
        }
        Some(cuts)
    };
    let planned = planner.plan(cuts.as_deref(), args.keep_partial, stop_at)?;
    out.sizes = sizes
        .into_iter()
        .map(|(part, x)| Size {
            first_output: planned.first_id[part],
            ..x
        })
        .collect();
    if let Some((why, _)) = planned.deferred {
        deferred = Some(why.error());
    }
    // police the partitions which produced outputs, the earlier first
    let row_part: Vec<usize> = (0..n).map(|k| planner.parts.row_part[k]).collect();
    let police_codes = |c: usize| {
        let v = column_values(rel, &policed[c], name, false);
        super::cells::factorized(positions.iter().map(|&i| &v[i]))
    };
    let first_rows: Vec<usize> = (0..n_parts)
        .map(|p| planner.parts.order[planner.parts.starts[p]])
        .collect();
    let owned: Vec<Vec<bool>> = first_rows
        .iter()
        .map(|&k| owned(rel, policed, items[k].pos, name))
        .collect();
    let (raising, keeps) = super::police::police(
        &row_part,
        n_parts,
        &planned.active,
        (policed.len(), police_codes),
        &owned,
        args.conflict == Conflict::Raise,
        args.conflict == Conflict::KeepFirst,
    );
    if let Some((_, c)) = raising {
        return Err(Error::text(
            Kind::CoordMerge,
            format!(
                "Cannot merge on dim {name} because {} holds conflicting values. Consider \
                 using the `conflict` argument to loosen this restriction.",
                policed[c]
            ),
        ));
    }
    if let Some(e) = deferred {
        return Err(e);
    }
    let fed: i64 = planned.fed.iter().sum();
    if fed == 0 && quiet {
        return Ok(out);
    }
    if fed == 0 {
        let units_of = |k: usize| read.units[items[k].pos].clone();
        return Err(no_segments(&planner, &planned, args, time, &units_of));
    }
    // the outputs, their members and pieces
    let units_of = |p: usize| read.units[items[first_rows[p]].pos].clone();
    let label_dtype: Arc<str> = match (&stated, family) {
        (Some(d), _) => d.clone(),
        (None, Family::Time) => Arc::from("datetime64[ns]"),
        (None, Family::Dur) => Arc::from("timedelta64[ns]"),
        (None, _) if T::TICKS => Arc::from("int64"),
        _ => Arc::from("float64"),
    };
    for (j, &id) in planned.out_id.iter().enumerate() {
        let p = planned.out_part[j];
        let piece = planned.out_piece[j];
        let grid = &planner.grids[p];
        // an output only of adopted samples states no step, as they don't
        let mut step = if planned.out_adopted[j] {
            None
        } else {
            step_bound(planner.parts.step[p], time)
        };
        let mut exact = planned.out_grid[j];
        let stretch = match (piece, grid) {
            (Piece::Kept, _) => None,
            (Piece::Labels, _) | (Piece::Slice { .. }, Grid::None) => {
                step = None;
                exact = None;
                Some(Stretch::Labels)
            }
            (Piece::Slice { first, size }, Grid::Exact(g)) => {
                let piece = g.sliced(first as i128, 1, size)?;
                let tick = Frac::new(piece.num, piece.den).round() as i64;
                step = Some(if time {
                    Bound::Ticks(tick)
                } else {
                    Bound::Num(tick as f64)
                });
                exact = (g.den > 1 && piece.den > 1).then(|| Terms::of(&piece, size));
                Some(Stretch::Exact {
                    grid: *g,
                    first,
                    size,
                    dtype: label_dtype.clone(),
                })
            }
            (Piece::Slice { first, size }, Grid::Float(g)) => {
                step = Some(Bound::Num(g.step));
                exact = None;
                Some(Stretch::Float {
                    origin: g.origin,
                    step: g.step,
                    count: g.count,
                    first,
                    size,
                    dtype: label_dtype.clone(),
                })
            }
        };
        let names: Vec<Arc<str>> = planned.out_dtypes[j]
            .iter()
            .map(|&c| dtype_codes[c as usize].clone())
            .collect();
        out.outputs.push(Output {
            id,
            family,
            first: items[first_rows[p]].pos,
            lo: bound(planned.out_start[j], time),
            hi: bound(planned.out_stop[j], time),
            step,
            grid: exact,
            stretch,
            dtype: combined(&names),
            coord_dtype: stated.clone(),
            units: units_of(p),
            carried: (0..policed.len()).map(|c| keeps[c][p]).collect(),
            size: None,
        });
    }
    for m in 0..planned.m_out.len() {
        let k = planned.m_row[m];
        // a member starts where its row's kept samples do, in coordinate
        // order, or inside them where a window starts
        let (edge, kept) = match planner.rows.forward[k] < 0 {
            true => (planned.m_hi[m], planner.rows.hi[k]),
            false => (planned.m_lo[m], planner.rows.lo[k]),
        };
        let reason = match edge == kept {
            true => Reason::joined(planner.rows.joined[k]),
            false => Reason::Window,
        };
        out.members.push(Member {
            output: planned.m_out[m],
            row: items[k].pos,
            lo: bound(planned.m_lo[m], time),
            hi: bound(planned.m_hi[m], time),
            step: if adopted[k] {
                None
            } else {
                step_bound(planner.rows.step[k], time)
            },
            modified: planned.m_modified[m],
            units: units_of(planned.m_part[m]),
            segment: items[k].segment.then(|| match items[k].source {
                Some(e) => Origin::Label(match e.ticks {
                    Some((lo, _, _)) => Bound::Ticks(lo),
                    None => Bound::Num(e.lo),
                }),
                None => Origin::Unplaced,
            }),
            record: Some(Record {
                reason,
                shift: planner.shift[k],
                dropped: planner.rows.dropped[k],
            }),
        });
    }
    // an output whose members hold labels read from their sources states
    // the step they infer
    for (j, o) in out.outputs.iter_mut().enumerate() {
        if o.stretch != Some(Stretch::Labels) {
            continue;
        }
        let fed: Vec<_> = (0..planned.m_out.len())
            .filter(|&m| planned.m_out[m] == planned.out_id[j])
            .map(|m| {
                let rows = &planner.rows.labels[planned.m_row[m]];
                rows.as_ref().map(|h| (h, planned.m_lo[m], planned.m_hi[m]))
            })
            .collect::<Option<_>>()
            .unwrap_or_default();
        if !fed.is_empty() {
            o.step = super::labels::inferred_step(&fed, time);
        }
    }
    // an output of one whole member states its size
    let mut held: std::collections::HashMap<i64, (usize, &Member)> = Default::default();
    for m in &out.members {
        held.entry(m.output).or_insert((0, m)).0 += 1;
    }
    for o in out.outputs.iter_mut() {
        if let Some(&(1, one)) = held.get(&o.id)
            && !one.modified
        {
            let r = &rel.rows;
            let i = one.row;
            o.size = (r.data_size.is_valid(i) && !r.forgot.value(i)).then(|| r.data_size.value(i));
        }
    }
    let clamped = out.sizes.iter().filter(|x| x.clamped).count();
    if clamped > 0 {
        // the request as the caller gave it
        out.warnings.push(Warning {
            category: Category::User,
            template: format!(
                "A single sample along {} is larger than the requested size of {{}} in {} \
                 partition(s), so those patches contain one sample each and exceed the request. \
                 Chunk another dimension first to make them smaller.",
                escape(&py_repr(name)),
                clamped
            ),
            args: vec![Arg::Input(0)],
        });
    }
    Ok(out)
}

/// A resolved plain length as the planner's number.
fn plain(x: Length) -> Num {
    match x {
        Length::Num(n) => n,
        Length::Bytes(b) => Num::f64(b),
    }
}

/// The dtype members of these dtypes assemble into, "" where none is
/// known (`_combined_dtype`).
pub fn combined(names: &[Arc<str>]) -> Arc<str> {
    let dtypes: Vec<DType> = names
        .iter()
        .filter(|x| !x.is_empty())
        .filter_map(|x| DType::named(x))
        .collect();
    if dtypes.is_empty() {
        return Arc::from("");
    }
    match DType::promote_all(dtypes.iter()) {
        Some(d) => Arc::from(d.to_string()),
        None => Arc::from(""),
    }
}

/// The refusal when no window holds enough samples.
fn no_segments<T: Label>(
    planner: &Planner<T>,
    planned: &super::planner::Plan<T>,
    args: &Args<'_>,
    time: bool,
    units_of: &dyn Fn(usize) -> Option<Arc<str>>,
) -> Error {
    let name = args.name;
    let n_parts = planner.parts.starts.len();
    if planned.sub_sample.iter().take(n_parts).all(|&x| x) && n_parts > 0 {
        let least = planner.parts.step.iter().flatten().map(|s| s.abs()).fold(
            None::<Num>,
            |a, b| match a {
                Some(a) if a.le(b) => Some(a),
                _ => Some(b),
            },
        );
        let least = least.map_or_else(|| "nan".to_string(), |x| shown(x, time));
        let template = format!(
            "Could not chunk. The requested chunk length {{}} is shorter than the sample step \
             along {} ({}). Use a larger chunk length.",
            escape(&py_repr(name)),
            escape(&least)
        );
        return Error::new(Kind::NoOutput, template, vec![Arg::Input(0)]);
    }
    if args.merge || args.data_size {
        let msg = "Could not chunk. No segments with sufficient length found.";
        return Error::text(Kind::NoOutput, msg);
    }
    // the longest stretch, in the partition's own unit: numpy's argmax, so
    // the first stepless one where any is
    let mut best: Option<(usize, f64)> = None;
    for p in 0..n_parts {
        let span = planner.parts.high[p].minus(planner.parts.low[p]).f()
            + planner.parts.step[p].map_or(f64::NAN, |s| s.abs().as_f64());
        if best.is_none_or(|(_, b)| !b.is_nan() && (span.is_nan() || span > b)) {
            best = Some((p, span));
        }
    }
    let (p, longest) = best.expect("a partition");
    let unit = planner.parts.order[planner.parts.starts[p]];
    let unit = units_of(unit).unwrap_or_default();
    let longest = if time {
        format!("{} s", py_float(longest / 1e9))
    } else {
        let int = planner.parts.step[p].is_some_and(Num::is_int);
        let text = if int && T::TICKS {
            (longest as i64).to_string()
        } else {
            py_float(longest)
        };
        format!("{text} {unit}").trim().to_string()
    };
    // the request as the caller gave it, or in seconds along time
    let (requested, given) = if time { ("{} s", 1) } else { ("{}", 0) };
    let template = format!(
        "Could not chunk. The longest contiguous segment along {} is {}, shorter than the \
         requested chunk value of {requested}. Use a smaller chunk value, a larger tolerance to \
         join segments separated by gaps, or keep_partial=True to keep the short segments.",
        escape(&py_repr(name)),
        escape(&longest)
    );
    Error::new(Kind::NoOutput, template, vec![Arg::Input(given)])
}

/// One partition's length and overlap, sizes made lengths, and the size
/// its length resolved, where one was given.
fn part_cut<T: Label>(
    rel: &Relation,
    read: &Read,
    planner: &Planner<T>,
    items: &[Item],
    part: usize,
    kind: LabelKind,
    host: &mut dyn Host,
) -> Result<(Cut, Option<Size>)> {
    let start = planner.parts.starts[part];
    let end = planner
        .parts
        .starts
        .get(part + 1)
        .copied()
        .unwrap_or(planner.parts.order.len());
    let rows: Vec<usize> = planner.parts.order[start..end].to_vec();
    let first = items[rows[0]].pos;
    let info = PartInfo {
        units: read.units[first].as_deref(),
        kind,
    };
    let (length, overlap) = host.lengths(&info)?;
    let time = kind.is_time();
    // the partition's smallest step, or its grid's spacing floored to a tick
    let size_step: f64 = match &planner.grids[part] {
        Grid::Exact(g) => (g.num.abs() / g.den) as f64,
        Grid::Float(g) => g.step.abs(),
        Grid::None => rows
            .iter()
            .filter_map(|&k| planner.rows.step[k])
            .map(|s| s.as_f64().abs())
            .fold(f64::NAN, f64::min),
    };
    let mut size = None;
    let mut resolve = |x: Length, is_overlap: bool| -> Result<Num> {
        let bytes = match x {
            Length::Num(n) => return Ok(n),
            Length::Bytes(b) => b,
        };
        let sign = if bytes < 0.0 { -1.0 } else { 1.0 };
        let (samples, resolved) = size_samples(
            rel,
            read,
            planner,
            items,
            &rows,
            bytes.abs(),
            size_step,
            time,
        )?;
        if !is_overlap {
            size = Some(resolved);
        }
        let length = samples as f64 * size_step * sign;
        Ok(if time {
            Num::i64(length as i64)
        } else {
            Num::f64(length)
        })
    };
    let length = resolve(length, false)?;
    let overlap = overlap.map(|o| resolve(o, true)).transpose()?;
    Ok((Cut { length, overlap }, size))
}

/// The samples a data size holds along the dimension in one partition
/// (`_size_to_length`), and how it was resolved.
#[expect(clippy::too_many_arguments)]
fn size_samples<T: Label>(
    rel: &Relation,
    read: &Read,
    planner: &Planner<T>,
    items: &[Item],
    rows: &[usize],
    bytes: f64,
    size_step: f64,
    time: bool,
) -> Result<(i64, Size)> {
    let name = &*read.name;
    let positions: Vec<usize> = rows.iter().map(|&k| items[k].pos).collect();
    let names: Vec<Arc<str>> = positions
        .iter()
        .filter_map(|&i| {
            let d = &rel.rows.dtype;
            d.is_valid(i).then(|| Arc::from(d.value(i)))
        })
        .collect();
    let spelled = combined(&names);
    let Some(dtype) = DType::named(&spelled) else {
        return Err(Error::chunk(format!(
            "Cannot chunk by data size along {}: the patch relation carries no dtype \
             information. Hand-built dataframes and spools indexed by an older DASCore lack it; \
             delete and rebuild the index, or pass an explicit length instead of a size.",
            py_repr(name)
        )));
    };
    let Some(slab) = slab_samples(rel, name, &positions) else {
        return Err(Error::chunk(format!(
            "Cannot chunk by data size along {}: the sample count of another dimension cannot \
             be determined from its envelope (missing or non-uniform sampling).",
            py_repr(name)
        )));
    };
    let step = if time { size_step / 1e9 } else { size_step };
    if !step.is_finite() || step == 0.0 {
        return Err(Error::chunk(format!(
            "Cannot chunk by data size along {}: the sampling interval is unknown.",
            py_repr(name)
        )));
    }
    let per_sample = dtype.itemsize() as f64 * slab as f64;
    let samples = (bytes / per_sample).floor() as i64;
    let clamped = samples < 1;
    let samples = samples.max(1);
    let packing = packing(planner, rows, time, step);
    let size = Size {
        first_output: 0,
        dtype: spelled,
        itemsize: dtype.itemsize() as i64,
        slab,
        samples,
        packing,
        clamped,
    };
    Ok((((samples as f64 / packing).floor() as i64).max(1), size))
}

/// Samples in one slab along a dimension: the other dims' counts, the
/// widest row's (`_slab_samples`).
fn slab_samples(rel: &Relation, name: &str, positions: &[usize]) -> Option<i64> {
    let r = &rel.rows;
    let first = positions[0];
    let dims = if r.dims.is_valid(first) {
        r.dims.value(first)
    } else {
        ""
    };
    let mut total = vec![1f64; positions.len()];
    for dim in dims.split(',').filter(|d| !d.is_empty() && *d != name) {
        for (k, &i) in positions.iter().enumerate() {
            let col = rel.coords_named(dim).find(|c| c.held(i))?;
            let count = match (&col.lo, &col.hi, &col.step) {
                (
                    crate::relation::Bounds::Num(a),
                    crate::relation::Bounds::Num(b),
                    crate::relation::Bounds::Num(s),
                ) => {
                    if a.is_null(i) || b.is_null(i) || s.is_null(i) {
                        f64::NAN
                    } else {
                        rint((b.value(i) - a.value(i)) / s.value(i).abs()) + 1.0
                    }
                }
                (
                    crate::relation::Bounds::Ticks(a),
                    crate::relation::Bounds::Ticks(b),
                    crate::relation::Bounds::Ticks(s),
                ) => {
                    if a.is_null(i) || b.is_null(i) || s.is_null(i) {
                        f64::NAN
                    } else {
                        let ratio = ((b.value(i) - a.value(i)) as f64 / 1e9)
                            / (s.value(i) as f64 / 1e9).abs();
                        rint(ratio) + 1.0
                    }
                }
                _ => f64::NAN,
            };
            if !count.is_finite() {
                return None;
            }
            total[k] *= count;
        }
    }
    Some(total.iter().copied().fold(f64::NAN, f64::max) as i64)
}

/// How densely a partition's rows pack samples, relative to its grid
/// (`_packing_factor`).
fn packing<T: Label>(planner: &Planner<T>, rows: &[usize], time: bool, step_float: f64) -> f64 {
    let scale = if time { 1e9 } else { 1.0 };
    let r = &planner.rows;
    let mut order: Vec<usize> = rows.to_vec();
    order.sort_by(|&a, &b| (r.low[a].f() / scale).order(r.low[b].f() / scale));
    let base = r.low[order[0]].f() / scale;
    let starts: Vec<f64> = order.iter().map(|&k| r.low[k].f() / scale - base).collect();
    let spans: Vec<f64> = order
        .iter()
        .map(|&k| (r.high[k].minus(r.low[k])).f() / scale)
        .collect();
    let steps: Vec<f64> = order
        .iter()
        .map(|&k| r.step[k].map_or(f64::NAN, |s| s.as_f64().abs() / scale))
        .collect();
    let m = order.len();
    let mut best = f64::NAN;
    for j in 0..m {
        let count = rint(spans[j] / steps[j]) + 1.0;
        let next = if j + 1 < m {
            starts[j + 1]
        } else {
            starts[m - 1] + spans[m - 1] + steps[m - 1]
        };
        let delta = super::numbers::np_max(next - starts[j], spans[j]);
        let density = count / delta;
        if density.is_finite() && density > 0.0 && (best.is_nan() || density > best) {
            best = density;
        }
    }
    let packing = best * step_float;
    if packing < 1.0 + 1e-9 { 1.0 } else { packing }
}
