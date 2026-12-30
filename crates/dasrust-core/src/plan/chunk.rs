//! `chunk` over a relation (`chunk_plan.build_chunk_plan`): the rows of a
//! dimension cut into cells and stretches, each stretch's grid fitted and
//! cut into windows, every window mapped onto the rows feeding it, and the
//! attrs each output carries policed.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::Array;

use super::along::{self, Item, Origin, Read, Units};
use super::framing;
use super::grids::Grid;
use super::output::{Conflict, Member, Output, Plan, Reason, Record, Size, Stretch};
use super::output_attrs::Attributes;
use super::planner::{Cut, Kinds, Piece, Planner, Rows};
use super::police;
use super::report::{LabelKind, Tolerances, adopt, cell_labels};
use super::seams::{self, SeamInput};
use crate::coords::float_grid::FloatTerms;
use crate::coords::lattice::Label;
use crate::err;
use crate::error::{Arg, Category, Error, Kind, Result, Warning, escape};
use crate::relation::defs::Bound;
use crate::relation::defs::Terms;
use crate::relation::{Family, Relation};
use crate::values::exact::rint;
use crate::values::text::{py_float, py_repr};
use crate::values::{Column, DType, Frac, Num};

/// What `chunk` was asked, past what the bindings resolved.
pub struct Args<'a> {
    pub name: &'a str,
    /// No length: each stretch is one output.
    pub merge: bool,
    pub keep_partial: bool,
    /// Windows start at whole multiples of the distance between them, from
    /// zero (1970 for times), not from each stretch's first label, as
    /// dascore's do.
    pub align: bool,
    pub conflict: Conflict,
    pub group: Option<&'a [String]>,
    pub kind_names: &'a [String],
    /// The most steps a stretch's grid may move a label of its rows, over
    /// the whole of it; None, as dascore plans, for any number, and for
    /// labels known as dascore knows them (`precision_of`). A fill moves by
    /// its first row's grid, whatever it says.
    pub max_drift: Option<f64>,
    pub sampling_tolerance: f64,
    pub raise_missing: bool,
    /// Per relation row, where its samples count from.
    pub origins: &'a [Origin],
    /// The labels read from the sources of rows stating no step on the
    /// dimension, as each loads, by row (`with_labels`).
    pub labels: &'a HashMap<usize, Column>,
    /// The length or overlap is a quantity, resolved per partition.
    pub per_partition: bool,
    /// The length is a data size.
    pub data_size: bool,
    /// The length and overlap count samples: these, each one a window apart.
    pub samples: Option<(i64, Option<i64>)>,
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
    /// The dtype `dtype` data take converted from units `from` to `to`;
    /// None where they cannot be (`_converted_dtype`).
    fn converted_dtype(&mut self, dtype: &str, from: &str, to: &str) -> Result<Option<Arc<str>>>;

    /// numpy's promotion of `dtypes`, one after another where `chained`
    /// (`_cast_chain`), else together (`np.result_type`); None where numpy
    /// cannot read or promote them.
    fn promoted_dtype(&mut self, dtypes: &[Arc<str>], chained: bool) -> Result<Option<Arc<str>>>;

    /// The length and overlap, for a partition where they are quantities,
    /// else once for every partition.
    fn lengths(&mut self, part: &PartInfo<'_>) -> Result<(Length, Option<Length>)>;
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

/// The plan `chunk` makes of a relation, whose frame has these `columns`.
/// `spread` is set where only `tolerance` joins a seam wider than 1.5
/// steps, which warns whether or not planning goes on to fail.
pub fn plan(
    rel: &Relation,
    columns: &[String],
    args: &Args<'_>,
    host: &mut dyn Host,
    spread: &mut bool,
) -> Result<Plan> {
    let name = args.name;
    if !columns.contains(&format!("{name}_min")) && !rel.is_empty() {
        return Err(Error::chunk(format!(
            "No patch in the spool has a {} dimension to chunk.",
            py_repr(name)
        )));
    }
    let group = framing::group_names(args.group, args.kind_names, columns)?;
    let present = framing::present(rel);
    let policed = police::policed(columns, name);
    let along = (name, args.origins);
    let what = "Patches are chunked along";
    let usable = (args.raise_missing, "chunk dimension", "chunking", what);
    let (read, parts) = framing::by_kind(rel, &present, along, &group, host, usable)?;
    let mut at = Planning {
        group: &group,
        policed: &policed,
        quiet: parts.len() > 1,
    };
    if let [part] = &parts[..] {
        let read = framing::kind_read(rel, along, host, &read, part)?;
        return plan_rows(rel, args, host, spread, &at, &read, part);
    }
    // each kind's rows plan as a spool of their own; only when none feeds
    // an output is that an error
    let mut plans = vec![];
    for part in &parts {
        let read = framing::kind_read(rel, along, host, &read, part)?.into_owned();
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
        out.places.extend(plan.places);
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
    let out = Plan {
        policed: at.policed.to_vec(),
        group: at.group.to_vec(),
        fill: args.fill,
        ..Default::default()
    };
    let items = along::items(rel, read, rows, true, host)?;
    if items.is_empty() {
        let _ = Tolerances::begin(host)?;
        return Ok(out);
    }
    let time = matches!(read.family, Some(Family::Time | Family::Dur));
    let positions: Vec<usize> = items.iter().map(|x| x.pos).collect();
    let rows = (rel, read, &items[..]);
    match time || along::counts_ticks(read, &positions) {
        true => plan_as::<i64>(rows, at, args, host, out, spread),
        false => plan_as::<f64>(rows, at, args, host, out, spread),
    }
}

/// The plan of some rows of one family, as labels of `T`: their labels read
/// where they state no step, cut into cells, each cell's seams judged; the
/// planner's stretches cut into windows; the partitions policed; then the
/// outputs and the members feeding them.
fn plan_as<T: Label>(
    (rel, read, items): (&Relation, &Read, &[Item]),
    at: &Planning<'_>,
    args: &Args<'_>,
    host: &mut dyn Host,
    mut out: Plan,
    spread: &mut bool,
) -> Result<Plan> {
    let (group, policed, quiet) = (at.group, at.policed, at.quiet);
    let name = args.name;
    let family = read.family.expect("rows hold the dimension");
    let time = matches!(family, Family::Time | Family::Dur);
    let (items, held) = super::labels::narrowed::<T>(items, read, args.labels, host)?;
    if items.is_empty() {
        let _ = Tolerances::begin(host)?;
        return Ok(out);
    }
    let items = &items[..];
    let n = items.len();
    let codes = cell_labels::<T>(rel, read, items, group, args.sampling_tolerance);
    let (steps, adopted) = adopt(items, &codes, time);
    let max_shift = Tolerances::begin(host)?;
    let kind = LabelKind::of(family, T::TICKS);
    // each cell's tolerance, in the units of its first row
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
    let grids: Vec<_> = items.iter().map(|x| x.grid).collect();
    let lattice = along::lattice::<T>(&grids, &low, (&steps, &stated), &known, &firsts);
    // a plan's row may state another dtype than the labels read for it have,
    // which a fill counts from one end to the other
    let read_in = |i: usize| {
        let col = rel.coords_named(&read.name).find(|c| c.held(i))?;
        let own = rel.defs.get(col.def.value(i)).dtype.as_deref();
        own.filter(|_| args.fill && read.from[i].is_none())
    };
    let narrow: Vec<bool> = positions
        .iter()
        .map(|&i| [read.coord_dtype[i].as_deref(), read_in(i)].contains(&Some("float32")))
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
        max_drift: args.max_drift,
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
    let (dtype_codes, dtype) = dtype_codes(rel, &positions);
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
        grid: Some(grids),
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
    let (stated, label_dtype, kinds) = label_kinds::<T>(read, &positions, time);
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
        (max_shift, args.max_drift),
        fill,
    )?;
    let n_parts = planner.parts.starts.len();
    let (cuts, sizes, deferred) = cuts(rel, read, &planner, items, args, kind, host)?;
    let stop_at = deferred.as_ref().map_or(n_parts, |(part, _)| *part);
    let mut deferred = deferred.map(|(_, e)| e);
    let planned = planner.plan(cuts.as_deref(), args.keep_partial, stop_at)?;
    out.sizes = sizes
        .into_iter()
        .map(|(part, x)| Size {
            first_output: planned.first_id[part],
            ..x
        })
        .collect();
    if let Some((why, _)) = planned.deferred {
        deferred = Some(why.error(name));
    }
    // police the partitions which produced outputs, the earlier first
    let row_part = &planner.parts.row_part[..n];
    let police_codes = |c: usize| {
        let rows = (&positions[..], row_part);
        police::partition_codes(rel, &policed[c], name, rows)
    };
    let first_rows: Vec<usize> = (0..n_parts)
        .map(|p| planner.parts.order[planner.parts.starts[p]])
        .collect();
    let firsts: Vec<usize> = first_rows.iter().map(|&k| items[k].pos).collect();
    let parts = (row_part, &planned.active[..]);
    let keeps = police::carried(
        rel,
        (name, policed),
        parts,
        &firsts,
        police_codes,
        args.conflict,
    )?;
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
    // the outputs, their members and pieces; each output's attrs and dtype
    // are its own members', and it is read from the one it loads first
    let mut attributes = Attributes::new(rel, name, policed, &keeps, args.conflict);
    let mut by_output: HashMap<i64, Vec<usize>> = HashMap::new();
    for (m, &id) in planned.m_out.iter().enumerate() {
        by_output.entry(id).or_default().push(m);
    }
    let units_of = |p: usize| read.units[items[first_rows[p]].pos].clone();
    let mut kept_at = vec![None; n];
    for (i, &k) in planner.kept.rows.iter().enumerate() {
        kept_at[k] = Some(i);
    }
    let mut held = vec![0; planned.m_out.len()];
    for (j, &id) in planned.out_id.iter().enumerate() {
        let p = planned.out_part[j];
        let piece = planned.out_piece[j];
        let grid = &planner.grids[p];
        // an output only of adopted samples states no step, as they don't
        let step = match planned.out_adopted[j] {
            true => None,
            false => step_bound(planner.parts.step[p], time),
        };
        let stated_by = (step, planned.out_grid[j]);
        let (stretch, step, exact) = stretch_of(piece, grid, stated_by, time, &label_dtype)?;
        let names: Vec<Arc<str>> = planned.out_dtypes[j]
            .iter()
            .map(|&c| dtype_codes[c as usize].clone())
            .collect();
        let own = by_output.get(&id).map_or(&[][..], Vec::as_slice);
        if let Piece::Slice { first, size } = piece {
            for &m in own {
                held[m] = kept_at[planned.m_row[m]].map_or(0, |i| {
                    let (pos, count) = (planner.kept.pos[i], planner.kept.count[i]);
                    let end = pos.saturating_add(count).min(first + size);
                    end.saturating_sub(pos.max(first)).max(0)
                });
            }
        }
        let (step, exact) = match stretch {
            Some(Stretch::Labels) => match inferred(&planner, &planned, own, time) {
                Some((step, exact)) => (Some(step), exact),
                None => (None, None),
            },
            _ => (step, exact),
        };
        let members: Vec<usize> = own.iter().map(|&m| planned.m_row[m]).collect();
        let float = float_of(stretch.as_ref(), &members, |k| {
            along::float_terms(rel, read, items[k].pos)
        });
        // a descending output loads its members from the top down, single
        // samples by the step they adopt
        let falls = |&k: &usize| planner.rows.step[k].is_some_and(|s| s.as_f64() < 0.0);
        let descending = !members.is_empty() && members.iter().all(falls);
        let head = if descending {
            members.last()
        } else {
            members.first()
        };
        let rows: Vec<usize> = members.iter().map(|&k| items[k].pos).collect();
        let dtype = attributes.dtype(rel, &rows, descending, &names, host)?;
        let place = bound(planner.parts.low[p], time);
        out.places.push((place, planner.parts.patch_row[p]));
        out.outputs.push(Output {
            id,
            family,
            first: items[head.copied().unwrap_or(first_rows[p])].pos,
            lo: Some(bound(planned.out_start[j], time)),
            hi: Some(bound(planned.out_stop[j], time)),
            step,
            grid: exact,
            float,
            stretch,
            dtype,
            coord_dtype: stated.clone(),
            units: units_of(p),
            carried: attributes.carried(keeps.iter().map(|c| c[p]), &rows),
            size: None,
            new_dim: false,
            runs: vec![],
            key: None,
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
                Some(e) => {
                    let ticks = e.ticks.map(|(lo, _, _)| Bound::Ticks(lo));
                    let first = ticks.unwrap_or(Bound::Num(e.lo));
                    Origin::Label(first, items[k].grid)
                }
                None => Origin::Unplaced,
            }),
            record: Some(Record {
                reason,
                shift: planner.shift[k],
                dropped: planner.rows.dropped[k],
                held: held[m],
            }),
        });
    }
    whole_sizes(&mut out, rel);
    out.warnings.extend(clamped(&out.sizes, name));
    if !out.tolerance_spread {
        out.warnings.extend(moved(&out.members));
    }
    Ok(out)
}

/// The rows' data dtypes as codes into the distinct ones, in order of
/// first appearance; a row stating none is "".
fn dtype_codes(rel: &Relation, positions: &[usize]) -> (Vec<Arc<str>>, Vec<i64>) {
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
    (dtype_codes, dtype)
}

/// The dtype every source stores its labels in, where they agree on one
/// of numbers; the dtype a stretch's grid labels in, that one where
/// stated; and how the planner's grids label.
fn label_kinds<T: Label>(
    read: &Read,
    positions: &[usize],
    time: bool,
) -> (Option<Arc<str>>, Arc<str>, Kinds) {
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
    let label_dtype: Arc<str> = match (&stated, read.family) {
        (Some(d), _) => d.clone(),
        (None, Some(Family::Time)) => Arc::from("datetime64[ns]"),
        (None, Some(Family::Dur)) => Arc::from("timedelta64[ns]"),
        (None, _) if T::TICKS => Arc::from("int64"),
        _ => Arc::from("float64"),
    };
    (stated, label_dtype, kinds)
}

/// Each partition's length and overlap, none for a merge, sizes made
/// lengths, with the size each resolved; where a partition's do not
/// resolve, that partition and its error, which planning stops before and
/// raises once policing has spoken.
#[expect(clippy::type_complexity)]
fn cuts<T: Label>(
    rel: &Relation,
    read: &Read,
    planner: &Planner<T>,
    items: &[Item],
    args: &Args<'_>,
    kind: LabelKind,
    host: &mut dyn Host,
) -> Result<(Option<Vec<Cut>>, Vec<(usize, Size)>, Option<(usize, Error)>)> {
    let n_parts = planner.parts.starts.len();
    if args.merge {
        return Ok((None, vec![], None));
    }
    if let Some((length, overlap)) = args.samples {
        let cut = Cut {
            length: Num::i64(length),
            overlap: overlap.map(Num::i64),
            align: false,
            counted: true,
        };
        let uneven = planner.grids.iter().position(|g| !g.is_some());
        let deferred = uneven.map(|part| {
            let msg = "{} is not evenly sampled, so chunk can't count its samples. Use \
                       Spool.snap_coords to put the labels on a grid.";
            (part, Error::coord(msg.replace("{}", &py_repr(args.name))))
        });
        return Ok((Some(vec![cut; n_parts]), vec![], deferred));
    }
    if !args.per_partition {
        let (length, overlap) = host.lengths(&PartInfo { units: None, kind })?;
        let cut = Cut {
            length: plain(length),
            overlap: overlap.map(plain),
            align: args.align,
            counted: false,
        };
        return Ok((Some(vec![cut; n_parts]), vec![], None));
    }
    let (mut cuts, mut sizes, mut deferred) = (vec![], vec![], None);
    for part in 0..n_parts {
        match part_cut(rel, read, planner, items, part, kind, host) {
            Ok((cut, size)) => {
                let align = args.align;
                cuts.push(Cut { align, ..cut });
                sizes.extend(size.map(|x| (part, x)));
            }
            Err(e) => {
                deferred = Some((part, e));
                break;
            }
        }
    }
    while cuts.len() < n_parts {
        cuts.push(Cut {
            length: Num::i64(1),
            overlap: None,
            align: false,
            counted: false,
        });
    }
    Ok((Some(cuts), sizes, deferred))
}

/// The float grid labelling an output (`_float_slices`): its slice of its
/// stretch's, or of the grid its one member's lie on, which it keeps.
fn float_of(
    stretch: Option<&Stretch>,
    members: &[usize],
    own: impl Fn(usize) -> Option<(FloatTerms, i64)>,
) -> Option<(FloatTerms, i64)> {
    if let Some(Stretch::Float {
        grid,
        first,
        size,
        dtype,
    }) = stretch
    {
        let terms = FloatTerms {
            grid: *grid,
            first: *first,
            stride: 1,
        };
        // spaced in float64, which places no other labels
        return (&**dtype == "float64").then_some((terms, *size));
    }
    let &[one] = members else { return None };
    own(one).filter(|_| stretch.is_none())
}

/// An output's slice of its stretch's grid, and the step and exact terms
/// it then states: a slice of an exact grid its whole-tick step and, where
/// both are fractional, its own terms; of a float grid its step; an
/// output whose stretch has no grid neither.
fn stretch_of(
    piece: Piece,
    grid: &Grid,
    (step, exact): (Option<Bound>, Option<Terms>),
    time: bool,
    dtype: &Arc<str>,
) -> Result<(Option<Stretch>, Option<Bound>, Option<Terms>)> {
    let dtype = dtype.clone();
    Ok(match (piece, grid) {
        (Piece::Kept, _) => (None, step, exact),
        (Piece::Labels, _) | (Piece::Slice { .. }, Grid::None) => {
            (Some(Stretch::Labels), None, None)
        }
        (Piece::Slice { first, size }, Grid::Exact(g)) => {
            let piece = g.sliced(first as i128, 1, size)?;
            let tick = Frac::new(piece.num, piece.den).round() as i64;
            let step = match time {
                true => Bound::Ticks(tick),
                false => Bound::Num(tick as f64),
            };
            let exact = (g.den > 1 && piece.den > 1).then(|| Terms::of(&piece, size));
            let grid = *g;
            (
                Some(Stretch::Exact {
                    grid,
                    first,
                    size,
                    dtype,
                }),
                Some(step),
                exact,
            )
        }
        (Piece::Slice { first, size }, Grid::Float(g)) => {
            let grid = *g;
            (
                Some(Stretch::Float {
                    grid,
                    first,
                    size,
                    dtype,
                }),
                Some(Bound::Num(g.step)),
                None,
            )
        }
    })
}

/// The step, and the exact grid behind it, that an output's `members` infer
/// by the labels read from their sources; None where not each holds some.
fn inferred<T: Label>(
    planner: &Planner<T>,
    planned: &super::planner::Plan<T>,
    members: &[usize],
    time: bool,
) -> Option<(Bound, Option<Terms>)> {
    let held = members.iter().map(|&m| {
        let labels = planner.rows.labels[planned.m_row[m]].as_ref()?;
        Some((labels, planned.m_lo[m], planned.m_hi[m]))
    });
    super::labels::inferred_step(&held.collect::<Option<Vec<_>>>()?, time)
}

/// Each output of one whole member, with that member's size.
fn whole_sizes(out: &mut Plan, rel: &Relation) {
    let mut held: HashMap<i64, (usize, &Member)> = HashMap::new();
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
}

/// A warning where a single sample exceeds the size asked in any
/// partition; the request as the caller gave it.
fn clamped(sizes: &[Size], name: &str) -> Option<Warning> {
    let clamped = sizes.iter().filter(|x| x.clamped).count();
    (clamped > 0).then(|| Warning {
        category: Category::User,
        template: format!(
            "A single sample along {} is larger than the requested size of {{}} in {} \
             partition(s), so those patches contain one sample each and exceed the request. \
             Chunk another dimension first to make them smaller.",
            escape(&py_repr(name)),
            clamped
        ),
        args: vec![Arg::Input(0)],
    })
}

/// The warning that a stretch's grid moved a member's labels by more than a
/// step, stating the largest move.
fn moved(members: &[Member]) -> Option<Warning> {
    let shifts = members.iter().filter_map(|m| m.record.as_ref());
    let most = shifts.map(|r| r.shift).fold(0.0, f64::max);
    (most > 1.0).then(|| Warning {
        category: Category::User,
        template: "Joining moved labels by up to {:.3g} steps; each stretch of patches is \
                   spread over one grid. Use dc.config_context(sampling_group_tolerance=...) \
                   to keep patches of other rates apart."
            .into(),
        args: vec![most.into()],
    })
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

/// The refusal of windows that no stretch fills, by the dimension, the
/// longest stretch, the length asked for and its unit.
pub const TOO_SHORT: &str = "Could not chunk. The longest contiguous segment along {} is {}, \
    shorter than the requested chunk value of {}{}. Use a smaller chunk value, a larger \
    tolerance to join segments separated by gaps, or keep_partial=True to keep the short segments.";

/// That of aligned windows, by the dimension, the length and its unit.
pub const UNALIGNED: &str = "Could not chunk. No contiguous segment along {} holds a whole \
    window of {}{} that starts at a multiple of the windows' distance (align). Use a smaller \
    chunk value, a larger tolerance to join segments separated by gaps, or keep_partial=True to \
    keep parts of windows.";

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
    if let Some((length, _)) = args.samples {
        let longest = planner.grids.iter().map(Grid::count).max().unwrap_or(0);
        let longest = format!("{longest} samples");
        return err!(
            NoOutput,
            TOO_SHORT,
            py_repr(name),
            longest,
            length,
            " samples"
        );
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
    let (given, unit) = if time { (1, " s") } else { (0, "") };
    let (name, requested) = (py_repr(name), Arg::Input(given));
    match args.align {
        true => err!(NoOutput, UNALIGNED, name, requested, unit),
        false => err!(NoOutput, TOO_SHORT, name, longest, requested, unit),
    }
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
    let rows = &planner.parts.order[start..end];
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
            rows,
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
    let cut = Cut {
        length,
        overlap,
        align: false,
        counted: false,
    };
    Ok((cut, size))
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
        let delta = crate::coords::numbers::np_max(next - starts[j], spans[j]);
        let density = count / delta;
        if density.is_finite() && density > 0.0 && (best.is_nan() || density > best) {
            best = density;
        }
    }
    let packing = best * step_float;
    if packing < 1.0 + 1e-9 { 1.0 } else { packing }
}
