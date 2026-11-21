//! `chunk` over a relation (`chunk_plan.build_chunk_plan`): the rows of a
//! dimension cut into cells and stretches, each stretch's grid fitted and
//! cut into windows, every window mapped onto the rows feeding it, and the
//! attrs each output carries policed.

use std::sync::Arc;

use arrow_array::Array;

use super::along::{self, Item, Read, Units};
use super::cells::{Key, frame_columns, values};
use super::error::{Category, Class, Error, Result, Warning};
use super::grids::{Exact, Grid};
use super::lattice::Label;
use super::numbers::{Num, rint};
use super::planner::{Cut, Kinds, Piece, Planner, Rows};
use super::report::{Tolerances, adopt, cell_labels, group_names};
use super::seams::{SeamInput, seams};
use crate::relation::defs::Bound;
use crate::relation::{Family, Relation};
use crate::values::DType;

/// How conflicting attrs within an output are settled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conflict {
    Raise,
    Drop,
    KeepFirst,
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
    /// Per relation row, the frame keeps its source's untrimmed first
    /// label: the frame's untrimmed envelopes, or a plan member's source
    /// range (`_with_source_range`).
    pub sourced: &'a [bool],
    /// The length or overlap is a quantity, resolved per partition.
    pub per_partition: bool,
    /// The length is a data size.
    pub data_size: bool,
    /// The dimensions a view's selections trim, whose identities are stale.
    pub trimmed: &'a [String],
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
    /// The numpy kind of the frame's envelopes ('M', 'm', 'i' or 'f').
    pub kind: char,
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
        grid: Exact,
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
    /// The relation row its partition's carried columns are read from.
    pub first: usize,
    pub lo: Bound,
    pub hi: Bound,
    pub step: Option<Bound>,
    /// An exact grid's `(num, den, phase, len)` the envelope cannot state.
    pub grid: Option<[i64; 4]>,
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
}

/// A chunk plan.
#[derive(Clone, Debug)]
pub struct Plan {
    pub family: Option<Family>,
    /// The frame columns policed per partition, in frame order.
    pub policed: Vec<String>,
    pub outputs: Vec<Output>,
    pub members: Vec<Member>,
    pub warnings: Vec<Warning>,
    /// A seam only `tolerance` joins is wider than 1.5 steps.
    pub tolerance_spread: bool,
    /// Partitions a single sample of exceeded the requested size.
    pub clamped: usize,
}

/// The frame columns `conflict` polices: the public ones but the source
/// columns, the lineage ids and the chunked dimension's own envelope.
pub fn policed(rel: &Relation, cands: &Relation, name: &str) -> Vec<String> {
    let skip = [
        "source_path",
        "source_format",
        "source_version",
        "source_patch_key",
        "origin_id",
        "data_id",
        "patch_id",
        "processing_id",
    ];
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

/// A coordinate envelope column's values as group keys.
fn envelope_values(rel: &Relation, column: &str) -> Option<Vec<Key>> {
    let (name, end) = ["_min", "_max", "_step"]
        .iter()
        .find_map(|e| column.strip_suffix(e).map(|n| (n, *e)))?;
    let n = rel.len();
    let mut out = vec![Key::Missing; n];
    let shown = along::shown(rel, name);
    for col in rel.coords_named(name).filter(|c| shown.contains(&c.family)) {
        let b = match end {
            "_min" => &col.lo,
            "_max" => &col.hi,
            _ => &col.step,
        };
        for (i, slot) in out.iter_mut().enumerate() {
            if !col.held(i) || b.is_null(i) {
                continue;
            }
            *slot = match b {
                crate::relation::Bounds::Num(a) => Key::Num(if a.value(i) == 0.0 {
                    0f64.to_bits()
                } else {
                    a.value(i).to_bits()
                }),
                crate::relation::Bounds::Ticks(a) => Key::Ticks(a.value(i), true),
                crate::relation::Bounds::Str(a) => Key::Str(Arc::from(a.value(i))),
            };
        }
    }
    Some(out)
}

/// A frame column's values as group keys: an envelope's, an attr's, a
/// base column's.
pub fn column_values(rel: &Relation, cands: &Relation, column: &str) -> Vec<Key> {
    let _ = cands;
    envelope_values(rel, column).unwrap_or_else(|| values(rel, column))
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
    if x.is_nan() {
        return None;
    }
    Some(if time {
        Bound::Ticks(x.f() as i64)
    } else {
        Bound::Num(x.f())
    })
}

/// numpy's `str` of a duration or a number, as an error message shows it.
fn shown(x: Num, time: bool) -> String {
    if time {
        format!("{} nanoseconds", x.f() as i64)
    } else {
        match x {
            Num::I(v) | Num::WI(v) => v.to_string(),
            _ => super::report::python_float(x.f()),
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
            along::py_repr(name)
        )));
    }
    let group = group_names(args.group, args.kind_names, &columns)?;
    let policed = policed(rel, cands, name);
    let mut out = Plan {
        family: None,
        policed: policed.clone(),
        outputs: vec![],
        members: vec![],
        warnings: vec![],
        tolerance_spread: false,
        clamped: 0,
    };
    let present: Vec<usize> = (0..rel.len())
        .filter(|&i| !rel.rows.emptied.value(i))
        .collect();
    let mut read = along::read(rel, cands, name)?;
    out.family = read.family;
    along::normalize_units(rel, &mut read, &present, host)?;
    let rows = along::usable(
        rel,
        &read,
        &present,
        args.raise_missing,
        "chunk dimension",
        "chunking",
    )?;
    let items = along::items(rel, &read, &rows, args.sourced, true);
    if items.is_empty() {
        let _ = Tolerances::begin(host)?;
        return Ok(out);
    }
    let family = read.family.expect("rows hold the dimension");
    let time = matches!(family, Family::Time | Family::Dur);
    let positions: Vec<usize> = items.iter().map(|x| x.pos).collect();
    let ticks = time || along::counts_ticks(&read, &positions);
    if ticks {
        plan_as::<i64>(
            rel, &read, &items, &group, &policed, args, host, out, time, spread,
        )
    } else {
        plan_as::<f64>(
            rel, &read, &items, &group, &policed, args, host, out, time, spread,
        )
    }
}

#[allow(clippy::too_many_arguments)]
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
) -> Result<Plan> {
    let name = args.name;
    let family = read.family.expect("rows hold the dimension");
    let n = items.len();
    let codes = cell_labels::<T>(rel, read, items, group, args.sampling_tolerance);
    let (steps, adopted) = adopt(items, &codes);
    let max_shift = Tolerances::begin(host)?;
    let kind = match family {
        Family::Time => 'M',
        Family::Dur => 'm',
        _ if T::TICKS => 'i',
        _ => 'f',
    };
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
    let mut sources = read.clone();
    for item in items {
        sources.source_lo[item.pos] = item.source;
    }
    let known: Vec<bool> = items.iter().map(|x| !x.modified).collect();
    let lattice = along::lattice::<T>(&sources, &positions, &low, &steps, &known, true);
    let narrow: Vec<bool> = positions
        .iter()
        .map(|&i| read.coord_dtype[i].as_deref() == Some("float32"))
        .collect();
    let patch_row: Vec<i64> = positions
        .iter()
        .map(|&i| rel.rows.patch_row.value(i))
        .collect();
    let descending: Vec<bool> = steps.iter().map(|&s| s < 0.0).collect();
    let judged = seams(&SeamInput {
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
    out.tolerance_spread =
        (0..n).any(|k| judged.by_tolerance[k] && judged.keep[k] && judged.seam[k] > 1.5 + 1e-9);
    *spread = out.tolerance_spread;
    let as_num = |x: f64| if time { Num::I(x as i64) } else { Num::F(x) };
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
            .map(|&s| (!s.is_nan()).then(|| as_num(s)))
            .collect(),
        stretch: judged.stretch.clone(),
        lo: judged.lo.clone(),
        hi: judged.hi.clone(),
        keep: judged.keep.clone(),
        first: judged.first.clone(),
        last: judged.last.clone(),
        own: judged.own.clone(),
        pos: judged.pos.clone(),
        count: judged.count.clone(),
        forward: judged.forward.clone(),
        dropped: judged.dropped.clone(),
        narrow,
        dtype: Some(dtype),
        grid: Some(positions.iter().map(|&i| read.grid[i]).collect()),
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
    let kept: Vec<usize> = (0..n).filter(|&k| judged.keep[k]).collect();
    let klat = lattice.take(&kept);
    let own_min: Vec<Option<T>> = kept.iter().map(|&k| known[k].then_some(low[k])).collect();
    let own_max: Vec<Option<T>> = kept.iter().map(|&k| known[k].then_some(high[k])).collect();
    let planner = Planner::new(planner_rows, kinds, klat, (own_min, own_max), max_shift)?;
    let n_parts = planner.parts.starts.len();
    // each partition's length and overlap
    let mut deferred: Option<Error> = None;
    let mut stop_at = n_parts;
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
            match part_cut(
                rel,
                read,
                &planner,
                items,
                part,
                kind,
                host,
                &mut out.clamped,
            ) {
                Ok(cut) => cuts.push(cut),
                Err(e) => {
                    deferred = Some(e);
                    stop_at = part;
                    break;
                }
            }
        }
        while cuts.len() < n_parts {
            cuts.push(Cut {
                length: Num::I(1),
                overlap: None,
            });
        }
        Some(cuts)
    };
    let planned = planner.plan(cuts.as_deref(), args.keep_partial, stop_at)?;
    if let Some((why, _)) = planned.deferred {
        deferred = Some(why.error());
    }
    // police the partitions which produced outputs, the earlier first
    let row_part: Vec<usize> = (0..n).map(|k| planner.parts.row_part[k]).collect();
    let column_keys: Vec<Vec<Key>> = policed
        .iter()
        .map(|c| {
            let v = column_values(rel, rel, c);
            positions.iter().map(|&i| v[i].clone()).collect()
        })
        .collect();
    let codes_of = |keys: &Vec<Key>| -> Vec<i64> {
        super::cells::ngroup(&keys.iter().map(|k| vec![k.clone()]).collect::<Vec<_>>())
    };
    let police_codes: Vec<Vec<i64>> = column_keys.iter().map(codes_of).collect();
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
        &police_codes,
        &owned,
        args.conflict == Conflict::Raise,
        args.conflict == Conflict::KeepFirst,
    );
    if let Some((_, c)) = raising {
        return Err(Error::new(
            Class::CoordMerge,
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
        let mut exact =
            planned.out_grid[j].map(|g| [g[0] as i64, g[1] as i64, g[2] as i64, g[3] as i64]);
        let stretch = match (piece, grid) {
            (Piece::Kept, _) => None,
            (Piece::Labels, _) | (Piece::Slice { .. }, Grid::None) => {
                step = None;
                exact = None;
                Some(Stretch::Labels)
            }
            (Piece::Slice { first, size }, Grid::Exact(g)) => {
                let piece = g.sliced(first as i128, 1, size);
                let tick = round_fraction(piece.num, piece.den) as i64;
                step = Some(if time {
                    Bound::Ticks(tick)
                } else {
                    Bound::Num(tick as f64)
                });
                exact = (g.den > 1 && piece.den > 1).then_some([
                    piece.num as i64,
                    piece.den as i64,
                    piece.phase as i64,
                    size,
                ]);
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
        });
    }
    // an output of one whole member states its size
    for o in out.outputs.iter_mut() {
        let held: Vec<&Member> = out.members.iter().filter(|m| m.output == o.id).collect();
        if let [one] = held.as_slice()
            && !one.modified
        {
            let r = &rel.rows;
            let i = one.row;
            o.size = (r.data_size.is_valid(i) && !r.forgot.value(i)).then(|| r.data_size.value(i));
        }
    }
    if out.clamped > 0 {
        out.warnings.push(Warning {
            category: Category::User,
            message: format!(
                "A single sample along {} is larger than the requested size of {{value}} in {} \
                 partition(s), so those patches contain one sample each and exceed the request. \
                 Chunk another dimension first to make them smaller.",
                along::py_repr(name),
                out.clamped
            ),
        });
    }
    Ok(out)
}

/// A resolved plain length as the planner's number.
fn plain(x: Length) -> Num {
    match x {
        Length::Num(n) => n,
        Length::Bytes(b) => Num::F(b),
    }
}

/// Python's `round` of a fraction: to the nearest, ties to even.
fn round_fraction(num: i128, den: i128) -> i128 {
    super::numbers::round_fraction(num, den)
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
        return Error::chunk(format!(
            "Could not chunk. The requested chunk length {{value}} is shorter than the sample \
             step along {} ({least}). Use a larger chunk length.",
            along::py_repr(name)
        ));
    }
    if args.merge || args.data_size {
        return Error::chunk("Could not chunk. No segments with sufficient length found.");
    }
    // the longest stretch, in the partition's own unit
    let mut best: Option<(usize, f64)> = None;
    for p in 0..n_parts {
        let span = planner.parts.high[p].minus(planner.parts.low[p]).f()
            + planner.parts.step[p].map_or(f64::NAN, |s| s.abs().f());
        if best.is_none_or(|(_, b)| span > b || (b.is_nan() && !span.is_nan())) {
            best = Some((p, span));
        }
    }
    let (p, longest) = best.expect("a partition");
    let unit = planner.parts.order[planner.parts.starts[p]];
    let unit = units_of(unit).unwrap_or_default();
    let longest = if time {
        format!("{} s", super::report::python_float(longest / 1e9))
    } else {
        let int = planner.parts.step[p].is_some_and(|s| matches!(s, Num::I(_) | Num::WI(_)));
        let text = if int && T::TICKS {
            (longest as i64).to_string()
        } else {
            super::report::python_float(longest)
        };
        format!("{text} {unit}").trim().to_string()
    };
    let requested = if time { "{seconds} s" } else { "{value}" };
    Error::chunk(format!(
        "Could not chunk. The longest contiguous segment along {} is {longest}, shorter than \
         the requested chunk value of {requested}. Use a smaller chunk value, a larger \
         tolerance to join segments separated by gaps, or keep_partial=True to keep the short \
         segments.",
        along::py_repr(name)
    ))
}

/// One partition's length and overlap, sizes made lengths.
#[allow(clippy::too_many_arguments)]
fn part_cut<T: Label>(
    rel: &Relation,
    read: &Read,
    planner: &Planner<T>,
    items: &[Item],
    part: usize,
    kind: char,
    host: &mut dyn Host,
    clamped: &mut usize,
) -> Result<Cut> {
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
    let time = kind == 'M' || kind == 'm';
    // the partition's smallest step, or its grid's spacing floored to a tick
    let size_step: f64 = match &planner.grids[part] {
        Grid::Exact(g) => (g.num.abs() / g.den) as f64,
        Grid::Float(g) => g.step.abs(),
        Grid::None => rows
            .iter()
            .filter_map(|&k| planner.rows.step[k])
            .map(|s| s.f().abs())
            .fold(f64::NAN, f64::min),
    };
    let mut resolve = |x: Length, is_overlap: bool| -> Result<Num> {
        let Length::Bytes(bytes) = x else {
            return Ok(match x {
                Length::Num(n) => n,
                Length::Bytes(_) => unreachable!(),
            });
        };
        let sign = if bytes < 0.0 { -1.0 } else { 1.0 };
        let (samples, was_clamped) = size_samples(
            rel,
            read,
            planner,
            items,
            &rows,
            bytes.abs(),
            size_step,
            time,
        )?;
        if !is_overlap && was_clamped {
            *clamped += 1;
        }
        let length = samples as f64 * size_step * sign;
        Ok(if time {
            Num::I(length as i64)
        } else {
            Num::F(length)
        })
    };
    let length = resolve(length, false)?;
    let overlap = match overlap {
        Some(o) => Some(resolve(o, true)?),
        None => None,
    };
    Ok(Cut { length, overlap })
}

/// The samples a data size holds along the dimension in one partition
/// (`_size_to_length`), and whether one sample already exceeded it.
#[allow(clippy::too_many_arguments)]
fn size_samples<T: Label>(
    rel: &Relation,
    read: &Read,
    planner: &Planner<T>,
    items: &[Item],
    rows: &[usize],
    bytes: f64,
    size_step: f64,
    time: bool,
) -> Result<(i64, bool)> {
    let name = &*read.name;
    let positions: Vec<usize> = rows.iter().map(|&k| items[k].pos).collect();
    let names: Vec<Arc<str>> = positions
        .iter()
        .filter_map(|&i| {
            let d = &rel.rows.dtype;
            d.is_valid(i).then(|| Arc::from(d.value(i)))
        })
        .collect();
    let dtype = combined(&names);
    let Some(dtype) = DType::named(&dtype) else {
        return Err(Error::chunk(format!(
            "Cannot chunk by data size along {}: the patch relation carries no dtype \
             information. Hand-built dataframes and spools indexed by an older DASCore lack it; \
             delete and rebuild the index, or pass an explicit length instead of a size.",
            along::py_repr(name)
        )));
    };
    let Some(slab) = slab_samples(rel, name, &positions) else {
        return Err(Error::chunk(format!(
            "Cannot chunk by data size along {}: the sample count of another dimension cannot \
             be determined from its envelope (missing or non-uniform sampling).",
            along::py_repr(name)
        )));
    };
    let step = if time { size_step / 1e9 } else { size_step };
    if !step.is_finite() || step == 0.0 {
        return Err(Error::chunk(format!(
            "Cannot chunk by data size along {}: the sampling interval is unknown.",
            along::py_repr(name)
        )));
    }
    let per_sample = dtype.itemsize() as f64 * slab as f64;
    let samples = (bytes / per_sample).floor() as i64;
    let clamped = samples < 1;
    let samples = samples.max(1);
    let packing = packing(planner, rows, time, step);
    Ok((((samples as f64 / packing).floor() as i64).max(1), clamped))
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
        let shown = along::shown(rel, dim);
        for (k, &i) in positions.iter().enumerate() {
            let col = rel
                .coords_named(dim)
                .find(|c| c.held(i) && shown.contains(&c.family))?;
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
        .map(|&k| r.step[k].map_or(f64::NAN, |s| s.f().abs() / scale))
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
