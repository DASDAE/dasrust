//! `concatenate` over a relation (`chunk_plan.build_concat_plan`): rows
//! partitioned as `chunk` partitions them, by kind, dims, the other
//! dimensions' identities and how the dimension is spelled, then laid in
//! the order of the dimension and bundled by a count. No gap test, no
//! overlap trimmed, no grid fitted.

use std::sync::Arc;

use arrow_array::Array;

use super::along::{self, Origin, Units};
use super::cells::{Key, ngroup, values};
use super::framing;
use super::output::{Conflict, Member, Mode, Output, Plan};
use super::planner::{Members, OnGrid, carry_grids};
use super::police;
use crate::error::{Category, Error, Result, Warning, escape};
use crate::relation::defs::{Bound, RunRow, Terms};
use crate::relation::{Family, Relation};
use crate::values::text::py_repr;

/// What `concatenate` was asked.
pub struct Args<'a> {
    pub name: &'a str,
    /// Rows per output; None for a whole partition.
    pub count: Option<usize>,
    pub conflict: Conflict,
    pub group: Option<&'a [String]>,
    pub kind_names: &'a [String],
    /// The relation listing the runs of each row's coordinates, and its
    /// row there: an output keeps its members' whatever a selection left.
    pub index: (&'a Relation, &'a [Option<usize>]),
    /// Per row: where its samples count from.
    pub origins: &'a [Origin],
}

/// Refuse a new dimension whose envelope columns attrs already name on a
/// row holding no coordinate of it, which they would then describe.
fn collision(rel: &Relation, name: &str, rows: &[usize]) -> Result<()> {
    if rel
        .coords_named(name)
        .any(|c| rows.iter().any(|&i| c.held(i)))
    {
        // the coordinate's own columns stand in the frame, the attrs left out
        return Ok(());
    }
    let named: Vec<String> = ["_min", "_max", "_step", "_units"]
        .iter()
        .map(|e| format!("{name}{e}"))
        .filter(|x| rel.attrs_named(x).next().is_some())
        .collect();
    let states = |column: &str, i: usize| {
        let cols: Vec<_> = rel.attrs_named(column).collect();
        // a text attr shows its missing values as ""
        cols.iter().all(|a| a.kind == crate::relation::Kind::Str)
            || cols.iter().any(|a| match &a.values {
                crate::relation::AttrValues::Num(v) => v.is_valid(i) && !v.value(i).is_nan(),
                other => other.is_valid(i),
            })
    };
    if rows.iter().any(|&i| named.iter().any(|c| states(c, i))) {
        let listed: Vec<String> = named.iter().map(|x| py_repr(x)).collect();
        return Err(Error::parameter(format!(
            "Cannot concatenate along the new dimension {}: the attributes [{}] would \
             describe it. Rename them first.",
            py_repr(name),
            listed.join(", ")
        )));
    }
    Ok(())
}

/// A row's text labels' first and last along the dimension, where it
/// holds the dimension as text.
fn text_ends(rel: &Relation, read: &along::Read, i: usize) -> Option<(Arc<str>, Arc<str>)> {
    use crate::relation::Bounds;
    let col = rel.coords_named(&read.name).find(|c| {
        c.held(i) && c.family == Family::Str && read.row_family[i] == Some(Family::Str)
    })?;
    match (&col.lo, &col.hi) {
        (Bounds::Str(lo), Bounds::Str(hi)) if lo.is_valid(i) => Some((
            Arc::from(lo.value(i)),
            Arc::from(if hi.is_valid(i) {
                hi.value(i)
            } else {
                lo.value(i)
            }),
        )),
        _ => None,
    }
}

/// Whether a row states values along the dimension: a first label, as
/// dascore reads `{name}_min`, its last known or not.
fn states(rel: &Relation, read: &along::Read, i: usize) -> bool {
    rel.coords_named(&read.name)
        .any(|c| c.held(i) && read.row_family[i] == Some(c.family) && !c.lo.is_blank(i))
}

/// A row's value family along the dimension: "" where it states none.
fn family_text(rel: &Relation, read: &along::Read, i: usize) -> &'static str {
    if !states(rel, read, i) {
        return "";
    }
    match read.row_family[i] {
        Some(Family::Time) => "datetime",
        Some(Family::Dur) => "timedelta",
        Some(Family::Str) => "text",
        _ => "number",
    }
}

/// The plan `concatenate` makes of a relation, whose frame shows the rows
/// `cands` and has these `columns`.
pub fn plan(
    rel: &Relation,
    (cands, columns): (&Relation, &[String]),
    args: &Args<'_>,
    host: &mut dyn Units,
) -> Result<Plan> {
    let name = args.name;
    let group = framing::group_names(args.group, args.kind_names, columns)?;
    let present = framing::present(rel);
    let mut read = along::read(rel, name, &cands.shown(name));
    let mut out = Plan {
        mode: Mode::Concat,
        policed: police::policed(columns, name),
        group: group.clone(),
        ..Default::default()
    };
    if present.is_empty() {
        return Ok(out);
    }
    collision(rel, name, &present)?;
    let has_envelope = columns.contains(&format!("{name}_min"));
    let along: Vec<bool> = present.iter().map(|&i| read.is_dim[i]).collect();
    if has_envelope && along.iter().all(|&x| x) && present.iter().all(|&i| !states(rel, &read, i)) {
        out.warnings.push(Warning {
            category: Category::DasCore,
            template: escape(&format!(
                "Concatenating along {}, for which no patch holds values: the result's \
                 coordinate is all missing. This follows reducing the dimension with the default \
                 dim_reduce='empty'; reduce with dim_reduce='min' (or another reducer) to keep a \
                 label per patch.",
                py_repr(name)
            )),
            args: vec![],
        });
    }
    if has_envelope {
        along::normalize_numeric(rel, &mut read, &present, host)?;
    }
    let labels = partitions(rel, &read, (&present, &along), &group, has_envelope);
    let (perm, codes, rows_of) =
        bundles(&read, (&present, &along), &labels, has_envelope, args.count);
    let n_out = rows_of.len();
    // police the carried columns: a coordinate's envelope only where it is a dimension
    let police_codes = |c: usize| {
        let column = &out.policed[c];
        let v = police::column_values(rel, column, name, true);
        let blank = police::coordinate_of(column).filter(|x| *x != name);
        let missing = Key::Missing;
        super::cells::factorized(perm.iter().map(|&k| {
            let i = present[k];
            // (one whose labels are identified is alike, whatever its ends)
            let on = blank.is_none_or(|x| rel.has_dim(i, x) && !police::identified(rel, x, i));
            if on { &v[i] } else { &missing }
        }))
    };
    let row_part: Vec<usize> = codes.iter().map(|&c| c as usize).collect();
    let firsts: Vec<usize> = rows_of.iter().map(|rows| rows[0]).collect();
    let parts = (&row_part[..], &vec![true; n_out][..]);
    let keeps = police::carried(
        rel,
        (name, &out.policed),
        parts,
        &firsts,
        police_codes,
        args.conflict,
    )?;
    let data_units = values(rel, "data_units", true);
    let segment = whole_origins(rel, name);
    for (i, grid) in read.grid.iter_mut().enumerate() {
        // a row left one segment, or cut from one, counts on that one's
        if let Origin::Label(_, Some(own)) = segment[i].as_ref().unwrap_or(&args.origins[i]) {
            *grid = Some(*own);
        }
    }
    let grids = joined_grids(rel, &mut read, (&segment, args.origins), &rows_of);
    for (o, rows) in rows_of.iter().enumerate() {
        let first = rows[0];
        let dims = rel
            .rows
            .dims
            .is_valid(first)
            .then(|| rel.rows.dims.value(first));
        let new_dim = dims.is_some_and(|d| !d.split(',').any(|x| x == name));
        let (mut lo, mut hi) = envelope(rel, &read, rows, has_envelope);
        let units = rows
            .iter()
            .find_map(|&i| read.units[i].clone().filter(|u| !u.is_empty()));
        let mut step = if has_envelope {
            concatenated_step(&read, rows)
        } else {
            None
        };
        let grid = match &grids {
            Some(grids) => {
                // rounded steps cannot tell whether patches follow in turn
                if rows
                    .iter()
                    .any(|&i| read.grid[i].is_some_and(|g| g.den > 1))
                {
                    let stated = read.env[first].and_then(|e| match e.ticks {
                        Some((.., s)) => s.map(Bound::Ticks),
                        None => (!e.step.is_nan()).then_some(Bound::Num(e.step)),
                    });
                    step = grids[o].and(stated);
                }
                grids[o]
            }
            None => None,
        };
        if new_dim {
            (lo, hi, step) = (None, None, None);
        }
        let dtype = data_dtype(rel, rows, args.conflict, &data_units);
        // (one segment on whole ticks has no others)
        let ticks = matches!(step, Some(Bound::Ticks(_)));
        let one = ticks || grid.is_some();
        let runs = if has_envelope && !new_dim && !one {
            segments(args.index, &read, rows, host)?
        } else {
            vec![]
        };
        let key = if !new_dim && lo.is_none() {
            member_key(rel, name, rows)
        } else {
            None
        };
        // a lone member loaded whole states its size
        let r = &rel.rows;
        let size = match rows.as_slice() {
            [one] => {
                (r.data_size.is_valid(*one) && !r.forgot.value(*one) && !r.modified.value(*one))
                    .then(|| r.data_size.value(*one))
            }
            _ => None,
        };
        let float = match rows.as_slice() {
            [one] if step.is_some() => along::float_terms(rel, &read, *one),
            _ => None,
        };
        let members = rows.iter().map(|&i| Member {
            segment: segment[i].clone(),
            ..member(rel, &read, o as i64, i)
        });
        out.members.extend(members);
        out.outputs.push(Output {
            id: o as i64,
            family: rows
                .iter()
                .find_map(|&i| read.row_family[i])
                .unwrap_or(Family::Num),
            first,
            lo,
            hi,
            step,
            grid,
            float,
            stretch: None,
            dtype,
            // whole numbers that count ticks are planned in them, as times are
            coord_dtype: (read.coord_dtype[first].clone()).filter(|d| {
                let alike = |&i: &usize| read.coord_dtype[i].as_ref() == Some(d);
                let whole = d.contains("int") && along::counts_ticks(&read, rows);
                float.is_some() || (whole && rows.iter().all(alike))
            }),
            units,
            carried: (0..out.policed.len()).map(|c| keeps[c][o]).collect(),
            size,
            new_dim,
            runs,
            key,
        });
    }
    Ok(out)
}

/// Where each row's samples count from, where its coordinate was read or
/// lists runs (`along::whole_origin`).
fn whole_origins(rel: &Relation, name: &str) -> Vec<Option<Origin>> {
    let of = |i| {
        let col = rel.coords_named(name).find(|c| c.held(i))?;
        along::whole_origin(rel.defs.get(col.def.value(i)))
    };
    (0..rel.len()).map(of).collect()
}

/// The exact grid of each output whose rows follow in turn on one, where
/// any row states a fractional one; None where none does. Rows of whole
/// numbers on one then state their first and last labels, for the bounds of
/// the range that cut them; one with a label just outside its ends, where
/// positions counted by a rounded step may have left them, counts on none, nor
/// does one that holds a part of its grid's samples, as a flag leaves it.
fn joined_grids(
    rel: &Relation,
    read: &mut along::Read,
    (segment, origins): (&[Option<Origin>], &[Origin]),
    rows_of: &[Vec<usize>],
) -> Option<Vec<Option<Terms>>> {
    let fractional = |g: &Option<Terms>| g.is_some_and(|g| g.den > 1);
    if !read.grid.iter().any(fractional) {
        return None;
    }
    let def = |i: usize| {
        let col = rel.coords_named(&read.name).find(|c| c.held(i))?;
        Some(rel.defs.get(col.def.value(i)))
    };
    let ends = |read: &along::Read, i: usize| {
        let e = read.env[i]?;
        match e.ticks {
            Some((lo, hi, _)) => Some((lo, hi)),
            None => Some((Bound::Num(e.lo).whole()?, Bound::Num(e.hi).whole()?)),
        }
    };
    let on = |i: usize| {
        let (low, _) = ends(read, i)?;
        let origin = segment[i].as_ref().unwrap_or(&origins[i]);
        let grid = read.grid[i]?;
        let first = match rel.rows.modified.value(i) {
            true => origin.counted(def(i)?).0?.whole()?,
            false => low,
        };
        OnGrid::of(&grid, first)
    };
    let mut rows: Vec<Option<OnGrid>> = (0..rel.len()).map(on).collect();
    for (i, row) in rows.iter_mut().enumerate() {
        let stated = read.env[i].filter(|e| e.ticks.is_none());
        let (Some(grid), Some(mut e)) = (&*row, stated) else {
            continue;
        };
        let (lo, hi) = (e.lo as i128, e.hi as i128);
        // (each step is rounded by half a tick at the most)
        let held = grid.part(lo, hi).count;
        let off = i128::from(held);
        let own = read.grid[i].is_some_and(|g| (g.num as f64 / g.den as f64 - e.step).abs() < 1.0);
        if own && held == grid.part(lo - off, hi + off).count {
            let (first, last) = grid.labels(lo, hi);
            (e.lo, e.hi) = (first as f64, last as f64);
            read.env[i] = Some(e);
        } else {
            *row = None;
        }
    }
    let mut members = Members::default();
    let (mut starts, mut stops) = (vec![], vec![]);
    for (o, held) in rows_of.iter().enumerate() {
        let ends = |&i: &usize| ends(read, i).map(|(lo, hi)| (i128::from(lo), i128::from(hi)));
        let stated = held.iter().filter_map(ends);
        starts.push(stated.clone().map(|e| e.0).min().unwrap_or(0));
        stops.push(stated.map(|e| e.1).max().unwrap_or(0));
        for i in held {
            let (lo, hi) = ends(i).unwrap_or((0, 0));
            members.out.push(o as i64);
            members.row.push(*i);
            members.lo.push(lo);
            members.hi.push(hi);
        }
    }
    let ids: Vec<i64> = (0..rows_of.len() as i64).collect();
    Some(carry_grids(&rows, &members, &ids, &starts, &stops))
}

/// The partition of each present row: `chunk`'s, by kind, dims and the
/// other dimensions' identities, then by how the row spells the dimension,
/// its units and value family; a row stating no spelling follows the one
/// the stated rows of its partition share.
fn partitions(
    rel: &Relation,
    read: &along::Read,
    (present, along): (&[usize], &[bool]),
    group: &[String],
    has_envelope: bool,
) -> Vec<i64> {
    let name = &*read.name;
    let spelling: Vec<String> = present
        .iter()
        .zip(along)
        .map(|(&i, &on)| {
            if !on {
                return "|".to_string();
            }
            let unit = match (&read.units[i], states(rel, read, i)) {
                (_, false) if has_envelope => String::new(),
                (Some(u), _) if !u.is_empty() => u.to_string(),
                _ => "unitless".to_string(),
            };
            format!("{unit}|{}", family_text(rel, read, i))
        })
        .collect();
    let groups: Vec<Vec<Key>> = group.iter().map(|g| values(rel, g, true)).collect();
    let base = super::cells::group_codes(rel, name, present, &groups, None);
    // a row stating no spelling follows the one its base's stated rows share
    let n = present.len();
    let mut spelled = spelling.clone();
    let stated = |s: &str| !s.trim_matches('|').is_empty();
    let groups = base.iter().map(|&b| b + 1).max().unwrap_or(0) as usize;
    let mut distinct: Vec<Vec<&str>> = vec![vec![]; groups];
    for k in 0..n {
        if stated(&spelling[k]) && !distinct[base[k] as usize].contains(&spelling[k].as_str()) {
            distinct[base[k] as usize].push(&spelling[k]);
        }
    }
    for k in 0..n {
        if !stated(&spelling[k]) && distinct[base[k] as usize].len() == 1 {
            spelled[k] = distinct[base[k] as usize][0].to_string();
        }
    }
    ngroup(
        &(0..n)
            .map(|k| {
                vec![
                    Key::Ticks(base[k], false),
                    Key::Str(Arc::from(spelled[k].as_str())),
                ]
            })
            .collect::<Vec<_>>(),
    )
}

/// The present rows in the order of the dimension within each partition,
/// bundled by `count`, outputs in order of first appearance: the order as
/// positions into `present`, each one's output, and each output's rows.
fn bundles(
    read: &along::Read,
    (present, along): (&[usize], &[bool]),
    labels: &[i64],
    has_envelope: bool,
    count: Option<usize>,
) -> (Vec<usize>, Vec<i64>, Vec<Vec<usize>>) {
    let n = present.len();
    let mut within = vec![0f64; n];
    if has_envelope {
        let mut first_of =
            vec![usize::MAX; labels.iter().map(|&l| l + 1).max().unwrap_or(0) as usize];
        for (k, &l) in labels.iter().enumerate() {
            let slot = &mut first_of[l as usize];
            if *slot == usize::MAX {
                *slot = k;
            }
        }
        let start = rank(read, present, true);
        let stop = rank(read, present, false);
        for k in 0..n {
            let head = present[first_of[labels[k] as usize]];
            let step = read.env[head].map_or(f64::NAN, |e| e.step);
            let direction = if step.is_nan() || step == 0.0 {
                f64::NAN
            } else {
                step.signum()
            };
            let w = if direction < 0.0 { -stop[k] } else { start[k] };
            within[k] = if direction.is_nan() || !along[k] {
                0.0
            } else if w.is_nan() {
                f64::INFINITY
            } else {
                w
            };
        }
    }
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(|&a, &b| {
        labels[a]
            .cmp(&labels[b])
            .then(
                within[a]
                    .partial_cmp(&within[b])
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then(a.cmp(&b))
    });
    // bundled by the count, outputs in order of first appearance: the
    // permutation holds each partition's rows together, its runs in turn
    let mut codes = vec![0i64; n];
    let (mut last, mut at, mut code) = (None, 0usize, -1i64);
    for (j, &k) in perm.iter().enumerate() {
        let p = labels[k];
        if last.is_none_or(|(q, _)| q != p) {
            at = 0;
        }
        let key = (p, count.map_or(0, |c| at / c));
        at += 1;
        if last != Some(key) {
            (last, code) = (Some(key), code + 1);
        }
        codes[j] = code;
    }
    let n_out = (code + 1) as usize;
    let mut rows_of: Vec<Vec<usize>> = vec![vec![]; n_out];
    for (&k, &c) in perm.iter().zip(&codes) {
        rows_of[c as usize].push(present[k]);
    }
    (perm, codes, rows_of)
}

/// An output's envelope along the dimension, where its members state one:
/// text labels' least first and greatest last where every member holds
/// them, else the members' least start and greatest stop.
fn envelope(
    rel: &Relation,
    read: &along::Read,
    rows: &[usize],
    has_envelope: bool,
) -> (Option<Bound>, Option<Bound>) {
    let held: Vec<along::Env> = rows.iter().filter_map(|&i| read.env[i]).collect();
    let (mut lo, mut hi) = (None, None);
    let text: Vec<Option<(Arc<str>, Arc<str>)>> =
        rows.iter().map(|&i| text_ends(rel, read, i)).collect();
    if text.iter().any(Option::is_some) {
        // labels have no missing value, so a member stating none
        // leaves the output's envelope undecided
        if has_envelope && text.iter().all(Option::is_some) {
            let ends = text.iter().flatten();
            lo = ends.clone().map(|e| e.0.clone()).min().map(Bound::Str);
            hi = ends.map(|e| e.1.clone()).max().map(Bound::Str);
        }
    } else if has_envelope && !held.is_empty() {
        lo = Some(extreme(&held, true));
        hi = Some(extreme(&held, false));
    }
    (lo, hi)
}

/// An output's data dtype: its members' combined, float where members of
/// several data units are converted to one.
fn data_dtype(rel: &Relation, rows: &[usize], conflict: Conflict, data_units: &[Key]) -> Arc<str> {
    let names: Vec<Arc<str>> = rows
        .iter()
        .map(|&i| {
            let d = &rel.rows.dtype;
            Arc::from(if d.is_valid(i) { d.value(i) } else { "" })
        })
        .collect();
    let uniform = names.iter().all(|x| *x == names[0]);
    let mut dtype = if uniform {
        names[0].clone()
    } else {
        super::chunk::combined(&names)
    };
    // members converted to one spelling of their data units float
    if conflict != Conflict::Raise && !dtype.is_empty() {
        let mut stated: Vec<&Key> = vec![];
        for &i in rows {
            let k = &data_units[i];
            if *k != Key::Missing && !stated.contains(&k) {
                stated.push(k);
            }
        }
        if stated.len() > 1 {
            dtype = super::chunk::combined(&[dtype, Arc::from("float64")]);
        }
    }
    dtype
}

/// A row as a member: with its envelope along the dimension, which a load
/// takes of it where a selection or an earlier plan cut it.
fn member(rel: &Relation, read: &along::Read, output: i64, i: usize) -> Member {
    let ends = match (text_ends(rel, read, i), read.env[i]) {
        (Some((lo, hi)), _) => Some((Bound::Str(lo), Bound::Str(hi), None)),
        (None, Some(e)) => Some(match e.ticks {
            Some((lo, hi, step)) => (Bound::Ticks(lo), Bound::Ticks(hi), step.map(Bound::Ticks)),
            None => {
                let step = (!e.step.is_nan()).then_some(Bound::Num(e.step));
                (Bound::Num(e.lo), Bound::Num(e.hi), step)
            }
        }),
        (None, None) => None,
    };
    let modified = ends.is_some() && read.is_dim[i] && rel.rows.modified.value(i);
    let (lo, hi, step) = ends.unwrap_or((Bound::Num(0.0), Bound::Num(0.0), None));
    Member {
        output,
        row: i,
        lo,
        hi,
        step,
        modified,
        units: read.units[i].clone(),
        segment: None,
        record: None,
    }
}

/// Dense ranks of the rows' starts (or stops) along the dimension.
fn rank(read: &along::Read, rows: &[usize], start: bool) -> Vec<f64> {
    let values: Vec<Option<(i128, f64)>> = rows
        .iter()
        .map(|&i| {
            read.env[i].map(|e| match e.ticks {
                Some((lo, hi, _)) => (if start { lo } else { hi } as i128, 0.0),
                None => (0, if start { e.lo } else { e.hi }),
            })
        })
        .collect();
    let order = |a: &(i128, f64), b: &(i128, f64)| {
        a.0.cmp(&b.0)
            .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    };
    let mut distinct: Vec<(i128, f64)> = values.iter().flatten().copied().collect();
    distinct.sort_by(order);
    distinct.dedup();
    values
        .iter()
        .map(|v| match v {
            None => f64::NAN,
            Some(x) => {
                let at = distinct.binary_search_by(|d| order(d, x)).expect("listed");
                (at + 1) as f64
            }
        })
        .collect()
}

/// The least start or greatest stop of an output's envelopes.
fn extreme(held: &[along::Env], least: bool) -> Bound {
    if let Some((lo, hi, _)) = held[0].ticks {
        let pick = held
            .iter()
            .filter_map(|e| e.ticks)
            .map(|t| if least { t.0 } else { t.1 })
            .fold(if least { lo } else { hi }, |a, b| {
                if least { a.min(b) } else { a.max(b) }
            });
        return Bound::Ticks(pick);
    }
    let pick = held
        .iter()
        .map(|e| if least { e.lo } else { e.hi })
        .fold(f64::NAN, |a, b| {
            if a.is_nan() || (least && b < a) || (!least && b > a) {
                b
            } else {
                a
            }
        });
    Bound::Num(pick)
}

/// The step of an output's joined coordinate, where it stays even: one
/// shared step, each member one step past the one before
/// (`_concatenated_steps`).
fn concatenated_step(read: &along::Read, rows: &[usize]) -> Option<Bound> {
    let envs: Vec<along::Env> = rows.iter().map(|&i| read.env[i]).collect::<Option<_>>()?;
    let first = envs[0];
    if envs.iter().any(|e| e.step.is_nan() || e.step != first.step) {
        return None;
    }
    for w in envs.windows(2) {
        let (a, b) = (w[0], w[1]);
        let follows = match (a.ticks, b.ticks) {
            (Some((alo, ahi, Some(s))), Some((blo, bhi, _))) => {
                if s >= 0 {
                    blo == ahi + s
                } else {
                    bhi == alo + s
                }
            }
            _ => {
                if first.step >= 0.0 {
                    b.lo == a.hi + a.step
                } else {
                    b.hi == a.lo + a.step
                }
            }
        };
        if !follows {
            return None;
        }
    }
    Some(match first.ticks {
        Some((_, _, Some(s))) => Bound::Ticks(s),
        _ => Bound::Num(first.step),
    })
}

/// The segments a concatenation's coordinate holds: each member's runs,
/// in the output's units, or the member as one run, joined where one
/// continues the run before exactly (`_segment_runs`); none unless there
/// are several.
fn segments(
    (index, at): (&Relation, &[Option<usize>]),
    read: &along::Read,
    rows: &[usize],
    units: &mut dyn Units,
) -> Result<Vec<RunRow>> {
    let mut out: Vec<RunRow> = vec![];
    for &i in rows {
        let runs = at[i].and_then(|k| {
            let mut held = index.coords_named(&read.name).filter(|c| c.held(k));
            let col = held.find(|c| Some(c.family) == read.row_family[i])?;
            Some(&index.defs.get(col.def.value(k)).runs)
        });
        if let Some(runs) = runs.filter(|r| r.len() > 1) {
            match (&read.from[i], &read.units[i]) {
                (Some((from, _)), Some(to)) => {
                    for run in runs {
                        out.push(converted(run, from, to, units)?);
                    }
                }
                _ => out.extend(runs.iter().cloned()),
            }
            continue;
        }
        let Some(e) = read.env[i] else {
            return Ok(vec![]);
        };
        if e.step.is_nan() {
            return Ok(vec![]);
        }
        let (low, high, step) = match e.ticks {
            Some((lo, hi, Some(s))) => (Bound::Ticks(lo), Bound::Ticks(hi), Bound::Ticks(s)),
            _ => (Bound::Num(e.lo), Bound::Num(e.hi), Bound::Num(e.step)),
        };
        let seconds = |b: &Bound| match b {
            Bound::Ticks(t) => *t as f64,
            Bound::Num(x) => *x,
            Bound::Str(_) => f64::NAN,
        };
        let mut count =
            ((seconds(&high) - seconds(&low)) / seconds(&step).abs()).round_ties_even() as i64 + 1;
        let (mut low, mut high) = (low, high);
        if let Some(prev) = out.pop_if(|prev| {
            if prev.step.as_ref() != Some(&step) {
                return false;
            }
            match (&low, &high, &prev.min, &prev.max, &step) {
                (
                    Bound::Ticks(l),
                    Bound::Ticks(h),
                    Some(Bound::Ticks(a)),
                    Some(Bound::Ticks(b)),
                    Bound::Ticks(s),
                ) => {
                    if *s > 0 {
                        l - b == *s
                    } else {
                        h - a == *s
                    }
                }
                (
                    Bound::Num(l),
                    Bound::Num(h),
                    Some(Bound::Num(a)),
                    Some(Bound::Num(b)),
                    Bound::Num(s),
                ) => {
                    if *s > 0.0 {
                        l - b == *s
                    } else {
                        h - a == *s
                    }
                }
                _ => false,
            }
        }) {
            count += prev.count;
            low = min_bound(&low, prev.min.as_ref().expect("a min"));
            high = max_bound(&high, prev.max.as_ref().expect("a max"));
        }
        out.push(RunRow {
            count,
            min: Some(low),
            max: Some(high),
            step: Some(step),
            grid: None,
        });
    }
    Ok(if out.len() < 2 { vec![] } else { out })
}

/// A number run in other units: its ends converted, its step the
/// distance its first two labels convert to.
fn converted(run: &RunRow, from: &str, to: &str, units: &mut dyn Units) -> Result<RunRow> {
    let (Some(Bound::Num(lo)), Some(Bound::Num(hi))) = (&run.min, &run.max) else {
        return Ok(run.clone());
    };
    let up = match &run.step {
        Some(Bound::Num(s)) => lo + s,
        _ => f64::NAN,
    };
    let x = units.convert(&[*lo, *hi, up], from, to)?;
    let step = matches!(run.step, Some(Bound::Num(_))).then(|| Bound::Num(x[2] - x[0]));
    Ok(RunRow {
        count: run.count,
        min: Some(Bound::Num(x[0])),
        max: Some(Bound::Num(x[1])),
        step,
        grid: None,
    })
}

pub(super) fn min_bound(a: &Bound, b: &Bound) -> Bound {
    match (a, b) {
        (Bound::Ticks(x), Bound::Ticks(y)) => Bound::Ticks((*x).min(*y)),
        (Bound::Num(x), Bound::Num(y)) => Bound::Num(x.min(*y)),
        _ => a.clone(),
    }
}

pub(super) fn max_bound(a: &Bound, b: &Bound) -> Bound {
    match (a, b) {
        (Bound::Ticks(x), Bound::Ticks(y)) => Bound::Ticks((*x).max(*y)),
        (Bound::Num(x), Bound::Num(y)) => Bound::Num(x.max(*y)),
        _ => a.clone(),
    }
}

/// The identity an output's value-less dimension takes from its members:
/// a lone member's own, a digest of several (`_member_key_digests`).
fn member_key(rel: &Relation, name: &str, rows: &[usize]) -> Option<Arc<str>> {
    let keys: Vec<Arc<str>> = rows
        .iter()
        .map(|&i| {
            rel.coords_named(name)
                .find(|c| c.held(i))
                .map(|c| rel.defs.get(c.def.value(i)).key.clone())
        })
        .collect::<Option<_>>()?;
    if let [one] = keys.as_slice() {
        return Some(one.clone());
    }
    let spelled: Vec<&str> = keys.iter().map(|k| &**k).collect();
    let digest = crate::values::ids::digest(&[spelled.join(",").as_bytes()]);
    Some(Arc::from(format!("cat:{digest}")))
}
