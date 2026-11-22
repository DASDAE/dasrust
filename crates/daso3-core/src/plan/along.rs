//! A relation read along one dimension, as the planner reads dascore's
//! frame: each row's envelope in the family the frame shows, its step,
//! units, stored dtype and exact grid, and its untrimmed first label
//! (`chunk_plan._prepare_relation`, `_integer_ticks`, `_sample_lattices`).

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::Array;

use super::error::{Class, Error, Result};
use super::lattice::{Label, Lattice};
use super::numbers::Num;
use crate::relation::defs::RunRow;
use crate::relation::{Bounds, Family, Relation};

/// What converts units, which only pint knows.
pub trait Units {
    /// The base units a unit's dimensionality reduces to.
    fn base(&mut self, unit: &str) -> Result<String>;
    /// Values converted from one unit to another.
    fn convert(&mut self, values: &[f64], from: &str, to: &str) -> Result<Vec<f64>>;
}

/// The family the frame shows a coordinate name's envelopes in, by the
/// candidates: `time` and `distance` show their hot family alone where any
/// row holds it, and leave other rows empty.
pub fn shown(cands: &Relation, name: &str) -> Vec<Family> {
    let mut families: Vec<Family> = vec![];
    for col in cands.coords_named(name) {
        if (0..cands.len()).any(|i| col.held(i)) && !families.contains(&col.family) {
            families.push(col.family);
        }
    }
    let hot = match name {
        "time" => Some(Family::Time),
        "distance" => Some(Family::Num),
        _ => None,
    };
    match hot.filter(|h| families.contains(h)) {
        Some(h) => vec![h],
        None => families,
    }
}

/// One row's envelope as the frame shows it.
#[derive(Clone, Copy, Debug)]
pub struct Env {
    pub lo: f64,
    pub hi: f64,
    /// NaN where the row states no step.
    pub step: f64,
    pub ticks: Option<(i64, i64, Option<i64>)>,
}

/// The rows of a dimension, in the relation's order, before any is dropped.
#[derive(Clone, Debug)]
pub struct Read {
    pub name: Arc<str>,
    /// The family the frame shows; None where nothing shows the name.
    pub family: Option<Family>,
    /// Each row's envelope, None where the frame shows none.
    pub env: Vec<Option<Env>>,
    pub units: Vec<Option<Arc<str>>>,
    pub coord_dtype: Vec<Option<Arc<str>>>,
    /// An exact grid's `(num, den, phase, len)`, where the row's
    /// definition states one its envelope cannot.
    pub grid: Vec<Option<[i64; 4]>>,
    /// The definition's untrimmed first label.
    pub source_lo: Vec<Option<Env>>,
    /// Whether the name is one of the row's dimensions.
    pub is_dim: Vec<bool>,
    /// Each row's own family, where the frame shows several in one
    /// column of objects.
    pub row_family: Vec<Option<Family>>,
    /// The spelling and envelope a row's units were normalized from.
    pub from: Vec<Option<(Arc<str>, Env)>>,
}

/// The exact grid a definition states where its envelope cannot, as the
/// frame's `_{name}_grid` holds it.
fn grid_of(def: &crate::relation::Def) -> Option<[i64; 4]> {
    match (def.terms, def.len) {
        (Some((n, d, o)), Some(len)) if d != 1 || o != 0 || n < 0 => Some([n, d, o, len]),
        _ => None,
    }
}

/// Read a name's envelopes off the rows, in the family the candidates
/// show; a frame mixing families shows objects, which planning refuses as
/// dascore's arithmetic on them does.
pub fn read(rel: &Relation, cands: &Relation, name: &str) -> Result<Read> {
    let families = shown(cands, name);
    if families.len() > 1 {
        return Err(Error::new(
            Class::Type,
            "float() argument must be a string or a real number, not 'Timedelta'",
        ));
    }
    read_shown(rel, name, &families)
}

/// Read a name's envelopes off the rows, each in its own family where the
/// frame shows several (a column of objects).
pub fn read_each(rel: &Relation, cands: &Relation, name: &str) -> Result<Read> {
    read_shown(rel, name, &shown(cands, name))
}

fn read_shown(rel: &Relation, name: &str, families: &[Family]) -> Result<Read> {
    let family = match families {
        [one] => Some(*one),
        _ => None,
    };
    let n = rel.len();
    let mut out = Read {
        name: Arc::from(name),
        family,
        env: vec![None; n],
        units: vec![None; n],
        coord_dtype: vec![None; n],
        grid: vec![None; n],
        source_lo: vec![None; n],
        from: vec![None; n],
        is_dim: (0..n)
            .map(|i| {
                rel.rows.dims.is_valid(i) && rel.rows.dims.value(i).split(',').any(|d| d == name)
            })
            .collect(),
        row_family: vec![None; n],
    };
    if families.is_empty() {
        return Ok(out);
    }
    for col in rel.coords_named(name) {
        for i in 0..n {
            if !col.held(i) {
                continue;
            }
            // the units and dtype columns state every family's rows
            if col.units.is_valid(i) {
                out.units[i] = Some(Arc::from(col.units.value(i)));
            }
            if col.dtype.is_valid(i) {
                out.coord_dtype[i] = Some(Arc::from(col.dtype.value(i)));
            }
            if !families.contains(&col.family) {
                continue;
            }
            out.row_family[i] = Some(col.family);
            let def = rel.defs.get(col.def.value(i));
            out.grid[i] = grid_of(def);
            out.env[i] = envelope(&col.lo, &col.hi, &col.step, i);
            out.source_lo[i] = source(def);
        }
    }
    Ok(out)
}

/// A row's envelope from its columns; None where the frame shows NaN.
fn envelope(lo: &Bounds, hi: &Bounds, step: &Bounds, i: usize) -> Option<Env> {
    match (lo, hi, step) {
        (Bounds::Num(lo), Bounds::Num(hi), Bounds::Num(step)) => (lo.is_valid(i) && hi.is_valid(i))
            .then(|| Env {
                lo: lo.value(i),
                hi: hi.value(i),
                step: if step.is_valid(i) {
                    step.value(i)
                } else {
                    f64::NAN
                },
                ticks: None,
            }),
        (Bounds::Ticks(lo), Bounds::Ticks(hi), Bounds::Ticks(step)) => {
            (lo.is_valid(i) && hi.is_valid(i)).then(|| {
                let s = step.is_valid(i).then(|| step.value(i));
                Env {
                    lo: lo.value(i) as f64,
                    hi: hi.value(i) as f64,
                    step: s.map_or(f64::NAN, |x| x as f64),
                    ticks: Some((lo.value(i), hi.value(i), s)),
                }
            })
        }
        _ => None,
    }
}

/// A definition's untrimmed envelope.
fn source(def: &crate::relation::Def) -> Option<Env> {
    use crate::relation::defs::Bound;
    let step = match &def.step {
        Some(Bound::Num(x)) if def.exact => *x,
        Some(Bound::Ticks(x)) if def.exact => *x as f64,
        _ => f64::NAN,
    };
    match (&def.min, &def.max) {
        (Some(Bound::Num(lo)), Some(Bound::Num(hi))) => Some(Env {
            lo: *lo,
            hi: *hi,
            step,
            ticks: None,
        }),
        (Some(Bound::Ticks(lo)), Some(Bound::Ticks(hi))) => Some(Env {
            lo: *lo as f64,
            hi: *hi as f64,
            step,
            ticks: Some((*lo, *hi, (!step.is_nan()).then_some(step as i64))),
        }),
        _ => None,
    }
}

/// The rows a plan or report keeps, by `on_missing_dim`: a row lacking
/// the envelope, or holding the name only as a non-dimensional
/// coordinate, is missing (`_prepare_relation`).
pub fn usable(
    rel: &Relation,
    read: &Read,
    rows: &[usize],
    raise: bool,
    dim_label: &str,
    operation: &str,
) -> Result<Vec<usize>> {
    let n = rel.len();
    let null: Vec<bool> = (0..n).map(|i| read.env[i].is_none()).collect();
    let not_dim: Vec<bool> = (0..n).map(|i| !read.is_dim[i]).collect();
    let bad: Vec<usize> = rows
        .iter()
        .copied()
        .filter(|&i| null[i] || not_dim[i])
        .collect();
    if bad.is_empty() || !raise {
        return Ok(rows
            .iter()
            .copied()
            .filter(|&i| !(null[i] || not_dim[i]))
            .collect());
    }
    let rides = bad.iter().filter(|&&i| not_dim[i] && !null[i]).count();
    let detail = if rides > 0 {
        format!(
            " ({rides} of them carry {:?} only as a non-dimensional coordinate; {operation} \
             is defined on dimensions)",
            &*read.name
        )
    } else {
        String::new()
    };
    let rows: Vec<String> = bad
        .iter()
        .take(5)
        .map(|&i| rel.rows.patch_row.value(i).to_string())
        .collect();
    Err(Error::chunk(format!(
        "{} patch(es) lack the {dim_label} {}{detail} (patch rows [{}]...). Pass \
         on_missing_dim='drop' to exclude them.",
        bad.len(),
        py_repr(&read.name),
        rows.join(", ")
    )))
}

/// A string as Python's `repr` gives it.
pub fn py_repr(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') {
        format!("\"{s}\"")
    } else {
        format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

/// Envelopes of compatible units re-spelled in one unit per
/// dimensionality, the unit of the first row by base-unit minimum and
/// patch row (`_normalize_chunk_units`); only numeric envelopes.
pub fn normalize_units(
    rel: &Relation,
    read: &mut Read,
    rows: &[usize],
    units: &mut dyn Units,
) -> Result<()> {
    if read.family != Some(Family::Num) {
        return Ok(());
    }
    let mut distinct: Vec<Arc<str>> = vec![];
    for &i in rows {
        if let Some(u) = read.units[i].as_ref().filter(|u| !u.is_empty())
            && !distinct.contains(u)
        {
            distinct.push(u.clone());
        }
    }
    if distinct.len() < 2 {
        return Ok(());
    }
    let mut buckets: Vec<(String, Vec<Arc<str>>)> = vec![];
    for u in &distinct {
        let base = units.base(u)?;
        match buckets.iter_mut().find(|(b, _)| *b == base) {
            Some((_, spellings)) => spellings.push(u.clone()),
            None => buckets.push((base, vec![u.clone()])),
        }
    }
    for (base, spellings) in buckets {
        if spellings.len() < 2 {
            continue;
        }
        let members: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| {
                read.units[i]
                    .as_ref()
                    .is_some_and(|u| spellings.contains(u))
            })
            .collect();
        // the first row by its minimum in base units, then patch row
        let mut base_min = vec![f64::NAN; members.len()];
        for u in &spellings {
            let at: Vec<usize> = (0..members.len())
                .filter(|&k| read.units[members[k]].as_ref() == Some(u))
                .collect();
            let values: Vec<f64> = at
                .iter()
                .map(|&k| read.env[members[k]].map_or(f64::NAN, |e| e.lo))
                .collect();
            let converted = units.convert(&values, u, &base)?;
            for (k, v) in at.iter().zip(converted) {
                base_min[*k] = v;
            }
        }
        let mut order: Vec<usize> = (0..members.len()).collect();
        order.sort_by(|&a, &b| {
            base_min[a].order(base_min[b]).then_with(|| {
                rel.rows
                    .patch_row
                    .value(members[a])
                    .cmp(&rel.rows.patch_row.value(members[b]))
            })
        });
        let target = read.units[members[order[0]]].clone().expect("a unit");
        for u in &spellings {
            if *u == target {
                continue;
            }
            let at: Vec<usize> = members
                .iter()
                .copied()
                .filter(|&i| read.units[i].as_ref() == Some(u))
                .collect();
            let lows: Vec<f64> = at
                .iter()
                .map(|&i| read.env[i].map_or(f64::NAN, |e| e.lo))
                .collect();
            let highs: Vec<f64> = at
                .iter()
                .map(|&i| read.env[i].map_or(f64::NAN, |e| e.hi))
                .collect();
            let ups: Vec<f64> = at
                .iter()
                .map(|&i| read.env[i].map_or(f64::NAN, |e| e.lo + e.step))
                .collect();
            let lo = units.convert(&lows, u, &target)?;
            let hi = units.convert(&highs, u, &target)?;
            let up = units.convert(&ups, u, &target)?;
            for (k, &i) in at.iter().enumerate() {
                if let Some(e) = read.env[i].as_mut() {
                    read.from[i] = Some((u.clone(), *e));
                    e.lo = lo[k];
                    e.hi = hi[k];
                    e.step = up[k] - lo[k];
                }
                // converted labels are floats
                read.coord_dtype[i] = Some(Arc::from("float64"));
            }
        }
        for &i in &members {
            read.units[i] = Some(target.clone());
        }
    }
    Ok(())
}

/// Whether the rows' labels count whole ticks: times, or integers a frame
/// holds as floats exactly (`_integer_ticks`).
pub fn counts_ticks(read: &Read, rows: &[usize]) -> bool {
    match read.family {
        Some(Family::Time | Family::Dur) => true,
        Some(Family::Num) => {
            let ints = rows.iter().all(|&i| {
                read.coord_dtype[i]
                    .as_deref()
                    .is_some_and(|d| d.starts_with("int") || d.starts_with("uint"))
            });
            ints && rows.iter().all(|&i| {
                read.env[i].is_some_and(|e| {
                    [e.lo, e.hi]
                        .iter()
                        .all(|&x| x.abs() < 2f64.powi(53) && x == x.round_ties_even())
                })
            })
        }
        _ => false,
    }
}

/// A row's envelope as labels of kind `T`.
pub fn ends<T: Label>(e: &Env) -> (T, T) {
    match e.ticks {
        Some((lo, hi, _)) if T::TICKS => (T::from_i64(lo), T::from_i64(hi)),
        _ => (T::from_f64(e.lo), T::from_f64(e.hi)),
    }
}

/// A row's step as the frame's number: ticks for times, a float else.
pub fn step_num(e: &Env) -> Option<Num> {
    match e.ticks {
        Some((_, _, s)) => s.map(Num::I),
        None => (!e.step.is_nan()).then_some(Num::F(e.step)),
    }
}

/// Each row's sample lattice (`_sample_lattices`): its source's first label
/// and step where known (a whole row, or one whose untrimmed envelope the
/// frame keeps), a zero stride else; an exact fractional grid's terms.
/// `steps` are the rows' steps as planned (lone samples adopted), and
/// `enveloped` says the frame keeps the untrimmed envelopes, as it does
/// for a coordinate a reader can be told of (`_source_envelopes`).
pub fn lattice<T: Label>(
    read: &Read,
    rows: &[usize],
    lows: &[T],
    steps: &[f64],
    known: &[bool],
    enveloped: bool,
) -> Lattice {
    let m = rows.len();
    // an unknown step is none: its width is zero
    let width: Vec<f64> = steps
        .iter()
        .map(|x| if x.is_nan() { 0.0 } else { x.abs() })
        .collect();
    let source = |i: usize| if enveloped { read.source_lo[i] } else { None };
    if T::TICKS {
        let mut base = vec![0i64; m];
        let mut stride = vec![0i64; m];
        let mut den = vec![1i64; m];
        let mut phase = vec![0i64; m];
        for k in 0..m {
            let i = rows[k];
            let (b, on) = match (known[k], source(i)) {
                (true, _) => (lows[k].as_i128() as i64, true),
                (false, Some(s)) => (ends::<i64>(&s).0, true),
                (false, None) => (lows[k].as_i128() as i64, false),
            };
            base[k] = b;
            let w = width[k];
            stride[k] = if on && w.is_finite() && w % 1.0 == 0.0 {
                w as i64
            } else {
                0
            };
            if let Some([num, step_den, offset, count]) = read.grid[i]
                && step_den > 1
                && on
            {
                // a descending grid's first label is its last position's
                stride[k] = num.abs();
                den[k] = step_den;
                phase[k] = (num.min(0) * (count - 1) + offset).rem_euclid(step_den);
            }
        }
        Lattice::new(base, stride, den, phase, width)
    } else {
        let mut base = vec![0f64; m];
        let mut stride = vec![0f64; m];
        for k in 0..m {
            let i = rows[k];
            let (b, on) = match (known[k], source(i)) {
                (true, _) => (lows[k].f(), true),
                (false, Some(s)) => (s.lo, true),
                (false, None) => (lows[k].f(), false),
            };
            base[k] = b;
            stride[k] = if on { width[k] } else { 0.0 * width[k] };
        }
        Lattice::floats(base, stride, width)
    }
}

/// One row the planner reads: a relation row whole, or one segment of a
/// row its definition's runs cut (`with_runs`).
#[derive(Clone, Copy, Debug)]
pub struct Item {
    /// The relation row.
    pub pos: usize,
    pub env: Env,
    /// The untrimmed first label the frame keeps for it.
    pub source: Option<Env>,
    pub modified: bool,
}

/// How the rows to plan are cut at their runs.
pub struct Cutting<'a> {
    /// Whether rows are cut at all.
    pub cut: bool,
    /// Segments load as selections of their patch.
    pub modified: bool,
    /// The runs read from the sources of rows whose definitions the
    /// index stores without them, by row.
    pub read: &'a HashMap<usize, Vec<RunRow>>,
}

/// The rows to plan, each cut at the holes between its definition's runs:
/// a segment is the row with the run's envelope and step, clipped to the
/// row's own envelope, and a row none of whose segments survive the clip
/// lies in a hole and goes. Whole rows come first, in order, then the
/// segments. `sourced` says, per relation row, the frame keeps its
/// source's untrimmed first label.
pub fn items(
    rel: &Relation,
    read: &Read,
    rows: &[usize],
    sourced: &[bool],
    cutting: &Cutting<'_>,
    units: &mut dyn Units,
) -> Result<Vec<Item>> {
    use crate::relation::defs::Bound;
    let mut whole = vec![];
    let mut segments = vec![];
    let family = read.family;
    for &i in rows {
        let Some(env) = read.env[i] else { continue };
        let first_segment = segments.len();
        let modified = rel.rows.modified.value(i);
        let source = if sourced[i] { read.source_lo[i] } else { None };
        let col = rel
            .coords_named(&read.name)
            .find(|c| c.held(i) && Some(c.family) == family);
        let runs = cutting
            .read
            .get(&i)
            .or_else(|| col.map(|c| &rel.defs.get(c.def.value(i)).runs))
            .filter(|_| cutting.cut);
        let Some(runs) = runs.filter(|r| r.len() >= 2) else {
            whole.push(Item {
                pos: i,
                env,
                source,
                modified,
            });
            continue;
        };
        // runs are cut in the row's own units, then normalized as the row
        // was (`with_runs` runs before `_normalize_chunk_units`)
        let env = read.from[i].as_ref().map_or(env, |f| f.1);
        for run in runs.iter() {
            let (min, max) = match (&run.min, &run.max) {
                (Some(a), Some(b)) => (a, b),
                _ => continue,
            };
            let (seg, first) = match (min, max, &run.step) {
                (Bound::Ticks(a), Bound::Ticks(b), step) => {
                    let step = match step {
                        Some(Bound::Ticks(s)) => Some(*s),
                        _ => None,
                    };
                    let (lo, hi) = (
                        env.ticks.map_or(env.lo as i64, |t| t.0),
                        env.ticks.map_or(env.hi as i64, |t| t.1),
                    );
                    let (low, high) = ((*a).max(lo), (*b).min(hi));
                    if low > high {
                        continue;
                    }
                    let exact = step
                        .is_none_or(|s| (run.count - 1) as i128 * s as i128 == (*b - *a) as i128);
                    let seg = Env {
                        lo: low as f64,
                        hi: high as f64,
                        step: step.map_or(f64::NAN, |s| s as f64),
                        ticks: Some((low, high, step)),
                    };
                    let first = exact.then_some(Env {
                        lo: *a as f64,
                        hi: *a as f64,
                        step: seg.step,
                        ticks: Some((*a, *a, step)),
                    });
                    (seg, first)
                }
                (Bound::Num(a), Bound::Num(b), step) => {
                    let step = match step {
                        Some(Bound::Num(s)) => *s,
                        _ => f64::NAN,
                    };
                    let (low, high) = (
                        crate::plan::numbers::np_max(*a, env.lo),
                        np_min_f(*b, env.hi),
                    );
                    if low.is_nan() || high.is_nan() || low > high {
                        continue;
                    }
                    let seg = Env {
                        lo: low,
                        hi: high,
                        step,
                        ticks: None,
                    };
                    let first = Some(Env {
                        lo: *a,
                        hi: *a,
                        step,
                        ticks: None,
                    });
                    (seg, first)
                }
                _ => continue,
            };
            segments.push(Item {
                pos: i,
                env: seg,
                source: first,
                modified: modified || cutting.modified,
            });
        }
        if let (Some((from, _)), Some(to)) = (&read.from[i], &read.units[i]) {
            let cut = &mut segments[first_segment..];
            let lows: Vec<f64> = cut.iter().map(|x| x.env.lo).collect();
            let highs: Vec<f64> = cut.iter().map(|x| x.env.hi).collect();
            let ups: Vec<f64> = cut.iter().map(|x| x.env.lo + x.env.step).collect();
            let lo = units.convert(&lows, from, to)?;
            let hi = units.convert(&highs, from, to)?;
            let up = units.convert(&ups, from, to)?;
            for (k, x) in cut.iter_mut().enumerate() {
                x.env.lo = lo[k];
                x.env.hi = hi[k];
                x.env.step = up[k] - lo[k];
            }
        }
    }
    whole.extend(segments);
    Ok(whole)
}

/// The rows whose coordinate `name` holds runs the planner must read from
/// the source: more than the index stores, or, under a sample or
/// relative selection, any several (`Spool._with_runs`).
pub fn unread_runs(rel: &Relation, name: &str, local: bool) -> Vec<usize> {
    (0..rel.len())
        .filter(|&i| {
            rel.coords_named(name).find(|c| c.held(i)).is_some_and(|c| {
                let def = rel.defs.get(c.def.value(i));
                let unstored = def.run_count.unwrap_or(1) > 1 && def.runs.is_empty();
                unstored || (local && def.runs.len() > 1)
            })
        })
        .collect()
}

/// Python's `min` of two floats: the first unless the second is smaller.
fn np_min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
