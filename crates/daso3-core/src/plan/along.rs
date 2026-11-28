//! A relation read along one dimension, as the planner reads dascore's
//! frame: each row's envelope in its own family, its step, units, stored
//! dtype and exact grid, and its untrimmed first label
//! (`chunk_plan._prepare_relation`, `_integer_ticks`, `_sample_lattices`).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow_array::Array;

use super::lattice::{Label, Lattice};
use crate::coords::float_grid::FloatGrid;
use crate::error::{Error, Kind, Result};
use crate::relation::defs::{Bound, RunRow, Terms};
use crate::relation::{Bounds, CoordCol, Family, Relation, Texts};
use crate::values::text::py_repr;
use crate::values::{DType, Num};

/// What converts units, which only pint knows.
pub trait Units {
    /// The base units a unit's dimensionality reduces to.
    fn base(&mut self, unit: &str) -> Result<String>;
    /// Values converted from one unit to another.
    fn convert(&mut self, values: &[f64], from: &str, to: &str) -> Result<Vec<f64>>;
}

/// Where a trimmed row's samples count from, as its frame states it
/// (`_{dim}_src_low`, `_{dim}_source_envelope`).
#[derive(Clone, Debug, PartialEq)]
pub enum Origin {
    /// Nowhere the planner can count from.
    Unknown,
    /// Nowhere either, as the segment a plan cut it from states: its step
    /// is rounded off its spacing.
    Unplaced,
    /// Its source's first label: its definition's untrimmed minimum.
    Source,
    /// A label in the row's own units: the first of the segment a plan
    /// cut it from.
    Label(Bound),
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
    /// An exact grid's `(num, den, phase, len)`, where the row states one
    /// its envelope cannot.
    pub grid: Vec<Option<Terms>>,
    /// The float grid the index records for the row's source, with its
    /// labels' dtype.
    pub float: Vec<Option<(FloatGrid, DType)>>,
    /// Where each row's samples count from: its definition's untrimmed
    /// first label until `originate` says otherwise.
    pub source_lo: Vec<Option<Env>>,
    /// The units the definition states its labels in.
    pub source_units: Vec<Option<Arc<str>>>,
    /// Whether the name is one of the row's dimensions.
    pub is_dim: Vec<bool>,
    /// Each row's own family, where the frame shows several in one
    /// column of objects.
    pub row_family: Vec<Option<Family>>,
    /// The spelling and envelope a row's units were normalized from.
    pub from: Vec<Option<(Arc<str>, Env)>>,
}

/// Read a name's envelopes off the rows holding it in one of `families`,
/// each in its own family.
pub fn read(rel: &Relation, name: &str, families: &[Family]) -> Read {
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
        float: vec![None; n],
        source_lo: vec![None; n],
        source_units: vec![None; n],
        from: vec![None; n],
        is_dim: (0..n)
            .map(|i| {
                rel.rows.dims.is_valid(i) && rel.rows.dims.value(i).split(',').any(|d| d == name)
            })
            .collect(),
        row_family: vec![None; n],
    };
    if families.is_empty() {
        return out;
    }
    let mut texts = Texts::default();
    for col in rel.coords_named(name) {
        for i in 0..n {
            if !col.held(i) {
                continue;
            }
            // the units and dtype columns state every family's rows
            if col.units.is_valid(i) {
                out.units[i] = Some(texts.shared(col.units.value(i)));
            }
            if col.dtype.is_valid(i) {
                out.coord_dtype[i] = Some(texts.shared(col.dtype.value(i)));
            }
            if !families.contains(&col.family) {
                continue;
            }
            out.row_family[i] = Some(col.family);
            let def = rel.defs.get(col.def.value(i));
            out.grid[i] = col.grid(i);
            out.float[i] = def
                .float_grid()
                .zip(def.dtype.as_deref().and_then(DType::named));
            out.env[i] = envelope(&col.lo, &col.hi, &col.step, i);
            out.source_lo[i] = source(def);
            out.source_units[i] = def.units.clone();
        }
    }
    out
}

/// A row's envelope from its columns; None where the frame shows NaN.
fn envelope(lo: &Bounds, hi: &Bounds, step: &Bounds, i: usize) -> Option<Env> {
    if lo.is_blank(i) || hi.is_blank(i) {
        return None;
    }
    match (lo, hi, step) {
        (Bounds::Num(lo), Bounds::Num(hi), Bounds::Num(step)) => Some(Env {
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
            let s = step.is_valid(i).then(|| step.value(i));
            Some(Env {
                lo: lo.value(i) as f64,
                hi: hi.value(i) as f64,
                step: s.map_or(f64::NAN, |x| x as f64),
                ticks: Some((lo.value(i), hi.value(i), s)),
            })
        }
        _ => None,
    }
}

/// A definition's untrimmed envelope.
fn source(def: &crate::relation::Def) -> Option<Env> {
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
/// Whether Python's `float` reads the text: a decimal or `inf`/`nan`
/// spelling, signed, among whitespace, its digits maybe grouped by `_`.
fn reads_as_float(text: &str) -> bool {
    let t = text.trim();
    let b = t.as_bytes();
    let grouped = (0..b.len()).all(|k| {
        b[k] != b'_'
            || (k > 0 && k + 1 < b.len() && b[k - 1].is_ascii_digit() && b[k + 1].is_ascii_digit())
    });
    grouped && t.replace('_', "").parse::<f64>().is_ok()
}

pub fn usable(
    rel: &Relation,
    read: &Read,
    rows: &[usize],
    raise: bool,
    dim_label: &str,
    operation: &str,
) -> Result<Vec<usize>> {
    // dascore's planning frame reads text bounds as no dtype of numpy's,
    // and casts a column of text and other labels to float, its starts
    // before its ends: the first text that is no float is its error
    let family = |i: usize| read.row_family[i].filter(|_| read.is_dim[i]);
    let text: Vec<usize> = rows
        .iter()
        .copied()
        .filter(|&i| family(i) == Some(Family::Str))
        .collect();
    if !text.is_empty() {
        if rows
            .iter()
            .any(|&i| family(i).is_some_and(|f| f != Family::Str))
        {
            let held = |i: usize, end: fn(&CoordCol) -> &Bounds| {
                rel.coords_named(&read.name).find_map(|c| match end(c) {
                    Bounds::Str(v) if c.held(i) && v.is_valid(i) => Some(v.value(i)),
                    _ => None,
                })
            };
            let ends: [fn(&CoordCol) -> &Bounds; 2] = [|c| &c.lo, |c| &c.hi];
            let unread = ends.iter().find_map(|&end| {
                (text.iter())
                    .filter_map(|&i| held(i, end))
                    .find(|t| !reads_as_float(t))
            });
            if let Some(t) = unread {
                return Err(Error::text(
                    Kind::Value,
                    format!("could not convert string to float: {}", py_repr(t)),
                ));
            }
        }
        return Err(Error::text(
            Kind::Type,
            format!(
                "{operation} along text labels ({}) is not supported",
                py_repr(&read.name)
            ),
        ));
    }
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

/// The rows' envelopes along `name`, where each counts its samples from,
/// and, where the rows hold it in one kind, their units respelled
/// (`_prepare_relation`).
pub fn prepared(
    rel: &Relation,
    name: &str,
    starts: &[Origin],
    units: &mut dyn Units,
    rows: &[usize],
) -> Result<Read> {
    let mut read = read(rel, name, &rel.families(name, rows));
    originate(&mut read, rows, starts, units)?;
    normalize_units(rel, &mut read, rows, units)?;
    Ok(read)
}

/// Each row's samples counted from where `origins` says: its source's
/// first label, in the row's units where a plan restated it in others
/// (`_in_row_units`); a label of its own; or nowhere.
pub fn originate(
    read: &mut Read,
    rows: &[usize],
    origins: &[Origin],
    units: &mut dyn Units,
) -> Result<()> {
    let mut restated: BTreeMap<(Arc<str>, Arc<str>), Vec<usize>> = BTreeMap::new();
    for &i in rows {
        match &origins[i] {
            Origin::Unknown | Origin::Unplaced => read.source_lo[i] = None,
            Origin::Label(b) => read.source_lo[i] = labelled(b),
            // only numbers are spelled per unit
            Origin::Source if read.family == Some(Family::Num) => {
                if let (Some(from), Some(to)) = (&read.source_units[i], &read.units[i])
                    && !from.is_empty()
                    && !to.is_empty()
                    && from != to
                {
                    let pair = (from.clone(), to.clone());
                    restated.entry(pair).or_default().push(i);
                }
            }
            Origin::Source => {}
        }
    }
    for ((from, to), at) in restated {
        let firsts: Vec<f64> = at
            .iter()
            .map(|&i| read.source_lo[i].map_or(f64::NAN, |e| e.lo))
            .collect();
        for (&i, lo) in at.iter().zip(units.convert(&firsts, &from, &to)?) {
            if let Some(e) = read.source_lo[i].as_mut() {
                e.lo = lo;
            }
        }
    }
    Ok(())
}

/// A label as the envelope of one sample.
fn labelled(b: &Bound) -> Option<Env> {
    match *b {
        Bound::Ticks(t) => Some(Env {
            lo: t as f64,
            hi: t as f64,
            step: f64::NAN,
            ticks: Some((t, t, None)),
        }),
        Bound::Num(x) => Some(Env {
            lo: x,
            hi: x,
            step: f64::NAN,
            ticks: None,
        }),
        Bound::Str(_) => None,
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
    respell(rel, read, rows, units)
}

/// The rows stating numbers re-spelled as `normalize_units` does, beside
/// rows of other kinds or none (`_normalize_numeric_units`).
pub fn normalize_numeric(
    rel: &Relation,
    read: &mut Read,
    rows: &[usize],
    units: &mut dyn Units,
) -> Result<()> {
    let numeric: Vec<usize> = rows
        .iter()
        .copied()
        .filter(|&i| read.env[i].is_some() && read.row_family[i] == Some(Family::Num))
        .collect();
    respell(rel, read, &numeric, units)
}

/// `normalize_units` over the rows given.
fn respell(rel: &Relation, read: &mut Read, rows: &[usize], units: &mut dyn Units) -> Result<()> {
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
            // where a row's source grid starts is a label, as its minimum is
            let firsts: Vec<f64> = at
                .iter()
                .map(|&i| read.source_lo[i].map_or(f64::NAN, |e| e.lo))
                .collect();
            let first = units.convert(&firsts, u, &target)?;
            for (k, &i) in at.iter().enumerate() {
                if let Some(e) = read.env[i].as_mut() {
                    read.from[i] = Some((u.clone(), *e));
                    e.lo = lo[k];
                    e.hi = hi[k];
                    e.step = up[k] - lo[k];
                }
                if let Some(e) = read.source_lo[i].as_mut() {
                    e.lo = first[k];
                }
                // converted labels are floats, and a grid counts the old unit
                read.coord_dtype[i] = Some(Arc::from("float64"));
                (read.grid[i], read.float[i]) = (None, None);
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
        Some((_, _, s)) => s.map(Num::i64),
        None => (!e.step.is_nan()).then_some(Num::f64(e.step)),
    }
}

/// Each row's sample lattice (`_sample_lattices`): its source's first label
/// and step where known (a whole row, or one stating where its source's
/// grid starts), a zero stride else; an exact fractional grid's terms.
/// `steps` are the rows' steps as planned (lone samples adopted), their
/// ticks where a row states them (`Env::ticks`), and `firsts` each row's
/// source start where it states one: a segment its run's, so two segments
/// of one relation row keep their own.
pub fn lattice<T: Label>(
    read: &Read,
    rows: &[usize],
    lows: &[T],
    steps: (&[f64], &[Option<i64>]),
    known: &[bool],
    firsts: &[Option<Env>],
) -> Lattice {
    let (steps, stated) = steps;
    let m = rows.len();
    // an unknown step is none: its width is zero
    let width: Vec<f64> = steps
        .iter()
        .map(|x| if x.is_nan() { 0.0 } else { x.abs() })
        .collect();
    if T::TICKS {
        let mut base = vec![0i64; m];
        let mut stride = vec![0i64; m];
        let mut den = vec![1i64; m];
        let mut phase = vec![0i64; m];
        for k in 0..m {
            let i = rows[k];
            let (b, on) = match (known[k], firsts[k]) {
                (true, _) => (lows[k].as_i128() as i64, true),
                (false, Some(s)) => (ends::<i64>(&s).0, true),
                (false, None) => (lows[k].as_i128() as i64, false),
            };
            base[k] = b;
            let w = width[k];
            stride[k] = match stated[k] {
                Some(s) if on => s.abs(),
                _ if on && w.is_finite() && w % 1.0 == 0.0 => w as i64,
                _ => 0,
            };
            if let Some(g) = read.grid[i]
                && g.den > 1
                && on
            {
                stride[k] = g.num.abs();
                den[k] = g.den;
                phase[k] = g.first_phase();
            }
        }
        Lattice::new(base, stride, den, phase, width)
    } else {
        let mut base = vec![0f64; m];
        let mut stride = vec![0f64; m];
        for k in 0..m {
            let (b, on) = match (known[k], firsts[k]) {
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
    /// Where its samples count from, where known.
    pub source: Option<Env>,
    pub modified: bool,
    /// It is one segment of a row cut at its runs.
    pub segment: bool,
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
/// lies in a hole and goes. Each row's segments stand where the row
/// stood. A whole row counts its samples from where its frame states
/// they start (`originate`), a segment from its run's first label.
pub fn items(
    rel: &Relation,
    read: &Read,
    rows: &[usize],
    cutting: &Cutting<'_>,
    units: &mut dyn Units,
) -> Result<Vec<Item>> {
    let mut out = vec![];
    let family = read.family;
    for &i in rows {
        let Some(env) = read.env[i] else { continue };
        let first_segment = out.len();
        let modified = rel.rows.modified.value(i);
        let source = read.source_lo[i];
        let col = rel
            .coords_named(&read.name)
            .find(|c| c.held(i) && Some(c.family) == family);
        let runs = cutting
            .read
            .get(&i)
            .or_else(|| col.map(|c| &rel.defs.get(c.def.value(i)).runs))
            .filter(|_| cutting.cut);
        let Some(runs) = runs.filter(|r| r.len() >= 2) else {
            out.push(Item {
                pos: i,
                env,
                source,
                modified,
                segment: false,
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
            out.push(Item {
                pos: i,
                env: seg,
                source: first,
                modified: modified || cutting.modified,
                segment: true,
            });
        }
        if let (Some((from, _)), Some(to)) = (&read.from[i], &read.units[i]) {
            let cut = &mut out[first_segment..];
            let lows: Vec<f64> = cut.iter().map(|x| x.env.lo).collect();
            let highs: Vec<f64> = cut.iter().map(|x| x.env.hi).collect();
            let ups: Vec<f64> = cut.iter().map(|x| x.env.lo + x.env.step).collect();
            let firsts: Vec<f64> = cut
                .iter()
                .map(|x| x.source.map_or(f64::NAN, |e| e.lo))
                .collect();
            let lo = units.convert(&lows, from, to)?;
            let hi = units.convert(&highs, from, to)?;
            let up = units.convert(&ups, from, to)?;
            let first = units.convert(&firsts, from, to)?;
            for (k, x) in cut.iter_mut().enumerate() {
                x.env.lo = lo[k];
                x.env.hi = hi[k];
                x.env.step = up[k] - lo[k];
                if let Some(e) = x.source.as_mut() {
                    e.lo = first[k];
                }
            }
        }
    }
    Ok(out)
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
