//! A relation read along one dimension, as the planner reads dascore's
//! frame: each row's envelope in its own family, its step, units, stored
//! dtype and exact grid, and its untrimmed first label
//! (`chunk_plan._prepare_relation`, `_integer_ticks`, `_sample_lattices`).

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::Array;

use crate::coords::float_grid::FloatGrid;
use crate::coords::lattice::{Label, Lattice};
use crate::err;
use crate::error::{Error, Kind, Result};
use crate::relation::defs::{Bound, RunRow, Terms};
use crate::relation::{Bounds, CoordCol, Def, Family, Relation, Texts};
use crate::values::DType;
use crate::values::text::py_repr;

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
    /// Nowhere the planner can count from, as a segment whose step is
    /// rounded off its spacing.
    Unplaced,
    /// Its source's first label: its definition's untrimmed minimum.
    Source,
    /// A label in the row's own units, the first of the segment a plan
    /// cut it from, and the exact grid counted from it.
    Label(Bound, Option<Terms>),
}

impl Origin {
    /// The first label it counts a row's samples from, and the exact grid
    /// from there, by the row's definition.
    pub fn counted(&self, def: &Def) -> (Option<Bound>, Option<Terms>) {
        match self {
            Origin::Unplaced => (None, None),
            Origin::Source => (def.min.clone(), def.grid()),
            Origin::Label(first, grid) => (Some(first.clone()), *grid),
        }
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
    pub direction: Vec<Option<i64>>,
    /// The exact grid `(num, den, phase, len)` its samples count on, where
    /// an envelope cannot state it (`counted_on`).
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
        direction: vec![None; n],
        grid: vec![None; n],
        float: vec![None; n],
        source_lo: vec![None; n],
        source_units: vec![None; n],
        from: vec![None; n],
        is_dim: (0..n).map(|i| rel.has_dim(i, name)).collect(),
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
            out.grid[i] = counted_on(rel, col, i);
            out.direction[i] = def.direction;
            out.float[i] = def
                .float_grid()
                .zip(def.dtype.as_deref().and_then(DType::named));
            out.env[i] = envelope(&col.lo, &col.hi, &col.step, i);
            if let (Some(env), Some(step)) = (&mut out.env[i], lone_step(def, col, i)) {
                (env.step, env.ticks) = match (step, env.ticks) {
                    (Bound::Ticks(s), Some((lo, hi, _))) => (s as f64, Some((lo, hi, Some(s)))),
                    (Bound::Num(s), ticks) => (s, ticks),
                    _ => (env.step, env.ticks),
                };
            }
            out.source_lo[i] = source(def);
            out.source_units[i] = def.units.clone();
        }
    }
    out
}

/// The exact grid a row's samples count on: its source's where a range
/// trimmed it, as they count from there (`Origin`), and else its own, as a
/// selection by position leaves it.
pub fn counted_on(rel: &Relation, col: &CoordCol, i: usize) -> Option<Terms> {
    match rel.rows.modified.value(i) {
        true => rel.defs.get(col.def.value(i)).grid(),
        false => col.grid(i),
    }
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

/// The step of the one run of several a row's envelope leaves it.
fn lone_step(def: &Def, col: &CoordCol, i: usize) -> Option<Bound> {
    if def.run_count.unwrap_or(1) < 2 {
        return None;
    }
    let (lo, hi) = (col.lo.get(i)?, col.hi.get(i)?);
    let mut kept = def.runs.iter().filter(|r| r.inside(&lo, &hi).is_some());
    let one = kept.next()?;
    one.step.clone().filter(|_| kept.next().is_none())
}

/// A definition's untrimmed envelope.
fn source(def: &Def) -> Option<Env> {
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

/// The refusal of rows without the dimension, by how many they are, what the
/// dimension is to the caller, its name, how many hold it off their
/// dimensions, and the first of them.
pub const LACKING: &str = "{} patch(es) lack the {} {}{} (patch rows [{}]...). Pass \
    on_missing_dim='drop' to exclude them.";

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
            " ({rides} of them carry {} only as a non-dimensional coordinate; {operation} \
             is defined on dimensions)",
            py_repr(&read.name)
        )
    } else {
        String::new()
    };
    let rows: Vec<String> = bad
        .iter()
        .take(5)
        .map(|&i| rel.rows.patch_row.value(i).to_string())
        .collect();
    let (name, rows) = (py_repr(&read.name), rows.join(", "));
    Err(err!(
        Chunk,
        LACKING,
        bad.len(),
        dim_label,
        name,
        detail,
        rows
    ))
}

/// The rows' envelopes along `name`, where each counts its samples from,
/// and, where the rows hold it in one kind, their units respelled
/// (`_prepare_relation`).
pub fn prepared(
    rel: &Relation,
    name: &str,
    origins: &[Origin],
    units: &mut dyn Units,
    rows: &[usize],
) -> Result<Read> {
    let mut read = read(rel, name, &rel.families(name, rows));
    originate(&mut read, rows, origins, units)?;
    normalize_units(rel, &mut read, rows, units)?;
    Ok(read)
}

/// Each row's samples counted from where `origins` says: its source's
/// first label, in the row's units where a plan restated it in others
/// (`_in_row_units`); a label of its own, on the grid the row states; or
/// nowhere.
fn originate(
    read: &mut Read,
    rows: &[usize],
    origins: &[Origin],
    units: &mut dyn Units,
) -> Result<()> {
    let mut restated: BTreeMap<(Arc<str>, Arc<str>), Vec<usize>> = BTreeMap::new();
    for &i in rows {
        match &origins[i] {
            Origin::Unplaced => read.source_lo[i] = None,
            Origin::Label(b, _) => read.source_lo[i] = labelled(b),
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
fn normalize_units(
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
    /// Its envelope in the row's own units, which the plan may respell.
    pub own: Env,
    /// Where its samples count from, where known.
    pub source: Option<Env>,
    pub modified: bool,
    /// It is one segment of a row cut at its runs.
    pub segment: bool,
}

/// The rows to plan, each cut at the runs its definition lists: a segment
/// is the row with the run's step and its first and last labels inside the
/// row's envelope, and a row none of whose runs has one lies in a hole and
/// goes. Each row's segments stand where the row stood. A whole row counts
/// its samples from where its frame states they start (`originate`), a
/// segment from its run's first label. Segments load as selections of
/// their patch where `modified`.
pub fn items(
    rel: &Relation,
    read: &Read,
    rows: &[usize],
    modified: bool,
    units: &mut dyn Units,
) -> Result<Vec<Item>> {
    let mut out = vec![];
    for &i in rows {
        let Some(env) = read.env[i] else { continue };
        let trimmed = rel.rows.modified.value(i);
        let own = read.from[i].as_ref().map_or(env, |f| f.1);
        let mut held = rel.coords_named(&read.name).filter(|c| c.held(i));
        let col = held.find(|c| Some(c.family) == read.family);
        let def = col.map(|c| rel.defs.get(c.def.value(i)));
        let Some((col, def)) = col.zip(def).filter(|(_, def)| !def.runs.is_empty()) else {
            out.push(Item {
                pos: i,
                env,
                own,
                source: read.source_lo[i],
                modified: trimmed,
                segment: false,
            });
            continue;
        };
        // rows are cut in their own units, then respelled as the row was
        let from = out.len();
        for (run, ends) in segments(col, def, i) {
            let Some(own) = spanning(&ends, &run.step) else {
                continue;
            };
            out.push(Item {
                pos: i,
                env: own,
                own,
                source: origin(def, run).counted(def).0.as_ref().and_then(labelled),
                modified: trimmed || modified,
                segment: true,
            });
        }
        if let (Some((unit, _)), Some(to)) = (&read.from[i], &read.units[i]) {
            respelled(&mut out[from..], (unit, to), units)?;
        }
    }
    Ok(out)
}

/// Row `i`'s runs holding labels inside its envelope, each with its first
/// and last there.
pub fn segments<'a>(
    col: &CoordCol,
    def: &'a Def,
    i: usize,
) -> impl Iterator<Item = (&'a RunRow, (Bound, Bound))> + use<'a> {
    let ends = col.lo.get(i).zip(col.hi.get(i));
    let inside = move |run: &'a RunRow| {
        let (lo, hi) = ends.as_ref()?;
        Some((run, run.inside(lo, hi)?))
    };
    def.runs.iter().filter_map(inside)
}

/// Where a segment's samples count from, its run's first label on the grid
/// its definition states: nowhere where the run's step is rounded off its
/// spacing, unless the run is the whole coordinate, whose grid that is.
pub fn origin(def: &Def, run: &RunRow) -> Origin {
    let (whole, grid) = (def.run_count.unwrap_or(1) == 1, def.grid());
    let stated = whole && grid.is_some_and(|g| g.den > 1);
    let first = run.min.clone().filter(|_| stated || run.exact());
    first.map_or(Origin::Unplaced, |x| Origin::Label(x, grid))
}

/// The envelope of labels from one bound to another, `step` apart.
fn spanning((lo, hi): &(Bound, Bound), step: &Option<Bound>) -> Option<Env> {
    match (lo, hi, step) {
        (Bound::Ticks(lo), Bound::Ticks(hi), step) => {
            let step = match step {
                Some(Bound::Ticks(s)) => Some(*s),
                _ => None,
            };
            Some(Env {
                lo: *lo as f64,
                hi: *hi as f64,
                step: step.map_or(f64::NAN, |s| s as f64),
                ticks: Some((*lo, *hi, step)),
            })
        }
        (Bound::Num(lo), Bound::Num(hi), step) => Some(Env {
            lo: *lo,
            hi: *hi,
            step: match step {
                Some(Bound::Num(s)) => *s,
                _ => f64::NAN,
            },
            ticks: None,
        }),
        _ => None,
    }
}

/// Segments in the units the plan respelled their row in.
fn respelled(cut: &mut [Item], (from, to): (&str, &str), units: &mut dyn Units) -> Result<()> {
    let mut convert = |of: &dyn Fn(&Item) -> f64| {
        let values: Vec<f64> = cut.iter().map(of).collect();
        units.convert(&values, from, to)
    };
    let (lo, hi) = (convert(&|x| x.own.lo)?, convert(&|x| x.own.hi)?);
    let up = convert(&|x| x.own.lo + x.own.step)?;
    let first = convert(&|x| x.source.map_or(f64::NAN, |e| e.lo))?;
    for (k, x) in cut.iter_mut().enumerate() {
        (x.env.lo, x.env.hi, x.env.step) = (lo[k], hi[k], up[k] - lo[k]);
        if let Some(e) = x.source.as_mut() {
            e.lo = first[k];
        }
    }
    Ok(())
}
