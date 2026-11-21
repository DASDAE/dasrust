//! The selection log replayed onto a relation's envelopes, in call order.
//!
//! An absolute range classifies each row on its envelope first: a row
//! wholly inside passes untouched, a row wholly outside drops, and a row a
//! bound cuts keeps the part of its envelope inside, marked modified. A
//! row lacking the coordinate loads untrimmed, so it stands. A sample
//! range counts positions from each row's envelope and step and never
//! drops a row; a row it empties states no envelope.

use std::sync::Arc;

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};

use crate::catalog::pred::{CoordRange, overlaps};
use crate::relation::defs::Bound;
use crate::relation::{Bounds, CoordCol, Relation};

/// One coordinate's part of a selection.
#[derive(Clone, Debug)]
pub enum Sel {
    /// A value range, both ends inclusive.
    Range(CoordRange),
    /// Sample positions, Python's slice rules, stop excluded.
    Samples(Option<i64>, Option<i64>),
    /// Bounds relative to each row's ends.
    Relative(Rel, Rel),
    /// A selector the envelopes cannot follow; left to the patch.
    Opaque,
}

/// One end of a relative range.
#[derive(Clone, Debug)]
pub enum Rel {
    Open,
    /// An offset from the start (non-negative) or the end, in the row's
    /// family: seconds as nanoseconds for times, else a number.
    Offset {
        ticks: Option<i64>,
        num: f64,
        /// The offset is a number, which a numeric coordinate adds.
        numeric: bool,
    },
    /// A percent of the row's extent, from its start.
    Percent(f64),
    /// One the envelopes cannot resolve; left to the patch.
    Unresolved,
}

/// One selection call: its coordinates, in the order given.
#[derive(Clone, Debug)]
pub struct Selection {
    pub coords: Vec<(Arc<str>, Sel)>,
    pub samples: bool,
    pub relative: bool,
}

impl Selection {
    /// Whether it trims rows nothing marks as trimmed.
    fn cuts_unmarked(&self) -> bool {
        self.samples || self.coords.iter().any(|(_, s)| matches!(s, Sel::Opaque))
    }
}

/// Replay every selection; then blank what a trim leaves untrue.
///
/// No rows to replay on present `time` as absolute times, which a range of
/// durations cannot be compared with, as dascore's frame refuses it.
pub fn replay(mut rel: Relation, log: &[Selection]) -> crate::index::error::Result<Relation> {
    let durations = log.iter().flat_map(|s| &s.coords).any(|(name, sel)| {
        &**name == "time"
            && matches!(sel, Sel::Range(r) if r.family == crate::relation::Family::Dur)
    });
    if rel.is_empty() && durations {
        let msg = "float() argument must be a string or a real number, not 'datetime.timedelta'";
        return Err(crate::index::error::Error::Type(msg.into()));
    }
    for selection in log {
        for (name, sel) in &selection.coords {
            rel = match sel {
                Sel::Range(range) => absolute(rel, name, range),
                Sel::Samples(lo, hi) => samples(rel, name, *lo, *hi),
                Sel::Relative(lo, hi) => {
                    let earlier = log
                        .iter()
                        .take_while(|s| !std::ptr::eq(*s, selection))
                        .any(|s| s.coords.iter().any(|(n, _)| n == name));
                    relative(rel, name, lo, hi, earlier)
                }
                Sel::Opaque => rel,
            };
        }
    }
    let all = log.iter().any(Selection::cuts_unmarked);
    let forgot: Vec<bool> = (0..rel.len())
        .map(|i| all || rel.rows.modified.value(i) || rel.rows.forgot.value(i))
        .collect();
    rel.rows.forgot = BooleanArray::from(forgot);
    Ok(rel)
}

fn bound_lt(col: &Bounds, i: usize, b: &Bound) -> bool {
    match (col, b) {
        (Bounds::Num(a), Bound::Num(x)) => a.value(i) < *x,
        (Bounds::Ticks(a), Bound::Ticks(x)) => a.value(i) < *x,
        (Bounds::Str(a), Bound::Str(x)) => a.value(i) < &**x,
        _ => false,
    }
}

fn bound_gt(col: &Bounds, i: usize, b: &Bound) -> bool {
    match (col, b) {
        (Bounds::Num(a), Bound::Num(x)) => a.value(i) > *x,
        (Bounds::Ticks(a), Bound::Ticks(x)) => a.value(i) > *x,
        (Bounds::Str(a), Bound::Str(x)) => a.value(i) > &**x,
        _ => false,
    }
}

/// The envelope ends a column holds after this step, as owned values.
enum Ends {
    Num(Vec<Option<f64>>),
    Ticks(Vec<Option<i64>>),
    Str(Vec<Option<String>>),
}

impl Ends {
    fn of(b: &Bounds) -> Ends {
        match b {
            Bounds::Num(a) => Ends::Num(a.iter().collect()),
            Bounds::Ticks(a) => Ends::Ticks(a.iter().collect()),
            Bounds::Str(a) => Ends::Str(a.iter().map(|x| x.map(str::to_string)).collect()),
        }
    }

    fn set(&mut self, i: usize, b: &Bound) {
        match (self, b) {
            (Ends::Num(v), Bound::Num(x)) => v[i] = Some(*x),
            (Ends::Ticks(v), Bound::Ticks(x)) => v[i] = Some(*x),
            (Ends::Str(v), Bound::Str(x)) => v[i] = Some(x.to_string()),
            _ => {}
        }
    }

    fn clear(&mut self, i: usize) {
        match self {
            Ends::Num(v) => v[i] = None,
            Ends::Ticks(v) => v[i] = None,
            Ends::Str(v) => v[i] = None,
        }
    }

    fn finish(self) -> Bounds {
        match self {
            Ends::Num(v) => Bounds::Num(Float64Array::from(v)),
            Ends::Ticks(v) => Bounds::Ticks(Int64Array::from(v)),
            Ends::Str(v) => Bounds::Str(StringArray::from(v)),
        }
    }
}

/// An absolute range on one coordinate.
fn absolute(rel: Relation, name: &str, range: &CoordRange) -> Relation {
    let n = rel.len();
    let mut keep = vec![true; n];
    let mut modified: Vec<bool> = rel.rows.modified.iter().map(|x| x == Some(true)).collect();
    let mut coords = rel.coords.clone();
    for col in coords.iter_mut().filter(|c| &*c.name == name) {
        let mut lo = Ends::of(&col.lo);
        let mut hi = Ends::of(&col.hi);
        for i in 0..n {
            if !col.held(i) {
                continue;
            }
            let units = col.units.is_valid(i).then(|| col.units.value(i));
            let span = match (col.family == range.family, range.span(units)) {
                (true, Some(span)) => span,
                _ => {
                    keep[i] = false;
                    continue;
                }
            };
            if !overlaps(col, i, span) {
                keep[i] = false;
                continue;
            }
            if let Some(b) = &span.lo
                && bound_lt(&col.lo, i, b)
            {
                lo.set(i, b);
                modified[i] = true;
            }
            if let Some(b) = &span.hi
                && bound_gt(&col.hi, i, b)
            {
                hi.set(i, b);
                modified[i] = true;
            }
        }
        col.lo = lo.finish();
        col.hi = hi.finish();
    }
    let mut out = Relation { coords, ..rel };
    out.rows.modified = BooleanArray::from(modified);
    out.filter(&keep)
}

/// A sample range on one coordinate: positions counted from each row's
/// envelope by its step, the stop excluded. Rows without a step, or of
/// text, keep their envelope.
fn samples(rel: Relation, name: &str, lo: Option<i64>, hi: Option<i64>) -> Relation {
    let n = rel.len();
    let mut coords = rel.coords.clone();
    for col in coords.iter_mut().filter(|c| &*c.name == name) {
        let mut los = Ends::of(&col.lo);
        let mut his = Ends::of(&col.hi);
        let mut steps = Ends::of(&col.step);
        for i in 0..n {
            if !col.held(i) || col.step.is_null(i) || col.lo.is_null(i) || col.hi.is_null(i) {
                continue;
            }
            // the grid's terms count from its first sample, so only a row
            // nothing has cut yet is on them
            let def = rel.defs.get(col.def.value(i));
            let whole = match (&def.min, &col.lo) {
                (Some(Bound::Ticks(x)), Bounds::Ticks(a)) => *x == a.value(i),
                _ => false,
            };
            if !cut_samples(col, i, (lo, hi), whole, &mut los, &mut his) {
                // an emptied row states no envelope
                los.clear(i);
                his.clear(i);
                steps.clear(i);
            }
        }
        col.lo = los.finish();
        col.hi = his.finish();
        col.step = steps.finish();
    }
    Relation { coords, ..rel }
}

/// Python's slice clamping of one end against a count of samples.
fn position(index: Option<i64>, count: f64, default: f64) -> f64 {
    match index {
        None => default,
        Some(i) if i >= 0 => i as f64,
        Some(i) => (count + i as f64).max(0.0),
    }
}

fn cut_samples(
    col: &CoordCol,
    i: usize,
    (lo, hi): (Option<i64>, Option<i64>),
    whole: bool,
    los: &mut Ends,
    his: &mut Ends,
) -> bool {
    // positions are whole, so tick envelopes move by whole steps exactly
    let ends = |min: f64, max: f64, width: f64| {
        let count = ((max - min) / width).round() + 1.0;
        let first = position(lo, count, 0.0);
        let stop = position(hi, count, f64::NAN);
        (first, (!stop.is_nan()).then_some(stop - 1.0))
    };
    match (&col.lo, &col.hi, &col.step) {
        (Bounds::Num(a), Bounds::Num(b), Bounds::Num(s)) => {
            let (min, max, step) = (a.value(i), b.value(i), s.value(i));
            let (first, last) = ends(min, max, step.abs());
            let (lo_off, hi_off) = (first * step.abs(), last.map(|l| l * step.abs()));
            let (new_min, new_max) = if step < 0.0 {
                (hi_off.map_or(min, |h| max - h), max - lo_off)
            } else {
                (min + lo_off, hi_off.map_or(max, |h| min + h))
            };
            let kept = new_min <= new_max && new_min <= max && new_max >= min;
            if kept {
                los.set(i, &Bound::Num(new_min.clamp(min, max)));
                his.set(i, &Bound::Num(new_max.clamp(min, max)));
            }
            kept
        }
        (Bounds::Ticks(a), Bounds::Ticks(b), Bounds::Ticks(s)) => {
            let (min, max, step) = (a.value(i) as i128, b.value(i) as i128, s.value(i) as i128);
            let width = step.abs();
            // positions count from the start, which float64 holds exactly
            let (first, last) = ends(0.0, (max - min) as f64, width as f64);
            let (lo_off, hi_off) = (first as i128 * width, last.map(|l| l as i128 * width));
            // an ascending grid of a fractional step: sample k sits at the
            // floor of its ideal position, as the kept samples state it
            let grid = (col.num.is_valid(i) && col.den.is_valid(i) && col.phase.is_valid(i))
                .then(|| {
                    (
                        col.num.value(i) as i128,
                        col.den.value(i) as i128,
                        col.phase.value(i) as i128,
                    )
                })
                .filter(|&(n, d, _)| whole && d > 1 && n > 0);
            if let Some((num, den, phase)) = grid {
                let label =
                    |k: i128| min + (phase + k * num).div_euclid(den) - phase.div_euclid(den);
                // a grid's samples are as many as its length states
                let count = col.len.value(i) as f64;
                let first = position(lo, count, 0.0) as i128;
                let last = position(hi, count, count) as i128 - 1;
                let (new_min, new_max) = (label(first), label(last));
                let kept = first <= last && new_min <= max && new_max >= min;
                if kept {
                    los.set(i, &Bound::Ticks(new_min.clamp(min, max) as i64));
                    his.set(i, &Bound::Ticks(new_max.clamp(min, max) as i64));
                }
                return kept;
            }
            let (new_min, new_max) = if step < 0 {
                (hi_off.map_or(min, |h| max - h), max - lo_off)
            } else {
                (min + lo_off, hi_off.map_or(max, |h| min + h))
            };
            let kept = new_min <= new_max && new_min <= max && new_max >= min;
            if kept {
                los.set(i, &Bound::Ticks(new_min.clamp(min, max) as i64));
                his.set(i, &Bound::Ticks(new_max.clamp(min, max) as i64));
            }
            kept
        }
        _ => true,
    }
}

/// What a relative window needs of a family's numbers.
trait Scalar: Copy + PartialOrd {
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn scale(self, fraction: f64) -> Self;
    fn offset(end: &Rel) -> Option<Self>;
}

impl Scalar for f64 {
    fn plus(self, o: f64) -> f64 {
        self + o
    }
    fn minus(self, o: f64) -> f64 {
        self - o
    }
    fn scale(self, f: f64) -> f64 {
        self * f
    }
    fn offset(end: &Rel) -> Option<f64> {
        match end {
            Rel::Offset { num, numeric, .. } => numeric.then_some(*num),
            _ => None,
        }
    }
}

impl Scalar for i128 {
    fn plus(self, o: i128) -> i128 {
        self + o
    }
    fn minus(self, o: i128) -> i128 {
        self - o
    }
    fn scale(self, f: f64) -> i128 {
        (self as f64 * f) as i128
    }
    fn offset(end: &Rel) -> Option<i128> {
        match end {
            Rel::Offset { ticks, .. } => ticks.map(|t| t as i128),
            _ => None,
        }
    }
}

/// A relative end resolved against one row's envelope: the value, whether
/// it could not be, and whether it counts from the start.
fn resolve_end<T: Scalar>(end: &Rel, min: T, max: T, open: T) -> (T, bool, Option<bool>) {
    match end {
        Rel::Open => (open, false, None),
        Rel::Unresolved => (open, true, None),
        Rel::Percent(p) => (min.plus(max.minus(min).scale(p / 100.0)), false, None),
        Rel::Offset { num, .. } => {
            let start = *num >= 0.0;
            let reference = if start { min } else { max };
            match T::offset(end) {
                Some(offset) => (reference.plus(offset), false, Some(start)),
                None => (open, true, None),
            }
        }
    }
}

/// One row's relative window: its new ends, whether it keeps the row, and
/// whether the window moved or could not be resolved.
fn window<T: Scalar>(
    lo: &Rel,
    hi: &Rel,
    min: T,
    max: T,
    earlier: bool,
    tiny: impl Fn(T, T) -> bool,
) -> (T, T, bool, bool) {
    let (left, lu, lo_origin) = resolve_end(lo, min, max, min);
    let (right, ru, hi_origin) = resolve_end(hi, min, max, max);
    let unresolved = lu || ru || earlier;
    let same = lo_origin.is_some() && lo_origin == hi_origin;
    let min_to_max = lo_origin == Some(true) && hi_origin == Some(false);
    let crossed = left > right && (same || min_to_max) && !tiny(left, right);
    let (new_min, new_max) = if unresolved {
        (min, max)
    } else {
        (left, right)
    };
    let fits = new_min <= new_max && new_min <= max && new_max >= min;
    let kept = (fits || unresolved) && !crossed;
    let moved = unresolved || !kept || new_min > min || new_max < max;
    let clamp = |x: T| {
        if x < min {
            min
        } else if x > max {
            max
        } else {
            x
        }
    };
    (clamp(new_min), clamp(new_max), kept, moved)
}

/// A relative range on one coordinate: each row's bounds resolved from
/// its own ends; rows whose window is empty or crossed drop.
fn relative(rel: Relation, name: &str, lo: &Rel, hi: &Rel, earlier: bool) -> Relation {
    let n = rel.len();
    let mut keep: Vec<bool> = (0..n)
        .map(|i| !(rel.rows.data_size.is_valid(i) && rel.rows.data_size.value(i) == 0))
        .collect();
    let mut modified: Vec<bool> = rel.rows.modified.iter().map(|x| x == Some(true)).collect();
    let mut coords = rel.coords.clone();
    for col in coords.iter_mut().filter(|c| &*c.name == name) {
        let mut los = Ends::of(&col.lo);
        let mut his = Ends::of(&col.hi);
        for i in 0..n {
            if !col.held(i) {
                continue;
            }
            let narrow =
                col.dtype.is_valid(i) && matches!(col.dtype.value(i), "float16" | "float32");
            modified[i] |= narrow;
            match (&col.lo, &col.hi) {
                (Bounds::Num(a), Bounds::Num(b)) if a.is_valid(i) && b.is_valid(i) => {
                    let (mut min, mut max) = (a.value(i), b.value(i));
                    if narrow {
                        (min, max) = ((min as f32) as f64, (max as f32) as f64);
                    }
                    let tiny = |l: f64, r: f64| {
                        let extent = l.abs().max(r.abs()) + (max - min).abs();
                        l - r <= 4.0 * f64::EPSILON * extent
                    };
                    let (x, y, kept, moved) = window(lo, hi, min, max, earlier, tiny);
                    keep[i] &= kept;
                    modified[i] |= moved;
                    los.set(i, &Bound::Num(x));
                    his.set(i, &Bound::Num(y));
                }
                (Bounds::Ticks(a), Bounds::Ticks(b)) if a.is_valid(i) && b.is_valid(i) => {
                    let (min, max) = (a.value(i) as i128, b.value(i) as i128);
                    let (x, y, kept, moved) = window(lo, hi, min, max, earlier, |_, _| false);
                    keep[i] &= kept;
                    modified[i] |= moved;
                    los.set(i, &Bound::Ticks(x as i64));
                    his.set(i, &Bound::Ticks(y as i64));
                }
                _ => modified[i] = true,
            }
        }
        col.lo = los.finish();
        col.hi = his.finish();
    }
    let mut out = Relation { coords, ..rel };
    out.rows.modified = BooleanArray::from(modified);
    out.filter(&keep)
}
