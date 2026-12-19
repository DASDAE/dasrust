//! The reader snap helper (`dascore.io.utils.stored_coord`) for labels a
//! file stores with no start or step of their own: the grid spanning the
//! first and last labels in their count, where every checked label (the
//! ends and quartiles) sits within `max_shift` steps of it, beyond what
//! its stored precision resolves; else the labels as stored. A spanning
//! step is a whole number of ticks where that keeps the last label within
//! its stored precision, else an exact fraction of one.

use std::sync::Arc;

use crate::coords::Coord;
use crate::coords::build::{self, Step};
use crate::coords::numeric::NumericCoord;
use crate::error::Result;
use crate::values::exact::simplest_between;
use crate::values::text::format_g;
use crate::values::tolerance::NS_PER_S;
use crate::values::{Column, DType, FloatTy, Frac, IntTy, Num, NumTy, TimeTy, TimeUnit};

/// The positions of the labels a grid is checked against, ascending: the
/// ends, and the quartiles where the grid spans them (`_checked_positions`).
pub fn checked_at(count: usize, quartiles: bool) -> Vec<usize> {
    let mut out = vec![0, count - 1];
    if quartiles {
        out.extend([count / 4, count / 2, (3 * count) / 4]);
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The float dtype float labels were stored in: float32 where float64 ones
/// fit it exactly (`_stored_float_dtype`).
fn stored_float(values: &[f64], width: FloatTy) -> FloatTy {
    let fits = values.iter().all(|x| (*x as f32) as f64 == *x);
    if width == FloatTy::F64 && fits {
        FloatTy::F32
    } else {
        width
    }
}

/// `_read_coord` under the default snap: one list of 1-D numeric labels
/// put on the grid spanning them where every label is within `max_shift`
/// of it; with whether that moved any label. None keeps the labels.
pub fn snapped(
    coord: &Arc<NumericCoord>,
    max_shift: f64,
    limit: usize,
) -> Result<Option<(Arc<NumericCoord>, bool)>> {
    let values = coord.labels()?;
    let dtype = coord.num_dtype().clone();
    let ask = Ask {
        snap: true,
        decode: Decode::Same,
        stated: None,
        count: None,
        units: coord.units.clone(),
        max_shift,
        max_shift_text: String::new(),
        limit,
    };
    let Some(found) = stored_coord(values, &ask) else {
        return Err(crate::error::Error::value(
            "max_denominator should be at least 1",
        ));
    };
    let Coord::Numeric(out) = found.coord else {
        return Ok(None);
    };
    if !out.evenly_sampled() {
        return Ok(None);
    }
    let grid = out.labels()?;
    let n = values.len();
    // every label against the grid, in its own ticks, before any float:
    // integers and times subtract as int64 does, floats as float64
    let int = |x: Num| x.cast(NumTy::I64).int_value().unwrap_or(0) as i64;
    let (rel, span): (Vec<f64>, f64) = match &dtype {
        DType::Time(_) | DType::Int(_) => {
            let own = dtype.num_ty().unwrap_or(NumTy::I64);
            let rel = (0..n)
                .map(|i| int(values.get(i)).wrapping_sub(int(grid.get(i).cast(own))) as f64)
                .collect();
            let span = int(values.get(n - 1)).wrapping_sub(int(values.get(0))) as f64;
            (rel, span)
        }
        _ => {
            let rel = (0..n)
                .map(|i| values.get(i).as_f64() - grid.get(i).as_f64())
                .collect();
            (rel, values.get(n - 1).as_f64() - values.get(0).as_f64())
        }
    };
    finish(rel, span, n, max_shift, &out, values)
}

fn finish(
    rel: Vec<f64>,
    span: f64,
    n: usize,
    max_shift: f64,
    out: &Arc<NumericCoord>,
    values: &Column,
) -> Result<Option<(Arc<NumericCoord>, bool)>> {
    let step = span / (n as f64 - 1.0);
    let mut shift = 0.0f64;
    for r in rel {
        let s = r.abs() / step.abs();
        if s.is_nan() {
            return Ok(None);
        }
        shift = shift.max(s);
    }
    let near = shift <= max_shift;
    if !near {
        return Ok(None);
    }
    let grid = out.labels()?;
    let moved = (0..n).any(|i| !grid.get(i).num_eq(values.get(i)));
    Ok(Some((out.clone(), moved)))
}

/// How a reader turns stored labels into coordinate values (`decode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decode {
    /// As stored.
    Same,
    /// Integer counts of a time unit (`astype("datetime64[unit]")`).
    Ticks(TimeUnit),
    /// Epoch seconds, as `dascore.to_datetime64` reads an array of them.
    Seconds,
    /// Epoch seconds as `(values * 1e9).astype("datetime64[ns]")`.
    Nanos,
    /// Epoch seconds once divided, as `dascore.to_datetime64(values / d)`.
    SecondsOver(f64),
    /// Each label times a float (`labels * step`).
    Times(f64),
}

impl Decode {
    /// The labels decoded; None where the decode raises or is not numpy's
    /// cast the engine reproduces.
    pub fn apply(self, values: &Column) -> Option<Column> {
        let n = values.len();
        let dtype = values.dtype();
        let nums = || (0..n).map(|i| values.get(i));
        match self {
            Decode::Same => Some(values.clone()),
            Decode::Ticks(unit) => {
                if !matches!(dtype, DType::Int(_)) {
                    return None;
                }
                let ticks = nums()
                    .map(|x| x.int_value().and_then(|v| i64::try_from(v).ok()))
                    .collect::<Option<Vec<i64>>>()?;
                let ty = TimeTy {
                    delta: false,
                    unit,
                    mult: 1,
                };
                Some(Column::times(ticks, ty))
            }
            Decode::Seconds | Decode::Nanos | Decode::SecondsOver(_) => {
                if dtype != DType::Float(FloatTy::F64) {
                    return None;
                }
                let mut out = Vec::with_capacity(n);
                for x in nums().map(Num::as_f64) {
                    let x = match self {
                        Decode::SecondsOver(d) => x / d,
                        _ => x,
                    };
                    if !x.is_finite() {
                        // to_datetime64 reads non-finite seconds as NaT
                        if self == Decode::Nanos {
                            return None;
                        }
                        out.push(crate::values::NAT);
                        continue;
                    }
                    let ns = match self {
                        Decode::Nanos => (x * 1e9).trunc(),
                        _ => (x * 1e9).round_ties_even(),
                    };
                    if ns.abs() >= 2f64.powi(63) {
                        return None;
                    }
                    out.push(ns as i64);
                }
                Some(Column::times(out, TimeTy::ns(false)))
            }
            Decode::Times(step) => {
                let float = matches!(dtype, DType::Int(_) | DType::Float(FloatTy::F64));
                float.then(|| Column::f64s(nums().map(|x| x.as_f64() * step).collect()))
            }
        }
    }
}

/// `to_exact_fraction(x)`: the fraction of terms at most 100000 the double
/// is the nearest double to; Some(None) where there is none, and None
/// where the double's own fraction is past what the engine holds.
pub fn exact_fraction(x: f64) -> Option<Option<Frac>> {
    if !x.is_finite() {
        return Some(None);
    }
    if x == 0.0 {
        return Some(Some(Frac::int(0)));
    }
    let frac = exact_of(Num::PyFloat(x))?.limit_denominator(100_000)?;
    if frac.num.abs() > 100_000 {
        return Some(None);
    }
    Some((frac.to_f64() == x).then_some(frac))
}

/// The simplest fraction within two units in the last place of a double:
/// the one it was worked out from, as 1/30 or 1/204800, whose terms
/// `exact_fraction` bounds as dascore does. None past the fractions held.
pub fn simplest_fraction(x: f64) -> Option<Frac> {
    if x == 0.0 {
        return Some(Frac::int(0));
    }
    let size = x.abs();
    let [low, high] =
        [size.next_down().next_down(), size.next_up().next_up()].map(|x| exact_of(Num::PyFloat(x)));
    let found = simplest_between(low?, high?)?;
    Some(match x < 0.0 {
        true => Frac::int(0).checked_sub(found)?,
        false => found,
    })
}

/// `dc.to_timedelta64(seconds)` of a float, as a step.
pub fn seconds_step(seconds: f64) -> Option<Step> {
    if !seconds.is_finite() {
        return Some(Step::Num(Num::Time(crate::values::NAT, TimeTy::ns(true))));
    }
    let ns = (seconds * 1e9).round_ties_even();
    if ns.abs() >= 2f64.powi(63) {
        return None;
    }
    Some(Step::Num(Num::Time(ns as i64, TimeTy::ns(true))))
}

/// `step_from_rate(rate)`: the exact step in seconds of a simple rate in
/// Hz, else the nearest nanosecond; None where Python raises.
pub fn step_from_rate(rate: f64) -> Option<Step> {
    match exact_fraction(rate)? {
        Some(f) if f.num > 0 => Some(Step::Frac(f.recip())),
        _ if rate == 0.0 => None,
        _ => seconds_step(1.0 / rate),
    }
}

/// `step_from_interval(seconds)`: the exact step of a simple interval in
/// seconds, else the nearest nanosecond.
pub fn step_from_interval(seconds: f64) -> Option<Step> {
    match exact_fraction(seconds)? {
        Some(f) if f.num > 0 => Some(Step::Frac(f)),
        _ => seconds_step(seconds),
    }
}

/// A file's labels as a reader's `stored_coord` makes them: the coordinate,
/// and why the labels were kept as stored where snapping them was asked
/// for (the warning's "the stored {name} labels {kept}").
pub struct Labelled {
    pub coord: Coord,
    pub kept: Option<String>,
}

/// What a reader asks of `stored_coord` besides the labels.
pub struct Ask {
    /// Whether `snap` names the coordinate (`should_snap`).
    pub snap: bool,
    pub decode: Decode,
    /// The start and step the file states.
    pub stated: Option<(Num, Step)>,
    /// How many leading labels are samples.
    pub count: Option<usize>,
    pub units: Option<Arc<str>>,
    pub max_shift: f64,
    /// `str(max_shift)` as the config holds it.
    pub max_shift_text: String,
    pub limit: usize,
}

/// A spanning step (`_span_step`), in the labels' kind.
enum Spanned {
    Whole(i128),
    Exact(Frac),
    Float(f64),
}

/// `dascore.io.utils.stored_coord` of 1-D stored labels; None where dascore
/// raises, or does what the engine does not reproduce.
pub fn stored_coord(labels: &Column, ask: &Ask) -> Option<Labelled> {
    let count = ask.count.unwrap_or(labels.len()).min(labels.len());
    let snappable = matches!(
        labels.dtype(),
        DType::Int(_) | DType::Float(_) | DType::Time(_)
    );
    let exact = |kept: Option<String>| -> Option<Labelled> {
        let values = ask.decode.apply(&labels.window(0, 1, count))?;
        let coord = build::labelled(&values, ask.units.clone(), ask.limit).ok()?;
        Some(Labelled { coord, kept })
    };
    if !(ask.snap && snappable && count > 0) {
        return exact(None);
    }
    let positions = checked_at(count, ask.stated.is_none());
    let stored = labels.take(&positions);
    match sampled_coord(&stored, count, ask)? {
        Ok(coord) => Some(Labelled { coord, kept: None }),
        Err(reason) => exact(Some(reason)),
    }
}

/// Judge only the labels at `checked_at(count, ask.stated.is_none())`.
/// A rejected grid returns its reason so the reader can fetch all labels.
pub fn sampled_coord(
    stored: &Column,
    count: usize,
    ask: &Ask,
) -> Option<std::result::Result<Coord, String>> {
    let positions = checked_at(count, ask.stated.is_none());
    assert_eq!(stored.len(), positions.len());
    let values = widened(&ask.decode.apply(stored)?)?;
    let resolution = resolution_of(stored, ask.decode)?;
    let time = matches!(values.dtype(), DType::Time(_));
    let mut kept = None;
    if let DType::Int(IntTy::U64) = values.dtype()
        && (0..values.len()).any(|i| values.get(i).int_value().unwrap_or(0) > i64::MAX as i128)
    {
        kept = Some("exceed what int64 holds".to_string());
    }
    let int = matches!(values.dtype(), DType::Int(_));
    // integers are worked in int64, as numpy's astype gives them
    let values = if int {
        let cast = |i| values.get(i).cast(NumTy::I64).int_value().unwrap_or(0) as i64;
        Column::i64s((0..values.len()).map(cast).collect())
    } else {
        values
    };
    let last = values.get(values.len() - 1);
    let (start, step) = match &ask.stated {
        Some(stated) => *stated,
        None if kept.is_none() => {
            let start = values.get(0);
            if count == 1 {
                let coord = build::labelled(&values, ask.units.clone(), ask.limit).ok()?;
                return Some(Ok(coord));
            }
            if start.is_null() || last.is_null() {
                kept = Some("end in missing values".to_string());
                (start, Step::Num(Num::PyInt(0)))
            } else {
                match span_step(start, last, count, resolution, time, int)? {
                    None => {
                        kept = Some("do not advance".to_string());
                        (start, Step::Num(Num::PyInt(0)))
                    }
                    Some(step) => (start, step),
                }
            }
        }
        None => (values.get(0), Step::Num(Num::PyInt(0))),
    };
    if kept.is_none() {
        let ticks = step_ticks(&step, time, int)?;
        let shift = max_offset(&values, start, &ticks, &positions, time || int)?;
        let ticks_f = match ticks {
            Ticks::Exact(f) => f.to_f64(),
            Ticks::Float(x) => x,
        };
        let near = shift <= ask.max_shift + resolution / ticks_f.abs();
        if !near {
            let how = if ask.stated.is_some() {
                "stated start and step"
            } else {
                "first and last labels"
            };
            kept = Some(off_grid(shift, how, &ask.max_shift_text));
        }
    }
    if let Some(reason) = kept {
        return Some(Err(reason));
    }
    let coord = build::sampled(start, step, count, ask.units.clone()).ok()?;
    Some(Ok(coord))
}

/// Why labels `shift` steps off a grid stay as stored (`_off_grid_reason`).
fn off_grid(shift: f64, how: &str, max_shift: &str) -> String {
    format!(
        "sit up to {} steps off the grid built from its {how}, more than \
         dascore.config.max_shift ({max_shift}); the file may hold a gap, or its clock \
         may run apart from its sampling",
        format_g(shift, 2)
    )
}

/// Time labels in nanoseconds and floats in float64, as the helper works
/// them.
fn widened(values: &Column) -> Option<Column> {
    match values.dtype() {
        DType::Time(t) => {
            let ns = TimeTy::ns(t.delta);
            let out = (0..values.len())
                .map(|i| match values.get(i).cast(NumTy::Time(ns)) {
                    Num::Time(v, _) => Some(v),
                    _ => None,
                })
                .collect::<Option<Vec<i64>>>()?;
            Some(Column::times(out, ns))
        }
        DType::Float(_) => Some(Column::f64s(values.f64_values().into_owned())),
        _ => Some(values.clone()),
    }
}

/// The spacing of stored float labels near the largest, as decoded
/// (`_resolution`); zero for others.
fn resolution_of(stored: &Column, decode: Decode) -> Option<f64> {
    let width = match stored.dtype() {
        DType::Float(w) => w,
        _ => return Some(0.0),
    };
    let values = stored.f64_values();
    let top = values.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let pair = match stored_float(&values, width) {
        FloatTy::F32 => {
            let t = top as f32;
            [t as f64, f32::from_bits(t.to_bits() + 1) as f64]
        }
        FloatTy::F64 => [top, f64::from_bits(top.to_bits() + 1)],
    };
    let pair = Column::floats(pair.to_vec(), width);
    let decoded = decode.apply(&pair)?;
    Some(match decoded.dtype() {
        DType::Time(_) => {
            let ns = widened(&decoded)?;
            (tick_of(ns.get(1))? - tick_of(ns.get(0))?).abs() as f64
        }
        _ => (decoded.get(1).as_f64() - decoded.get(0).as_f64()).abs(),
    })
}

/// An integer label, or a time's ticks.
fn tick_of(x: Num) -> Option<i128> {
    match x {
        Num::Time(t, _) => Some(t as i128),
        other => other.int_value(),
    }
}

/// `_span_step`: None where it is zero ("do not advance").
fn span_step(
    first: Num,
    last: Num,
    count: usize,
    resolution: f64,
    time: bool,
    int: bool,
) -> Option<Option<Step>> {
    let spanned = if time || int {
        let (a, z) = (tick_of(first)?, tick_of(last)?);
        // numpy's int64 subtraction
        let ticks = (z as i64).wrapping_sub(a as i64) as i128;
        let exact = Frac::new(ticks, count as i128 - 1)
            .limit_denominator((1i128 << 62) / ticks.abs().max(1))?;
        let whole = exact.round();
        let off = Frac::int(whole).checked_sub(exact)?.abs();
        let off = off.checked_mul(Frac::int(count as i128 - 1))?;
        if whole != 0 && frac_le(off, resolution.max(0.5))? {
            Spanned::Whole(whole)
        } else {
            Spanned::Exact(exact)
        }
    } else {
        Spanned::Float((last.as_f64() - first.as_f64()) / (count as f64 - 1.0))
    };
    Some(match spanned {
        Spanned::Whole(w) if time => Some(Step::Num(Num::Time(w as i64, TimeTy::ns(true)))),
        Spanned::Whole(w) => Some(Step::Num(Num::PyInt(w))),
        Spanned::Exact(f) if f.num == 0 => None,
        Spanned::Exact(f) if time => {
            Some(Step::Frac(Frac::new(f.num, f.den.checked_mul(NS_PER_S)?)))
        }
        Spanned::Exact(f) => Some(Step::Frac(f)),
        Spanned::Float(x) if x == 0.0 || x.is_nan() => {
            if x == 0.0 {
                None
            } else {
                Some(Step::Num(Num::PyFloat(x)))
            }
        }
        Spanned::Float(x) => Some(Step::Num(Num::PyFloat(x))),
    })
}

/// Whether a fraction is at most a float, exactly, as Python compares them.
fn frac_le(a: Frac, x: f64) -> Option<bool> {
    if x.is_nan() {
        return Some(false);
    }
    if x.is_infinite() {
        return Some(x > 0.0);
    }
    let (mantissa, exp) = crate::values::exact::float_parts(x);
    // x = mantissa * 2^exp
    let m = mantissa as i128;
    if exp >= 0 {
        let rhs = m
            .checked_mul(1i128.checked_shl(exp as u32)?)?
            .checked_mul(a.den)?;
        Some(a.num <= rhs)
    } else {
        let lhs = a.num.checked_mul(1i128.checked_shl((-exp) as u32)?)?;
        Some(lhs <= m.checked_mul(a.den)?)
    }
}

/// A step in ticks (nanoseconds for times), exactly where it is
/// (`_step_ticks`).
enum Ticks {
    Exact(Frac),
    Float(f64),
}

fn step_ticks(step: &Step, time: bool, int: bool) -> Option<Ticks> {
    Some(match step {
        Step::Num(Num::Time(v, t)) => {
            let ns = Num::Time(*v, *t).cast(NumTy::Time(TimeTy::ns(true)));
            Ticks::Exact(Frac::int(tick_of(ns)?))
        }
        Step::Frac(f) if time => Ticks::Exact(f.checked_mul(Frac::int(NS_PER_S))?),
        Step::Frac(f) if int => Ticks::Exact(*f),
        Step::Frac(f) => Ticks::Float(f.to_f64()),
        Step::Num(x) if time => Ticks::Exact(exact_of(*x)?.checked_mul(Frac::int(NS_PER_S))?),
        Step::Num(x) if int => Ticks::Exact(exact_of(*x)?),
        Step::Num(x) => Ticks::Float(x.as_f64()),
        Step::Pair(..) => return None,
    })
}

/// `Fraction(x)` of a number.
pub(crate) fn exact_of(x: Num) -> Option<Frac> {
    if let Some(v) = x.int_value()
        && !matches!(x, Num::Float(..) | Num::PyFloat(_))
    {
        return Some(Frac::int(v));
    }
    let f = x.as_f64();
    if !f.is_finite() {
        return None;
    }
    let (mantissa, exp) = crate::values::exact::float_parts(f);
    let m = mantissa as i128;
    let power = 1i128.checked_shl(exp.unsigned_abs()).filter(|p| *p > 0)?;
    Some(if exp >= 0 {
        Frac::int(m.checked_mul(power)?)
    } else {
        Frac::new(m, power)
    })
}

/// The largest distance of a checked label from the grid's label at its
/// position, in steps (`_offsets`); NaN where any is.
fn max_offset(
    values: &Column,
    start: Num,
    ticks: &Ticks,
    positions: &[usize],
    whole: bool,
) -> Option<f64> {
    let mut shift = 0.0f64;
    for (i, k) in positions.iter().enumerate() {
        let off = if whole {
            let (v, s) = (tick_of(values.get(i))?, tick_of(start)?);
            let rel = (v as i64).wrapping_sub(s as i64) as i128;
            let (grid, ticks) = match ticks {
                Ticks::Exact(t) => (
                    Frac::new(t.num.checked_mul(*k as i128)?, t.den).floor(),
                    t.to_f64(),
                ),
                Ticks::Float(t) => ((*k as f64 * t).floor() as i128, *t),
            };
            ((rel - grid) as i64) as f64 / ticks
        } else {
            let t = match ticks {
                Ticks::Exact(t) => t.to_f64(),
                Ticks::Float(t) => *t,
            };
            let rel = values.get(i).as_f64() - start.as_f64();
            (rel - *k as f64 * t) / t
        };
        if off.is_nan() {
            return Some(f64::NAN);
        }
        shift = shift.max(off.abs());
    }
    Some(shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_from_rates() {
        assert_eq!(exact_fraction(1024.0), Some(Some(Frac::int(1024))));
        assert_eq!(exact_fraction(1.0 / 3000.0), Some(Some(Frac::new(1, 3000))));
        assert_eq!(exact_fraction(0.1234567891234), Some(None));
        assert!(matches!(step_from_rate(200.0), Some(Step::Frac(f)) if f == Frac::new(1, 200)));
        // 1/0.0001234567 Hz has no simple fraction: the nearest nanosecond
        let step = step_from_rate(0.000_123_456_7_f64.recip());
        assert!(matches!(step, Some(Step::Num(Num::Time(123_457, _)))));
        assert!(step_from_rate(0.0).is_none());
        assert!(
            matches!(step_from_interval(0.001), Some(Step::Frac(f)) if f == Frac::new(1, 1000))
        );
        // a step not above zero is the nearest nanosecond, as dascore's
        let ticks = |x| match step_from_interval(x) {
            Some(Step::Num(Num::Time(t, _))) => Some(t),
            _ => None,
        };
        assert_eq!((ticks(-0.001), ticks(0.0)), (Some(-1_000_000), Some(0)));
    }

    #[test]
    fn the_fraction_a_double_stands_for() {
        for (num, den) in [
            (1, 30),
            (1, 204_800),
            (100, 2997),
            (-13, 1000),
            (0, 1),
            (7, 1),
        ] {
            let found = simplest_fraction(num as f64 / den as f64);
            assert_eq!(found, Some(Frac::new(num, den)));
        }
        // one worked out twice, so two of its last places off
        assert_eq!(simplest_fraction(0.1 + 0.2), Some(Frac::new(3, 10)));
        // one in 2**127ths, whose sign an i128 loses
        let fine = (2f64.powi(52) + 1.0) * 2f64.powi(-127);
        for x in [f64::NAN, f64::INFINITY, f64::MIN_POSITIVE, fine, 1e300] {
            assert_eq!(simplest_fraction(x), None);
        }
    }

    #[test]
    fn steps_past_what_python_holds() {
        // to_exact_fraction refuses a non-finite value; to_timedelta64 makes
        // NaT of an infinity and raises past 292 years
        assert_eq!(exact_fraction(f64::INFINITY), Some(None));
        assert!(matches!(seconds_step(f64::INFINITY), Some(Step::Num(n)) if n.is_null()));
        assert!(seconds_step(1e300).is_none());
        assert!(exact_of(Num::f64(f64::NAN)).is_none());
        // Fraction(1, 2) <= nan, inf and -inf
        let half = Frac::new(1, 2);
        assert_eq!(
            [f64::NAN, f64::INFINITY, f64::NEG_INFINITY].map(|x| frac_le(half, x)),
            [Some(false), Some(true), Some(false)]
        );
        assert!(step_ticks(&Step::Pair(1, 2), false, true).is_none());
        assert!(
            matches!(step_ticks(&Step::Frac(half), false, false), Some(Ticks::Float(x)) if x == 0.5)
        );
    }

    #[test]
    fn decodes() {
        let ints = Column::i64s(vec![1, 2]);
        let us = Decode::Ticks(TimeUnit::Us).apply(&ints).unwrap();
        assert!(matches!(us.get(1), Num::Time(2, t) if t.unit == TimeUnit::Us));
        let seconds = Column::f64s(vec![1.5, f64::NAN]);
        let ns = Decode::Seconds.apply(&seconds).unwrap();
        assert!(matches!(ns.get(0), Num::Time(1_500_000_000, _)));
        assert!(ns.get(1).is_null());
        assert!(Decode::Nanos.apply(&seconds).is_none());
        let scaled = Decode::Times(0.5).apply(&ints).unwrap();
        assert_eq!(scaled.get(1).as_f64(), 1.0);
        assert!(Decode::Seconds.apply(&ints).is_none());
    }
}
