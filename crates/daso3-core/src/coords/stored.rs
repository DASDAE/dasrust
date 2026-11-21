//! The reader snap helper (`dascore.io.utils.stored_coord`) for labels a
//! file stores with no start or step of their own: the grid spanning the
//! first and last labels in their count, where every checked label (the
//! ends and quartiles) sits within `max_shift` steps of it, beyond what
//! its stored precision resolves; else the labels as stored. A spanning
//! step is a whole number of ticks where that keeps the last label within
//! its stored precision, else an exact fraction of one.

use std::sync::Arc;

use crate::coords::build::Step;
use crate::coords::error::Result;
use crate::coords::numeric::NumericCoord;
use crate::coords::request::{self, Made, Request};
use crate::values::{Column, DType, FloatTy, Frac, IntTy, Num, NumTy, TimeTy};

/// Python's `Fraction.limit_denominator`: the closest fraction with a
/// denominator at most `max`, the smaller denominator on a tie; None where
/// `max` is below one, which Python refuses.
pub fn limit_denominator(x: Frac, max: i128) -> Option<Frac> {
    if max < 1 {
        return None;
    }
    if x.den <= max {
        return Some(x);
    }
    let (mut p0, mut q0, mut p1, mut q1) = (0i128, 1i128, 1i128, 0i128);
    let (mut n, mut d) = (x.num, x.den);
    loop {
        let a = n.div_euclid(d);
        let q2 = q0 + a * q1;
        if q2 > max {
            break;
        }
        (p0, q0, p1, q1) = (p1, q1, p0 + a * p1, q2);
        (n, d) = (d, n - a * d);
    }
    let k = (max - q0).div_euclid(q1);
    Some(if 2 * d * (q0 + k * q1) <= x.den {
        Frac::new(p1, q1)
    } else {
        Frac::new(p0 + k * p1, q0 + k * q1)
    })
}

/// Python's `round` of a fraction: to the nearest integer, ties to even.
pub fn round_even(x: Frac) -> i128 {
    let (floor, rest) = (x.num.div_euclid(x.den), x.num.rem_euclid(x.den));
    match (2 * rest).cmp(&x.den) {
        std::cmp::Ordering::Less => floor,
        std::cmp::Ordering::Greater => floor + 1,
        std::cmp::Ordering::Equal if floor % 2 == 0 => floor,
        std::cmp::Ordering::Equal => floor + 1,
    }
}

/// The positions of the labels a spanning grid is checked against.
fn checked(count: usize) -> Vec<usize> {
    let mut out = vec![0, count - 1, count / 4, count / 2, (3 * count) / 4];
    out.sort_unstable();
    out.dedup();
    out
}

/// The kind of labels, as the helper works them: nanosecond ticks for
/// times, int64 for integers, float64 for floats.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Time(bool),
    Int,
    Float,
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

/// The spacing of stored float labels near the largest (`_resolution`).
fn resolution(stored: &[f64], width: FloatTy) -> f64 {
    let top = stored.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    match stored_float(stored, width) {
        FloatTy::F32 => {
            let t = top as f32;
            (f32::from_bits(t.to_bits() + 1) - t).abs() as f64
        }
        FloatTy::F64 => (f64::from_bits(top.to_bits() + 1) - top).abs(),
    }
}

/// How the labels at `positions` sit from a spanning grid, or why they stay
/// as stored.
enum Span {
    Grid(Num, Step),
    Kept,
    /// What dascore's helper raises on.
    Refused,
}

/// The grid the checked labels span, where each sits on it.
fn span(values: &Column, dtype: &DType, max_shift: f64) -> Span {
    let count = values.len();
    let positions = checked(count);
    let kind = match dtype {
        DType::Time(t) => Kind::Time(t.delta),
        DType::Int(_) => Kind::Int,
        DType::Float(_) => Kind::Float,
        _ => return Span::Kept,
    };
    let picked: Vec<Num> = positions.iter().map(|&i| values.get(i)).collect();
    if kind == Kind::Float {
        let width = match dtype {
            DType::Float(w) => *w,
            _ => FloatTy::F64,
        };
        let stored: Vec<f64> = picked.iter().map(|x| x.as_f64()).collect();
        return float_span(&stored, &positions, count, width, max_shift);
    }
    // integers and times, in int64 ticks
    let mut ticks = vec![];
    for x in &picked {
        let t = match (kind, x) {
            (Kind::Time(d), x) => match x.cast(NumTy::Time(TimeTy::ns(d))) {
                Num::Time(v, _) => Some(v as i128),
                _ => None,
            },
            (_, Num::Int(v, _)) if *v > i64::MAX as i128 => return Span::Kept,
            (_, x) => x.int_value(),
        };
        let Some(t) = t else { return Span::Kept };
        ticks.push(t);
    }
    let time = matches!(kind, Kind::Time(_));
    if time
        && (ticks[0] == crate::values::NAT as i128
            || *ticks.last().unwrap() == crate::values::NAT as i128)
    {
        return Span::Kept;
    }
    let first = ticks[0];
    let whole = ticks.last().unwrap() - first;
    let Some(exact) = limit_denominator(
        Frac::new(whole, count as i128 - 1),
        (1i128 << 62) / whole.abs().max(1),
    ) else {
        return Span::Refused;
    };
    let rounded = round_even(exact);
    // within half a tick at the last label: integers and times are exact
    let off = (rounded * exact.den - exact.num).abs();
    let close = 2 * off * (count as i128 - 1) <= exact.den;
    // in ticks: a whole step, or the exact fraction
    let (step, tick) = if rounded != 0 && close {
        let step = if let Kind::Time(_) = kind {
            Step::Num(Num::Time(rounded as i64, TimeTy::ns(true)))
        } else {
            Step::Num(Num::PyInt(rounded))
        };
        (step, Frac::int(rounded))
    } else if exact.num == 0 {
        return Span::Kept;
    } else if time {
        (
            Step::Frac(Frac::new(exact.num, exact.den * 1_000_000_000)),
            exact,
        )
    } else {
        (Step::Frac(exact), exact)
    };
    let mut shift = 0.0f64;
    for (k, t) in positions.iter().zip(&ticks) {
        let grid = Frac::new(*k as i128 * tick.num, tick.den).floor();
        let off = (t - first - grid) as f64 / tick.to_f64();
        shift = shift.max(off.abs());
    }
    // NaN fails
    let near = shift <= max_shift;
    if !near {
        return Span::Kept;
    }
    let start = match kind {
        Kind::Time(d) => Num::Time(first as i64, TimeTy::ns(d)),
        _ => Num::Int(first, IntTy::I64),
    };
    Span::Grid(start, step)
}

fn float_span(
    stored: &[f64],
    positions: &[usize],
    count: usize,
    width: FloatTy,
    max_shift: f64,
) -> Span {
    let resolution = resolution(stored, width);
    let (first, last) = (stored[0], *stored.last().unwrap());
    if first.is_nan() || last.is_nan() {
        return Span::Kept;
    }
    let step = (last - first) / (count as f64 - 1.0);
    if step == 0.0 || step.is_nan() {
        return Span::Kept;
    }
    let mut shift = 0.0f64;
    for (k, x) in positions.iter().zip(stored) {
        let off = ((x - first) - *k as f64 * step) / step;
        shift = if off.is_nan() {
            f64::NAN
        } else {
            shift.max(off.abs())
        };
        if shift.is_nan() {
            return Span::Kept;
        }
    }
    let near = shift <= max_shift + resolution / step.abs();
    if !near {
        return Span::Kept;
    }
    Span::Grid(
        Num::Float(first, FloatTy::F64),
        Step::Num(Num::PyFloat(step)),
    )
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
    let (start, step) = match span(values, &dtype, max_shift) {
        Span::Grid(start, step) => (start, step),
        Span::Kept => return Ok(None),
        Span::Refused => {
            return Err(crate::coords::error::Error::value(
                "max_denominator should be at least 1",
            ));
        }
    };
    let req = Request {
        start: Some(Some(start)),
        step: Some(Some(step)),
        shape: Some(Some(vec![values.len()])),
        units: Some(coord.units.clone()),
        limit,
        ..Request::default()
    };
    let Made::Numeric(out) = request::get_coord(&req)? else {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_fractions() {
        // Fraction(3141592653589793, 10**15).limit_denominator(10) == 22/7
        let pi = Frac::new(3_141_592_653_589_793, 1_000_000_000_000_000);
        assert_eq!(limit_denominator(pi, 10), Some(Frac::new(22, 7)));
        assert_eq!(limit_denominator(pi, 100), Some(Frac::new(311, 99)));
        let x = Frac::new(4321, 8765);
        assert_eq!(limit_denominator(x, 10_000), Some(x));
        assert_eq!(limit_denominator(x, 0), None);
        assert_eq!(round_even(Frac::new(5, 2)), 2);
        assert_eq!(round_even(Frac::new(7, 2)), 4);
        assert_eq!(round_even(Frac::new(-5, 2)), -2);
        assert_eq!(round_even(Frac::new(7, 3)), 2);
    }
}
