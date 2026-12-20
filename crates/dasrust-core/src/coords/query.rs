//! Questions a coordinate answers: its range, sample counts, the next index
//! of a value, and whether two coordinates are equal.

use std::cmp::Ordering;
use std::sync::Arc;

use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::select::{self, Bound};
use crate::err;
use crate::error::{Arg, Error, Kind, Result};
use crate::values::{Column, DType, FloatTy, Frac, IntTy, Num, NumTy};

/// `coord_range(extend)`: the span, extended to the exclusive end.
pub fn coord_range(coord: &NumericCoord, extend: bool) -> Result<Num> {
    if let (true, Some(Run::Exact(g))) = (extend, coord.grid()) {
        let n = coord.len()? as i128;
        let span = (g.tick(n) - g.tick(0)).abs();
        let span = IntTy::I64.wrap(span) as i64;
        return Ok(if coord.is_time() {
            Num::ns(span, true)
        } else {
            Num::i64(span)
        });
    }
    if extend && !coord.evenly_sampled() {
        let msg = "If extend is True, the coord_range can only be called on evenly sampled coordinates but {} is not.";
        return Err(Error::new(Kind::Coord, msg, vec![Arg::This]));
    }
    let span = (coord.max()? - coord.min()?)?;
    if extend {
        let step = coord
            .step
            .ok_or_else(|| Error::coord("an evenly sampled coordinate has a step"))?;
        return Ok((span + step.abs())?);
    }
    Ok(span)
}

/// `get_sample_count(value, samples=False)`: how many samples a value spans,
/// rounded away from zero, so a negative value counts backward.
pub fn sample_count(coord: &NumericCoord, value: Bound, enforce: bool) -> Result<i128> {
    check_counted(coord)?;
    let compat = select::compatible_from_start(coord, value)?
        .ok_or_else(|| err!(Type, "unsupported operand type(s) for -: 'NoneType'"))?;
    let duration = (compat - coord.min()?)?;
    let count = match coord.grid() {
        Some(Run::Exact(g)) => {
            let ticks = match duration {
                Num::Time(..) => Frac::int(duration.ns_ticks().unwrap_or(0) as i128),
                other if other.is_int() => Frac::int(other.int_value().unwrap_or(0)),
                other => match float_fraction(other.as_f64()) {
                    Ok(f) => f,
                    // a span too small for a fraction is less than a sample,
                    // one forward or back
                    Err(_) if other.as_f64().abs() < 1.0 => {
                        return enforce_length(coord, other.as_f64().signum() as i128, enforce);
                    }
                    Err(e) => return Err(e),
                },
            };
            // Python's Fraction refuses a zero step
            let step = g.step_ticks().abs();
            if step.num == 0 {
                let msg = "Fraction({}, 0)";
                return Err(Error::new(Kind::ZeroDivision, msg, vec![ticks.num.into()]));
            }
            let ratio = ticks.checked_div(step).ok_or_else(past_i128)?;
            if ratio < Frac::int(0) {
                ratio.floor()
            } else {
                ratio.ceil()
            }
        }
        _ => {
            let step = coord.step.ok_or_else(|| Error::coord("no step"))?;
            let mut ratio = (duration / step.abs())?;
            if let DType::Float(width) = *coord.num_dtype() {
                let nearest = round_like(ratio);
                let min = coord.min()?;
                let gap = crate::coords::build::spacing(min.as_f64().abs(), width);
                let tol = (Num::PyInt(10) * ((Num::Float(gap, width) / step)?).abs())?;
                if ((ratio - nearest)?).abs().le(tol) {
                    ratio = nearest;
                }
            }
            let x = ratio.cast(NumTy::PyFloat).as_f64();
            if x.is_nan() {
                return Err(err!(Value, "cannot convert float NaN to integer"));
            }
            if !x.is_finite() {
                return Err(err!(Overflow, "cannot convert float infinity to integer"));
            }
            let count = if x < 0.0 { x.floor() } else { x.ceil() };
            if count.abs() >= 2f64.powi(127) {
                return Err(past_i128());
            }
            count as i128
        }
    };
    enforce_length(coord, count, enforce)
}

/// The sample count of a value already in samples.
pub fn sample_count_of_samples(coord: &NumericCoord, samples: i128, enforce: bool) -> Result<i128> {
    check_counted(coord)?;
    enforce_length(coord, samples, enforce)
}

fn check_counted(coord: &NumericCoord) -> Result<()> {
    if coord.ndim() != 1 {
        return Err(Error::coord("get sample count only works for 1D coords."));
    }
    if !coord.evenly_sampled() {
        return Err(Error::coord(
            "Coordinate is not evenly sampled, can't get sample count.",
        ));
    }
    Ok(())
}

fn enforce_length(coord: &NumericCoord, samples: i128, enforce: bool) -> Result<i128> {
    let n = coord.len()? as i128;
    if enforce && samples > n {
        let msg =
            "value of {} with samples={} results in a window larger than coordinate length of {}.";
        return Err(Error::new(
            Kind::Parameter,
            msg,
            vec![Arg::Input(0), samples.into(), n.into()],
        ));
    }
    Ok(samples)
}

/// `np.round` of a ratio, in its own type.
#[inline]
pub(crate) fn round_like(value: Num) -> Num {
    match value {
        Num::Float(x, FloatTy::F32) => {
            Num::Float((x as f32).round_ties_even() as f64, FloatTy::F32)
        }
        Num::Float(x, t) => Num::Float(x.round_ties_even(), t),
        Num::PyFloat(x) => Num::f64(x.round_ties_even()),
        other => other,
    }
}

/// The refusal of a sample count an i128 cannot hold (a deviation).
fn past_i128() -> Error {
    Error::overflow("the sample count exceeds an i128")
}

/// A float as the fraction it exactly is (`Fraction(x)`).
pub(crate) fn float_fraction(x: f64) -> Result<Frac> {
    let (m, e) = crate::values::exact::float_parts(x);
    // the mantissa's bits shifted up must leave an i128 its sign
    let bits = 64 - m.unsigned_abs().leading_zeros() as i32;
    if !x.is_finite() || e < -126 || bits + e > 127 {
        return Err(err!(Overflow, "cannot convert float to a fraction"));
    }
    Ok(if e >= 0 {
        Frac::int((m as i128) << e)
    } else {
        Frac::new(m as i128, 1i128 << (-e))
    })
}

/// The index each value would have (`get_next_index`): the next, not the
/// closest, where a value falls between labels. Samples come as positions,
/// values as already compatible numbers.
pub enum Next {
    Samples(Vec<i64>),
    Values(Vec<Num>),
}

fn unsorted() -> Error {
    let msg = "Coords must be sorted to use get_next_index, {} is not.";
    Error::new(Kind::Coord, msg, vec![Arg::This])
}

/// `get_next_index(samples=True)` of a coordinate of any labels, `n` of
/// them, `sorted` or refused: negative positions count from the end.
pub fn next_samples(
    sorted: bool,
    n: i64,
    mut array: Vec<i64>,
    allow_out: bool,
) -> Result<Vec<i64>> {
    if !sorted {
        return Err(unsorted());
    }
    if !allow_out {
        for x in array.iter_mut().filter(|x| **x < 0) {
            *x += n;
        }
        if array.iter().any(|x| !(0..n).contains(x)) {
            return Err(out_of_bounds(Column::i64s(array)));
        }
    }
    Ok(array)
}

pub fn next_index(
    coord: &NumericCoord,
    query: Next,
    allow_out: bool,
    relative: bool,
) -> Result<Vec<i64>> {
    let (sorted, n) = (coord.sorted()?, coord.len()? as i64);
    match query {
        Next::Samples(array) => next_samples(sorted, n, array, allow_out),
        Next::Values(_) if !sorted => Err(unsorted()),
        Next::Values(values) => {
            let mut compat = vec![];
            for v in values {
                compat.push(select::compatible(coord, Bound::Value(v), relative)?.unwrap_or(v));
            }
            let column = Column::from_nums(&promoted_dtype(&compat), compat.iter().copied())
                .ok_or_else(|| Error::coord("values are numbers"))?;
            // NaN compares false with both ends, so it would pass the bounds check
            if column.nums().any(Num::is_null) {
                let msg = "A NaN or NaT value has no index in {}";
                return Err(Error::new(Kind::Value, msg, vec![Arg::This]));
            }
            if column.dtype().is_time() != coord.num_dtype().is_time() {
                // numpy has no comparison of times with numbers
                let template = "ufunc 'greater' did not contain a loop with signature \
                                matching types ({!r}, {!r})";
                let args = vec![
                    Arg::DType(column.dtype()),
                    Arg::DType(coord.num_dtype().clone()),
                ];
                return Err(Error::new(Kind::Type, template, args));
            }
            let column = select::onto_grid(coord, &column)?;
            let (low, high) = (coord.min()?, coord.max()?);
            let outside = column.nums().any(|x| x.gt(high) || x.lt(low));
            if outside && !allow_out {
                return Err(out_of_bounds(column));
            }
            // a zero step clamps, as a falsy step does in dascore
            if outside && coord.step.is_some_and(Num::truthy) {
                return out_of_bounds_indices(coord, &column);
            }
            let clamped: Vec<Num> = column
                .nums()
                .map(|x| {
                    if x.gt(high) {
                        high
                    } else if x.lt(low) {
                        low
                    } else {
                        x
                    }
                })
                .collect();
            forward_indices(coord, &clamped)
        }
    }
}

fn out_of_bounds(values: Column) -> Error {
    Error::new(
        Kind::Value,
        "Value: {} is out of bounds for {}",
        vec![Arg::Column(values), Arg::This],
    )
}

/// The dtype numpy makes of these numbers as one array.
pub fn promoted_dtype(values: &[Num]) -> DType {
    let dtypes: Vec<DType> = values.iter().map(|v| select::strong(*v).dtype()).collect();
    DType::promote_all(&dtypes).unwrap_or(DType::F64)
}

fn forward_indices(coord: &NumericCoord, values: &[Num]) -> Result<Vec<i64>> {
    if coord.grid().is_none() {
        return select::searched_index(coord, values, true);
    }
    values
        .iter()
        .map(|v| select::index_many(coord, *v, true))
        .collect()
}

/// Positions past either end of an evenly sampled coordinate (`_out_of_bounds_indices`).
fn out_of_bounds_indices(coord: &NumericCoord, values: &Column) -> Result<Vec<i64>> {
    match coord.grid() {
        Some(Run::Exact(_)) => {
            let n = coord.len()? as i64;
            let last = coord.index_values(&[n - 1])?.get(0);
            let sorted = coord.sorted()?;
            values
                .nums()
                .map(|v| {
                    let beyond = if sorted { v.gt(last) } else { v.lt(last) };
                    select::index_many(coord, v, !beyond)
                })
                .collect()
        }
        _ => {
            let (low, step) = (
                coord.min()?,
                coord.step.ok_or_else(|| Error::coord("no step"))?,
            );
            values
                .nums()
                .map(|v| {
                    Ok(((v - low)? / step)?
                        .cast(NumTy::I64)
                        .int_value()
                        .unwrap_or(0) as i64)
                })
                .collect()
        }
    }
}

/// Whether two numeric coordinates hold equal labels and units however
/// split (`NumericCoord.__eq__`): fields first, then labels compared with
/// `np.isclose`.
pub fn equal(a: &NumericCoord, b: &NumericCoord) -> Result<bool> {
    if let (Some(x), Some(y)) = (a.grid(), b.grid())
        && !same_run(x, y)
        && a.shape == b.shape
    {
        let n = a.len()? as i64;
        let ends = [0, n - 1];
        let (p, q) = (
            x.grid_labels(&ends, a.num_dtype())?,
            y.grid_labels(&ends, a.num_dtype())?,
        );
        if !p.array_equal(&q, false) {
            return Ok(false);
        }
    }
    let base = a.units == b.units && a.shape == b.shape && a.dtype == b.dtype;
    if base && same_step(a, b) && same_runs(a, b)? {
        return Ok(true);
    }
    if !base || a.ndim() != 1 || a.is_blank() || b.is_blank() {
        return Ok(false);
    }
    // the end labels first, then run by run where both split alike, as
    // equal runs hold equal labels
    let (la, lb) = (a.labels()?, b.labels()?);
    let n = la.len();
    let mut spans = vec![(0, n.min(1)), (n.saturating_sub(1), n)];
    let starts = a.offsets();
    if starts == b.offsets() {
        let stops = starts.iter().skip(1).copied().chain([n]);
        for ((start, stop), (x, y)) in starts.iter().zip(stops).zip(a.runs().iter().zip(b.runs())) {
            if !same_run(x, y) {
                spans.push((*start, stop));
            }
        }
    } else {
        spans.push((0, n));
    }
    for (low, high) in spans {
        let (p, q) = (la.window(low, 1, high - low), lb.window(low, 1, high - low));
        if !(p.array_equal(&q, false) || values_equal(&p, &q)) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn same_step(a: &NumericCoord, b: &NumericCoord) -> bool {
    use crate::coords::build::Step;
    match (a.step, b.step) {
        // a blank's exact step as it was given: a tuple equals only a
        // tuple of the same terms, a Fraction an equal Fraction
        (None, None) => match (a.fraction_step, b.fraction_step) {
            (None, None) => true,
            (Some(Step::Pair(p, q)), Some(Step::Pair(r, s))) => (p, q) == (r, s),
            (Some(Step::Frac(x)), Some(Step::Frac(y))) => x == y,
            _ => false,
        },
        (Some(x), Some(y)) => x.num_eq(y) || (x.is_null() && y.is_null()),
        _ => false,
    }
}

/// Whether two runs are equal as dascore's dataclasses compare.
fn same_run(x: &Run, y: &Run) -> bool {
    match (x, y) {
        (Run::Exact(a), Run::Exact(b)) => a == b,
        (Run::Float(a), Run::Float(b)) => {
            a.origin.num_eq(b.origin)
                && a.step.num_eq(b.step)
                && (a.count, a.k0, a.stride, a.parent) == (b.count, b.k0, b.stride, b.parent)
        }
        (Run::Labels(a), Run::Labels(b)) => {
            a.store.id() == b.store.id()
                && (a.count, a.offset, a.stride) == (b.count, b.offset, b.stride)
        }
        (Run::Blank(a), Run::Blank(b)) => {
            let end = |p: Option<Num>, q: Option<Num>| match (p, q) {
                (None, None) => true,
                (Some(p), Some(q)) => p.num_eq(q),
                _ => false,
            };
            a.shape == b.shape && end(a.start, b.start) && end(a.stop, b.stop)
        }
        _ => false,
    }
}

/// The runs compared as `_label_fields` spells them: stored runs as their
/// labels, close where `np.isclose` says.
fn same_runs(a: &NumericCoord, b: &NumericCoord) -> Result<bool> {
    if a.runs_count() != b.runs_count() {
        return Ok(false);
    }
    for (x, y) in a.runs().iter().zip(b.runs()) {
        let same = match (x, y) {
            (Run::Labels(_), Run::Labels(_)) => {
                let (p, q) = (a.run_labels(x, None)?, b.run_labels(y, None)?);
                p.len() == q.len() && values_equal(&p, &q)
            }
            (Run::Labels(_), _) | (_, Run::Labels(_)) => false,
            _ => same_run(x, y),
        };
        if !same {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `values_equal` of two label arrays: nulls at the same places, and
/// `all_close` (np.isclose, or `==` for times).
fn values_equal(a: &Column, b: &Column) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let nulls = crate::pool::all(a.len(), |i| a.get(i).is_null() == b.get(i).is_null());
    nulls && all_close(a, b)
}

/// `all_close`: `np.isclose`, a null on either side matching; times compare
/// exactly.
fn all_close(a: &Column, b: &Column) -> bool {
    let n = a.len().min(b.len());
    // np.isclose refuses times, so they compare with ==, where NaT is
    // unequal and no instant equals a duration or a number
    if a.dtype().is_time() || b.dtype().is_time() {
        if a.dtype().kind() != b.dtype().kind() {
            return n == 0;
        }
        return crate::pool::all(n, |i| a.get(i).num_eq(b.get(i)));
    }
    crate::pool::all(n, |i| {
        let (x, y) = (a.get(i), b.get(i));
        x.is_null() || y.is_null() || is_close(x, y)
    })
}

/// `np.isclose(x, y)` with rtol 1e-5 and atol 1e-8, in the float type
/// numpy computes it in.
pub fn is_close(x: Num, y: Num) -> bool {
    let both32 = matches!(
        (x, y),
        (Num::Float(_, FloatTy::F32), Num::Float(_, FloatTy::F32))
    );
    if both32 {
        let (p, q) = (x.as_f64() as f32, y.as_f64() as f32);
        if p.is_infinite() || q.is_infinite() {
            return p == q;
        }
        return (p - q).abs() <= 1e-8f32 + 1e-5f32 * q.abs();
    }
    let (p, q) = (x.as_f64(), y.as_f64());
    if p.is_infinite() || q.is_infinite() {
        return p == q;
    }
    (p - q).abs() <= 1e-8 + 1e-5 * q.abs()
}

/// `approx_equal`: shape, blanks by `==`, equal grid runs, else
/// `all_close`, whose answer is a numpy bool (the second value says so).
pub fn approx_equal(a: &Arc<NumericCoord>, b: &Arc<NumericCoord>) -> Result<(bool, bool)> {
    if Arc::ptr_eq(a, b) {
        return Ok((true, false));
    }
    if a.shape != b.shape {
        return Ok((false, false));
    }
    match (a.is_blank(), b.is_blank()) {
        (true, true) => return Ok((equal(a, b)?, false)),
        (true, false) | (false, true) => return Ok((false, false)),
        _ => {}
    }
    let grids = a.runs().iter().chain(b.runs()).all(Run::is_grid);
    if grids
        && a.runs_count() == b.runs_count()
        && a.runs().iter().zip(b.runs()).all(|(x, y)| same_run(x, y))
    {
        return Ok((true, false));
    }
    Ok((all_close(a.labels()?, b.labels()?), true))
}

/// Where the labels two coordinates both hold sit in one of them, in the
/// order of those labels (`order(intersect1d(..))`).
#[derive(Debug, PartialEq, Eq)]
pub enum Overlap {
    Positions(Vec<i64>),
    /// The samples `start..stop`, at least two of them.
    Span(i64, i64),
}

/// `align_to(other)`: None where the coordinates are equal, or a blank's
/// length broadcasts against the other's; else where the labels both hold
/// sit in each (unordered labels with numpy's argsort).
pub fn align(
    a: &NumericCoord,
    b: &NumericCoord,
    argsort: Option<&[i64]>,
    other_argsort: Option<&[i64]>,
) -> Result<Option<(Overlap, Overlap)>> {
    if equal(a, b)? {
        return Ok(None);
    }
    if a.ndim() != 1 {
        return Err(Error::coord("can only align 1D coords."));
    }
    if a.is_blank() || b.is_blank() {
        let (n, m) = (a.len()?, b.len()?);
        if n == 1 || m == 1 || n == m {
            return Ok(None);
        }
        let msg = "Non coordinates must be the same length as coordinate or length 1 for broadcasting to work.";
        return Err(Error::coord(msg));
    }
    if let Some(found) = grid_overlap(a, b) {
        return Ok(Some(found));
    }
    a.labels()?.meets(b.labels()?)?;
    let common = intersect(a.labels()?, b.labels()?);
    let first = select::order_values(a, &common, argsort)?;
    let second = select::order_values(b, &common, other_argsort)?;
    Ok(Some((
        Overlap::Positions(first),
        Overlap::Positions(second),
    )))
}

/// The overlap of two exact grids with one step on one lattice, found from
/// their terms; None for any other pair. Labels are ticks (ints, ns time),
/// one step apart at least, so b's label j is a's label j + m for the m
/// their ideal origins differ by, and no other pair of labels is equal.
fn grid_overlap(a: &NumericCoord, b: &NumericCoord) -> Option<(Overlap, Overlap)> {
    let (Some(Run::Exact(g)), Some(Run::Exact(h))) = (a.grid(), b.grid()) else {
        return None;
    };
    let ticks = a.num_dtype() == b.num_dtype() && a.num_dtype().tick_scale() == Some(1);
    // under a tick apart, labels repeat, and only the general path keeps each
    let distinct = g.num.abs() >= g.den;
    if !ticks || !distinct || g.step_ticks() != h.step_ticks() {
        return None;
    }
    let apart = h.ideal_origin().checked_sub(g.ideal_origin())?;
    let steps = apart.checked_div(g.step_ticks())?;
    if !steps.is_int() {
        return None;
    }
    let m = i64::try_from(steps.num).ok()?;
    let (low, high) = (m.max(0), g.count.min(h.count.checked_add(m)?));
    if high - low >= 2 && g.num > 0 {
        return Some((Overlap::Span(low, high), Overlap::Span(low - m, high - m)));
    }
    // fewer than two labels, or descending ones, which the common labels
    // (ascending) visit backwards
    let first: Vec<i64> = (low..high.max(low)).rev().collect();
    let second = first.iter().map(|k| k - m).collect();
    Some((Overlap::Positions(first), Overlap::Positions(second)))
}

/// `np.intersect1d(a, b)`: the sorted unique values both hold.
fn intersect(a: &Column, b: &Column) -> Column {
    let dtype = DType::promote(&a.dtype(), &b.dtype()).unwrap_or(DType::F64);
    let sort = |c: &Column| {
        let mut v: Vec<Num> = c
            .nums()
            .filter(|x| !x.is_null())
            .map(|x| x.cast(dtype.num_ty().unwrap_or(NumTy::F64)))
            .collect();
        v.sort_by(|x, y| x.compare(*y).unwrap_or(Ordering::Equal));
        v.dedup_by(|x, y| x.num_eq(*y));
        v
    };
    let (left, right) = (sort(a), sort(b));
    let common: Vec<Num> = left
        .into_iter()
        .filter(|x| {
            right
                .binary_search_by(|y| y.compare(*x).unwrap_or(Ordering::Equal))
                .is_ok()
        })
        .collect();
    Column::from_nums(&dtype, common).expect("numeric")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::exact_grid::ExactGrid;
    use crate::values::CoordDType;

    fn grid(origin: i128, num: i128, den: i128, phase: i128, count: i64) -> NumericCoord {
        let g = ExactGrid::new(origin, num, den, count, 0, phase).unwrap();
        let dtype = Some(CoordDType::native(DType::I64));
        NumericCoord::new(vec![Run::Exact(g)], dtype, None, None).unwrap()
    }

    fn positions(overlap: Overlap) -> Vec<i64> {
        match overlap {
            Overlap::Positions(p) => p,
            Overlap::Span(start, stop) => (start..stop).collect(),
        }
    }

    /// A float whose exact fraction passes an i128 is refused, not wrapped.
    #[test]
    fn wide_floats_refuse_their_fraction() {
        let wide = f64::from_bits(0x483f_ffff_ffff_ffff); // 0x1.fffffffffffffp+132
        assert!(float_fraction(wide).is_err());
        // 127 bits, the most an i128 holds with its sign
        let fits = 9_007_199_254_740_991.0 * 2f64.powi(74);
        assert_eq!(
            float_fraction(fits).unwrap(),
            Frac::int(((1i128 << 53) - 1) << 74)
        );
        assert_eq!(float_fraction(2f64.powi(126)).unwrap(), Frac::int(1 << 126));
        assert!(float_fraction(2f64.powi(127)).is_err());
    }

    #[test]
    fn rounds_as_numpy_rounds() {
        // np.round(2.5) is 2.0, np.round(np.int64(3)) stays 3
        assert!(matches!(round_like(Num::PyFloat(2.5)), Num::Float(x, FloatTy::F64) if x == 2.0));
        assert!(matches!(round_like(Num::i64(3)), Num::Int(3, _)));
    }

    #[test]
    fn unsorted_labels_have_no_next_index() {
        let labels = Column::i64s(vec![3, 1, 2]);
        let store = Arc::new(crate::values::Store::from_column(&labels, vec![3]));
        let coord = NumericCoord::from_labels(store, None).unwrap();
        let err = next_index(&coord, Next::Samples(vec![0]), false, false).unwrap_err();
        assert!(
            err.to_string()
                .contains("Coords must be sorted to use get_next_index")
        );
    }

    #[test]
    fn unlike_lengths_and_runs_differ() {
        let (a, b) = (Column::f64s(vec![0.0, 1.0]), Column::f64s(vec![0.0]));
        assert!(!values_equal(&a, &b) && values_equal(&a, &a));
        let g = grid(0, 1, 1, 0, 3);
        assert!(!same_run(
            &g.runs()[0],
            &Run::Blank(crate::coords::blank::Blank::new(vec![3], None, None))
        ));
    }

    #[test]
    fn equal_grids_are_equal_as_a_python_bool() {
        // approx_equal of two equal grids answers before all_close does
        let (a, b) = (grid(0, 3, 2, 1, 5), grid(0, 3, 2, 1, 5));
        assert_eq!(
            approx_equal(&Arc::new(a), &Arc::new(b)).unwrap(),
            (true, false)
        );
    }

    #[test]
    fn ints_and_instants_do_not_align() {
        // numpy finds no common dtype for int64 and datetime64 labels
        let ints = grid(0, 1, 1, 0, 10);
        let g = ExactGrid::new(0, 1, 1, 10, 0, 0).unwrap();
        let ns = Some(CoordDType::native(DType::ns(false)));
        let times = NumericCoord::new(vec![Run::Exact(g)], ns, None, None).unwrap();
        assert!(align(&ints, &times, None, None).is_err());
    }

    #[test]
    fn grid_overlap_matches_the_general_path() {
        let mut state = 7u64;
        let mut draw = |n: i128| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as i128) % n
        };
        let mut fast = 0;
        for _ in 0..2000 {
            let den = 1 + draw(4);
            let num = (1 + draw(4 * den)) * if draw(4) == 0 { -1 } else { 1 };
            let a = grid(draw(40) - 20, num, den, draw(den), 1 + draw(30) as i64);
            let b = grid(draw(40) - 20, num, den, draw(den), 1 + draw(30) as i64);
            let common = intersect(a.labels().unwrap(), b.labels().unwrap());
            let want = (
                select::order_values(&a, &common, None).unwrap(),
                select::order_values(&b, &common, None).unwrap(),
            );
            if let Some((p, q)) = grid_overlap(&a, &b) {
                fast += 1;
                assert_eq!((positions(p), positions(q)), want, "{a:?} {b:?}");
            }
        }
        assert!(fast > 200, "the fast path ran {fast} times");
    }
}
