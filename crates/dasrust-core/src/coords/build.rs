//! Building numeric coordinates: from range inputs, from labels (exact
//! inference, a declared step, or the released snap), from a shape alone,
//! and from runs.

use std::sync::Arc;

use num_traits::AsPrimitive;

use crate::coords::change;
use crate::coords::exact_grid::past_range;
use crate::coords::exact_grid::{ExactGrid, to_tick};
use crate::coords::float_grid::FloatGrid;
use crate::coords::lattice::overflow;
use crate::coords::numeric::{NumericCoord, strictly_monotonic};
use crate::coords::query::is_close;
use crate::coords::run::Run;
use crate::err;
use crate::error::{Category, Error, Kind, Result, Warning, warn};
use crate::values::calendar;
use crate::values::column::{Native, Values, each};
use crate::values::exact::py_round;
use crate::values::num::subtract;
use crate::values::tolerance::NS_PER_S;
use crate::values::tolerance::{GRID_RTOL, GRID_ULPS};
use crate::values::{
    Column, CoordDType, DType, FloatTy, Frac, IntTy, Num, NumError, NumTy, Store, TimeTy,
};

/// A step as get_coord takes it: a number, or an exact fraction, given as
/// a `Fraction` or as a `(numerator, denominator)` tuple (which a blank
/// keeps as the tuple it was).
#[derive(Clone, Copy, Debug)]
pub enum Step {
    Num(Num),
    Frac(Frac),
    Pair(i128, i128),
}

impl Step {
    pub fn num(self) -> Option<Num> {
        match self {
            Step::Num(n) => Some(n),
            _ => None,
        }
    }

    pub fn frac(self) -> Option<Frac> {
        match self {
            Step::Frac(f) => Some(f),
            Step::Pair(a, b) => Some(Frac::new(a, b)),
            Step::Num(_) => None,
        }
    }
}

/// A step that states something: a fraction, or a number that is not null.
fn stated(step: Option<Step>) -> Option<Step> {
    step.filter(|s| !matches!(s, Step::Num(n) if n.is_null()))
}

fn known(value: Option<Num>) -> Option<Num> {
    value.filter(|v| !v.is_null())
}

/// The inputs a range is resolved from (`_range_run`'s mapping).
#[derive(Clone, Debug, Default)]
pub struct Range {
    pub start: Option<Num>,
    pub stop: Option<Num>,
    pub step: Option<Step>,
    pub shape: Option<Vec<usize>>,
    /// `step_numerator`, `step_denominator`, `origin_offset`.
    pub terms: Option<(i128, i128, i128)>,
}

impl Range {
    pub fn new(
        start: Option<Num>,
        stop: Option<Num>,
        step: Option<Step>,
        shape: Option<Vec<usize>>,
    ) -> Range {
        Range {
            start,
            stop,
            step,
            shape,
            terms: None,
        }
    }

    fn length(&self) -> Option<usize> {
        self.shape.as_ref().and_then(|s| s.first().copied())
    }
}

/// The dtype of the exact grid these inputs describe, or None for a float
/// range (`_exact_dtype`).
fn exact_dtype(range: &Range) -> Result<Option<DType>> {
    let (start, stop) = (known(range.start), known(range.stop));
    let step = stated(range.step);
    // a NaT anchors as the time it is not
    let anchor = if start.is_none() {
        range.stop
    } else {
        range.start
    };
    let Some(anchor) = anchor else {
        return Ok(None);
    };
    let fraction = step.and_then(Step::frac);
    let ends: Vec<DType> = [start, stop].iter().flatten().map(|x| x.dtype()).collect();
    if anchor.is_time() {
        if fraction.is_some() {
            let Some(first) = ends.first() else {
                return Err(err!(Index, "list index out of range"));
            };
            return Ok(Some(DType::ns(!first.kind().eq(&'M'))));
        }
        let mut parts = ends.clone();
        if let Some(Step::Num(n)) = step {
            parts.push(n.dtype());
        }
        return Ok(match DType::promote_all(&parts) {
            Some(DType::Time(t)) if t.unit == crate::values::TimeUnit::Ns && t.mult == 1 => {
                Some(DType::Time(t))
            }
            _ => None,
        });
    }
    // numpy's durations are integers
    let integer = |x: Num| x.is_int() || x.is_timedelta();
    if !(anchor.is_int() && stop.is_none_or(integer)) {
        if fraction.is_some() {
            let msg = "A fraction step requires a datetime64, timedelta64, or integer coordinate, not {}.";
            return Err(err!(Coord, msg, anchor.dtype()));
        }
        return Ok(None);
    }
    let tick = match step {
        None => {
            // without a step the spacing comes from the span and count, and an
            // uneven division makes floats, as it always has
            let length = range.length().unwrap_or(0) as i128;
            if let (Some(a), Some(b), true) = (start, stop, length != 0)
                && (to_tick(b)? - to_tick(a)?).rem_euclid(length) != 0
            {
                return Ok(None);
            }
            Num::PyInt(1)
        }
        Some(Step::Frac(f)) => Num::PyInt(f.round()),
        Some(Step::Pair(a, b)) => Num::PyInt(Frac::new(a, b).round()),
        Some(Step::Num(n)) if integer(n) => n,
        Some(Step::Num(_)) => return Ok(None),
    };
    // labels keep the dtype of a numpy integer, which need not hold the step
    let tick = match (anchor, tick) {
        (Num::Int(..), Num::Int(_, kind)) => Num::Int(0, kind),
        (Num::Int(..), Num::PyInt(_)) => Num::PyInt(0),
        _ => tick,
    };
    Ok(Some((anchor + tick)?.dtype()))
}

/// The exact grid a set of range inputs describes (`_exact_run`).
fn exact_run(range: &Range, dtype: &DType) -> Result<ExactGrid> {
    let (start, stop) = (known(range.start), known(range.stop));
    let start_tick = start.map(to_tick).transpose()?;
    let stop_tick = stop.map(to_tick).transpose()?;
    let count = range.length().map(|x| x as i128);
    let mut phase = range.terms.map_or(0, |t| t.2);
    let (num, den) = match (
        stated(range.step)
            .and_then(|s| s.frac().map(Step::Frac))
            .or(stated(range.step)),
        range.terms,
    ) {
        (Some(Step::Frac(f)), _) => {
            let f = match dtype.is_time() {
                true => f
                    .checked_mul(Frac::int(NS_PER_S))
                    .ok_or_else(|| past_ticks(f, (start_tick, stop_tick), count, dtype))?,
                false => f,
            };
            (f.num, f.den)
        }
        (_, Some((num, den, _))) => (num, if den == 0 { 1 } else { den }),
        (Some(Step::Num(n)), None) => {
            phase = 0;
            (to_tick(n)?, 1)
        }
        (Some(Step::Pair(..)), None) => unreachable!("a pair is read as its fraction"),
        (None, None) => {
            phase = 0;
            let (Some(a), Some(b), Some(n)) = (start_tick, stop_tick, count) else {
                return Err(Error::assertion(""));
            };
            let f = Frac::new(b - a, n);
            (f.num, f.den)
        }
    };
    if den < 1 {
        return Err(Error::coord("step_denominator must be positive."));
    }
    // it has no opposite, which the arithmetic of steps takes
    if num == i128::MIN {
        let origin = start_tick.or(stop_tick).unwrap_or(0);
        let refused = past_range(count.unwrap_or(1), num, den, origin, &dtype.to_string());
        return Err(refused.validated());
    }
    if 0 < num.abs() && num.abs() < den {
        return Err(Error::coord(
            "A step smaller than one tick would repeat labels.",
        ));
    }
    if !(0 <= phase && phase < den) {
        return Err(err!(
            Coord,
            "origin_offset must satisfy 0 <= offset < {}, got {}.",
            den,
            phase
        ));
    }
    let count = match count {
        Some(n) => n,
        None => {
            let (Some(a), Some(b)) = (start_tick, stop_tick) else {
                return Err(Error::assertion("start or stop is present"));
            };
            if num == 0 || a == b {
                1
            } else {
                let span = b - a;
                if (span > 0) != (num > 0) {
                    return Err(Error::coord("Sign of step must match sign of stop - start"));
                }
                // rounded to a tenth of a sample as a float, so a stop a hair
                // past a sample does not add one
                let numer = span
                    .checked_mul(den)
                    .and_then(|x| x.checked_sub(phase))
                    .ok_or_else(overflow)?;
                let ratio = Frac::new(numer, num).to_f64();
                (py_round(ratio, 1).ceil() as i128).max(1)
            }
        }
    };
    let origin = match start_tick {
        Some(a) => a,
        None => {
            let b = stop_tick.expect("start or stop is present");
            let ends = (b.checked_mul(den))
                .and_then(|x| x.checked_sub(count.checked_mul(num)?))
                .ok_or_else(overflow)?;
            let (origin, rest) = crate::values::exact::divmod(ends, den);
            phase = rest;
            origin
        }
    };
    let length = i64::try_from(count).map_err(|_| {
        let g = crate::values::exact::gcd(num, den);
        past_range(count, num / g, den / g, origin, &dtype.to_string()).validated()
    })?;
    ExactGrid::new(origin, num, den, length, 0, phase)
}

/// The refusal of a grid of a fraction step in seconds whose nanosecond
/// step passes an i128, as dascore's validator refuses it: a count of
/// samples or a denominator its arithmetic cannot hold. A lone label, or a
/// grid built back from its stop, overflows here alone.
fn past_ticks(
    step: Frac,
    ends: (Option<i128>, Option<i128>),
    count: Option<i128>,
    dtype: &DType,
) -> Error {
    let ns = NS_PER_S;
    let g = crate::values::exact::gcd(step.den, ns);
    let (num, den) = (decimal_product(step.num, (ns / g) as u128), step.den / g);
    let count = match (ends, count) {
        (_, Some(n)) => n,
        ((Some(a), Some(b)), None) if b != a && (b > a) != (step.num > 0) => {
            return Error::coord("Sign of step must match sign of stop - start");
        }
        // the span in steps, as a float rounded to a tenth, as dascore counts it
        ((Some(a), Some(b)), None) => {
            let ticks = step.num as f64 * (ns / g) as f64;
            let ratio = (b - a) as f64 * den as f64 / ticks;
            (py_round(ratio, 1).ceil() as i128).max(1)
        }
        _ => return overflow(),
    };
    let held = count > 1 || count.checked_mul(den).is_none_or(|x| x >= 1 << 63);
    match ends.0 {
        Some(origin) if held => past_range(count, num, den, origin, &dtype.to_string()).validated(),
        _ => overflow(),
    }
}

/// `a * m` in decimal, past an i128 where it must be.
fn decimal_product(a: i128, m: u128) -> String {
    let mut digits: Vec<u8> = a.unsigned_abs().to_string().into_bytes();
    let mut carry = 0u128;
    for d in digits.iter_mut().rev() {
        let x = u128::from(*d - b'0') * m + carry;
        *d = b'0' + (x % 10) as u8;
        carry = x / 10;
    }
    let lead = if carry > 0 {
        carry.to_string()
    } else {
        String::new()
    };
    let sign = if a < 0 { "-" } else { "" };
    format!(
        "{sign}{lead}{}",
        String::from_utf8(digits).expect("ascii digits")
    )
}

/// Python's `int(x)` of a float.
fn float_int(x: f64) -> Result<i128> {
    if x.is_nan() {
        return Err(err!(Value, "cannot convert float NaN to integer"));
    }
    if x.is_infinite() {
        return Err(err!(Overflow, "cannot convert float infinity to integer"));
    }
    Ok(x.trunc() as i128)
}

/// `round(float(numerator / denominator), digits)` (`_round_ratio`).
fn round_ratio(numerator: Num, denominator: Num, digits: u32) -> Result<f64> {
    let ratio = (numerator / denominator)?;
    Ok(py_round(py_float(ratio)?, digits))
}

/// Python's `float(x)`: a time coarser than a nanosecond is a datetime
/// object to Python, which `float` refuses.
pub fn py_float(value: Num) -> Result<f64> {
    use crate::values::TimeUnit;
    if let Num::Time(_, t) = value
        && t.attos().is_none_or(|a| a > 1_000_000_000)
    {
        let kind = match (t.delta, t.unit) {
            (true, _) => "datetime.timedelta",
            (false, TimeUnit::Y | TimeUnit::M | TimeUnit::W | TimeUnit::D) => "datetime.date",
            _ => "datetime.datetime",
        };
        let msg = "float() argument must be a string or a real number, not '{}'";
        return Err(err!(Type, msg, kind));
    }
    Ok(value.as_f64())
}

/// A float (or coarse-time) range from a set of range inputs (`_float_run`).
fn float_run(range: &Range) -> Result<(FloatGrid, DType)> {
    let missing = || {
        Error::new(
            Kind::Type,
            "A float range needs two of start, stop and step.",
            vec![],
        )
    };
    // A null (NaN, NaT) is filled from the shape, as None is; with no
    // shape it stays, and the span it makes refuses to become a length.
    let (mut start, mut stop) = (range.start, range.stop);
    let mut step = range.step.and_then(Step::num);
    let null = |x: Option<Num>| known(x).is_none();
    let mut stated_len = None;
    if let Some(length) = range.length() {
        let n = Num::PyInt(length as i128);
        if null(start) || null(stop) || null(step) {
            stated_len = Some(length as i64);
        }
        if null(start) {
            start = Some((stop.ok_or_else(missing)? - (step.ok_or_else(missing)? * n)?)?);
        }
        if null(stop) {
            stop = Some((start.ok_or_else(missing)? + (step.ok_or_else(missing)? * n)?)?);
        }
        if null(step) {
            let (a, b) = (start.ok_or_else(missing)?, stop.ok_or_else(missing)?);
            let mut s = ((b - a)? / n)?;
            if let (Num::PyInt(_), Num::PyInt(_)) = (a, b) {
                let whole = s.as_f64().round_ties_even();
                if is_close(Num::PyFloat(whole), s) {
                    s = Num::PyInt(float_int(s.as_f64())?);
                }
            }
            step = Some(s);
        }
    }
    let (start, mut stop, step) = (
        start.ok_or_else(missing)?,
        stop.ok_or_else(missing)?,
        step.ok_or_else(missing)?,
    );
    let zero = if step.is_timedelta() {
        Num::ns(0, true)
    } else {
        Num::PyInt(0)
    };
    if !step.num_eq(zero) {
        let span = round_ratio((stop - start)?, step, 1)?;
        stop = (start + (step * Num::PyInt(float_int(span.ceil())?))?)?;
    }
    let equal = start.num_eq(stop);
    let mut length = if equal {
        1
    } else {
        // a count past an index is refused, as one is when built
        let count = float_int(round_ratio((stop - start)?, step, 0)?)?;
        i64::try_from(count)
            .map_err(|_| Error::overflow("cannot fit 'int' into an index-sized integer"))?
    };
    if let (Some(n), false) = (stated_len, equal) {
        length = n;
    }
    let diff = (stop - start)?;
    let same_sign = (step.gt(zero) == diff.gt(zero)) && (step.lt(zero) == diff.lt(zero));
    if !same_sign {
        return Err(Error::coord("Sign of step must match sign of stop - start"));
    }
    let dtype = (start + step)?.dtype();
    Ok((FloatGrid::plain(start, step, length)?, dtype))
}

/// The single run, and its dtype, a set of range inputs describes (`_range_run`).
pub fn range_run(range: &Range) -> Result<(Run, DType)> {
    // a step of years or months has no length in ticks, which numpy refuses
    if let Some(Step::Num(Num::Time(_, t))) = range.step
        && t.delta
        && calendar::months(t).is_some()
    {
        let b = TimeTy::ns(true);
        return Err(NumError::Nonlinear { a: t, b }.into());
    }
    match exact_dtype(range)? {
        Some(dtype) => Ok((Run::Exact(exact_run(range, &dtype)?), dtype)),
        None => {
            let (grid, dtype) = float_run(range)?;
            Ok((Run::Float(grid), dtype))
        }
    }
}

/// The evenly sampled coordinate a set of range inputs describes (`_range_coord`).
pub fn range_coord(
    range: &Range,
    units: Option<Arc<str>>,
    dtype: Option<CoordDType>,
) -> Result<NumericCoord> {
    let (run, inferred) = range_run(range)?;
    NumericCoord::validated(
        vec![run],
        Some(dtype.unwrap_or(CoordDType::native(inferred))),
        units,
        None,
    )
}

/// `count` samples from `start` by `step`: `get_coord(start=, step=,
/// shape=(count,))`, as readers build their evenly sampled coordinates.
pub fn sampled(
    start: Num,
    step: Step,
    count: usize,
    units: Option<Arc<str>>,
) -> Result<crate::coords::Coord> {
    let range = Range::new(Some(start), None, Some(step), None);
    from_shape(vec![count], range, units, None).map(Into::into)
}

/// 1-D numeric labels read exactly: `get_coord(data=values, units=units,
/// snap=False)`, as readers build their stored coordinates.
pub fn labelled(
    values: &Column,
    units: Option<Arc<str>>,
    limit: usize,
) -> Result<crate::coords::Coord> {
    let store = Arc::new(Store::from_column(values, vec![values.len()]));
    from_data(store, None, Snap::Exact, units, None, limit).map(Into::into)
}

/// A coordinate from a shape and what else is stated, as `get_coord`
/// reads it with no data: a range where a 1-D shape and two of start,
/// stop and step state one, else a blank.
pub fn from_shape(
    shape: Vec<usize>,
    range: Range,
    units: Option<Arc<str>>,
    dtype: Option<CoordDType>,
) -> Result<NumericCoord> {
    let count = [
        known(range.start).is_some(),
        known(range.stop).is_some(),
        stated(range.step).is_some(),
    ];
    let blank = |r: &Range| {
        NumericCoord::blank(
            shape.clone(),
            r.start,
            r.stop,
            r.step,
            units.clone(),
            dtype.clone(),
        )
    };
    if shape.len() != 1 || shape[0] == 0 || count.iter().filter(|x| **x).count() < 2 {
        return blank(&range);
    }
    let spec = Range {
        shape: Some(shape.clone()),
        ..range.clone()
    };
    match range_coord(&spec, units.clone(), None) {
        Ok(out) => Ok(out),
        // a float range that cannot be built is still a blank, as it always
        // was; an exact grid raises only for what is wrong
        Err(e) if e.kind == Kind::Coord => {
            if exact_dtype(&spec)?.is_some() {
                Err(e)
            } else {
                blank(&range)
            }
        }
        Err(e) => Err(e),
    }
}

/// The range a spec states on an exact grid's terms (`_grid_coord`): its
/// first label as `start`; a coarse time unit floors that label below the
/// grid's nanosecond origin, so the offset's whole ticks move to it.
pub fn grid_coord(
    mut range: Range,
    units: Option<Arc<str>>,
    dtype: Option<CoordDType>,
) -> Result<NumericCoord> {
    if let Some(shape) = &range.shape
        && (shape.len() != 1 || shape[0] == 0)
    {
        // no range holds it: a blank
        let shape = shape.clone();
        let spec = Range {
            terms: None,
            ..range
        };
        return from_shape(shape, spec, units, None);
    }
    let (num, den, mut offset) = range.terms.expect("a grid coord states its terms");
    if let Some(d) = &dtype
        && d.dtype.is_time()
        && d.dtype.tick_scale() != Some(1)
    {
        let (whole, rest) = crate::values::exact::divmod(offset, den);
        offset = rest;
        let start = range
            .start
            .ok_or_else(|| Error::assertion("a grid coord states its start"))?;
        let ns = start.cast(NumTy::Time(TimeTy::ns(start.is_timedelta())));
        range.start = Some((ns + Num::ns(whole as i64, true))?);
    }
    range.terms = Some((num, den, offset));
    range_coord(&range, units, dtype)
}

/// The coordinate of these runs (`get_coord(runs=...)`): a blank stating
/// a whole range of its own length is that range.
pub fn from_runs(
    runs: Vec<Run>,
    dtype: Option<CoordDType>,
    units: Option<Arc<str>>,
    step: Option<Step>,
) -> Result<NumericCoord> {
    let out =
        NumericCoord::validated(runs, dtype, units, step.and_then(Step::num))?.stating(step)?;
    let Some(blank) = out.blank_run() else {
        return Ok(out);
    };
    let (Some(start), Some(stop), Some(step), None) =
        (blank.start, blank.stop, out.step, out.fraction_step)
    else {
        return Ok(out);
    };
    // an exact range trusts the shape, so it must also end at the stop
    let range = Range::new(Some(start), Some(stop), Some(Step::Num(step)), None);
    let full = from_shape(
        out.shape.clone(),
        range,
        out.units.clone(),
        Some(out.dtype.clone()),
    )?;
    let end = match full.grid() {
        Some(grid) if full.shape == out.shape => Some(
            grid.grid_labels(&[full.len()? as i64], full.num_dtype())?
                .get(0),
        ),
        _ => None,
    };
    Ok(match end {
        Some(end) if same_step(end, stop) => full,
        _ => out,
    })
}

/// Whether two values agree: exactly for ticks, within a float's rounding.
fn same_step(step: Num, other: Num) -> bool {
    if step.is_float() && !other.is_null() {
        let (a, b) = (step.as_f64(), other.cast(NumTy::PyFloat).as_f64());
        return (a - b).abs() <= GRID_RTOL * a.abs().max(b.abs());
    }
    step.num_eq(other)
}

/// How get_coord reads a data array (its own path decides 0-d, text and
/// empty data before this).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Snap {
    /// None or False: labels read exactly.
    Exact,
    /// True: the 0.1% snap dascore 0.1.24 applied by default.
    Released,
}

/// The coordinate a numeric array states (`get_coord(data=...)`, after its
/// Python-side dispatch).
pub fn from_data(
    store: Arc<Store>,
    step: Option<Step>,
    snap: Snap,
    units: Option<Arc<str>>,
    dtype: Option<CoordDType>,
    limit: usize,
) -> Result<Arc<NumericCoord>> {
    let size = store.size();
    if size == 0 {
        let dtype = dtype.unwrap_or(CoordDType {
            dtype: store.dtype.clone(),
            big_endian: store.big_endian,
        });
        return NumericCoord::blank(store.shape.clone(), None, None, step, units, Some(dtype))
            .map(Arc::new);
    }
    let values = store.column();
    if size == 1 {
        // a lone sample with a step is the first sample of a grid
        if let (Some(step), Some(values)) = (stated(step), values) {
            let range = Range::new(Some(values.get(0)), None, Some(step), Some(vec![1]));
            return range_coord(&range, units, None).map(Arc::new);
        }
        return NumericCoord::from_labels(store, units).map(Arc::new);
    }
    let Some(values) = values.filter(|_| store.dtype.num_ty().is_some()) else {
        if store.dtype.kind() == 'V' {
            return Err(void_refused(stated(step).is_some()));
        }
        return NumericCoord::from_labels(store, units).map(Arc::new);
    };
    if let Some(step) = stated(step) {
        return exact_coord(&store, values, Some(step), units, limit).map(Arc::new);
    }
    let one_d = store.ndim() == 1;
    let monotonic = if snap == Snap::Released {
        if let Some(out) = released_snap(&store, values, units.clone(), limit)? {
            return Ok(out);
        }
        one_d && strictly_monotonic(values)
    } else {
        one_d && strictly_monotonic(values)
    };
    let null = nulls(values);
    if monotonic && one_d && !null.iter().any(|x| *x) {
        return exact_coord(&store, values, None, units, limit).map(Arc::new);
    }
    if !monotonic && null.iter().all(|x| *x) {
        // the values say nothing, but their type still does
        let dtype = dtype.or_else(|| {
            matches!(store.dtype.kind(), 'f' | 'm' | 'M').then(|| CoordDType {
                dtype: store.dtype.clone(),
                big_endian: store.big_endian,
            })
        });
        return NumericCoord::blank(store.shape.clone(), None, None, None, units, dtype)
            .map(Arc::new);
    }
    NumericCoord::from_labels(store, units).map(Arc::new)
}

/// dascore's refusal of several void labels: its declared step's check, or
/// the null check numpy cannot run on them.
fn void_refused(stepped: bool) -> Error {
    if stepped {
        return Error::coord("A declared step needs one-dimensional, monotonic values.");
    }
    let msg = "ufunc 'isnan' not supported for the input types, and the inputs could not be \
               safely coerced to any supported types according to the casting rule ''safe''";
    Error::text(Kind::Type, msg)
}

/// Which labels are null: NaN, or NaT for times (`np.isnat`, in any byte
/// order).
/// Whether labels hold no values: none at all, or every one null, so a
/// dtype given for them is the coordinate's.
pub fn valueless(store: &Store) -> bool {
    store.size() == 0 || store.column().is_some_and(|c| nulls(c).iter().all(|x| *x))
}

fn nulls(values: &Column) -> Vec<bool> {
    match values {
        Column::F64(v) => v.iter().map(f64::is_nan).collect(),
        Column::F32(v) => v.iter().map(f32::is_nan).collect(),
        Column::Time(v, _) => v.iter().map(|x| x == crate::values::NAT).collect(),
        other => vec![false; other.len()],
    }
}

/// The coordinate holding these labels, on a declared step's grids if any
/// (`_exact_coord`).
fn exact_coord(
    store: &Arc<Store>,
    values: &Column,
    step: Option<Step>,
    units: Option<Arc<str>>,
    limit: usize,
) -> Result<NumericCoord> {
    let dtype = CoordDType {
        dtype: store.dtype.clone(),
        big_endian: store.big_endian,
    };
    let (runs, dtype) = match step {
        Some(step) => {
            let step = declared_step(step, &store.dtype)?;
            if store.ndim() != 1 || !strictly_monotonic(values) {
                return Err(Error::coord(
                    "A declared step needs one-dimensional, monotonic values.",
                ));
            }
            step_runs(store, values, step, dtype, limit)?
        }
        None => (labels_to_runs(store, values)?, dtype),
    };
    NumericCoord::validated(runs, Some(dtype), units, None)
}

/// A step declared on stored labels, as the scalar they are measured in
/// (`_declared_step`).
fn declared_step(step: Step, dtype: &DType) -> Result<Num> {
    let step = match step {
        Step::Frac(_) | Step::Pair(..) => {
            let f = step.frac().expect("a fraction step");
            if !f.is_int() {
                let msg = "A fractional step ({}) cannot be declared on stored labels; build the range with start, step, and shape instead.";
                return Err(err!(Coord, msg, frac_text(f)));
            }
            if dtype.is_time() {
                Num::ns((f.num * NS_PER_S) as i64, true)
            } else {
                Num::PyInt(f.num)
            }
        }
        Step::Num(n) => n,
    };
    let magnitude = step.abs();
    let finite = match magnitude {
        Num::Time(t, _) => t != crate::values::NAT,
        other => other.as_f64().is_finite(),
    };
    if !magnitude.truthy() || !finite {
        return Err(err!(
            Coord,
            "A declared step must be a finite non-zero spacing, got {}.",
            step
        ));
    }
    Ok(step)
}

/// A fraction as Python prints one.
pub fn frac_text(f: Frac) -> String {
    if f.den == 1 {
        f.num.to_string()
    } else {
        format!("{}/{}", f.num, f.den)
    }
}

/// Neighbour spacings (`_diffs`): signed even for unsigned labels (cast to
/// int64 as numpy casts), in the labels' type, overflow refused.
pub fn diffs(values: &Column) -> Result<Column> {
    fn signed<T: Native + Into<i64>>(v: &Values<T>) -> Column {
        Column::i64s(v.pairs().map(|(a, b)| b.into() - a.into()).collect())
    }
    fn checked<T: Native>(
        v: &Values<T>,
        checked: fn(T, T) -> Option<T>,
        ty: IntTy,
    ) -> Result<Values<T>> {
        let ty = NumTy::Int(ty);
        let out = v.pairs().map(|(a, b)| subtract((b, a), checked, ty));
        Ok(Values::owned(
            out.collect::<std::result::Result<_, NumError>>()?,
        ))
    }
    let float = |v: &Values<f64>| Values::owned(v.pairs().map(|(a, b)| b - a).collect());
    Ok(match values {
        Column::Bool(v) | Column::U8(v) => signed(v),
        Column::U16(v) => signed(v),
        Column::U32(v) => signed(v),
        Column::U64(v) => {
            let cast = v.pairs().map(|(a, b)| (a as i64, b as i64));
            let ty = NumTy::Int(IntTy::I64);
            let out = cast.map(|(a, b)| subtract((b, a), i64::checked_sub, ty));
            Column::i64s(out.collect::<std::result::Result<_, NumError>>()?)
        }
        Column::I8(v) => Column::I8(checked(v, i8::checked_sub, IntTy::I8)?),
        Column::I16(v) => Column::I16(checked(v, i16::checked_sub, IntTy::I16)?),
        Column::I32(v) => Column::I32(checked(v, i32::checked_sub, IntTy::I32)?),
        Column::I64(v) => Column::I64(checked(v, i64::checked_sub, IntTy::I64)?),
        Column::F32(v) => Column::F32(Values::owned(v.pairs().map(|(a, b)| b - a).collect())),
        Column::F64(v) => Column::F64(float(v)),
        Column::Time(v, t) => {
            let (nat, ty) = (crate::values::NAT, NumTy::Time(t.with_delta(true)));
            let out = v.pairs().map(|(a, b)| match a == nat || b == nat {
                true => Ok(nat),
                false => subtract((b, a), i64::checked_sub, ty),
            });
            Column::times(
                out.collect::<std::result::Result<_, NumError>>()?,
                t.with_delta(true),
            )
        }
    })
}

/// Whether labels start past the int64 a grid of labels starts within.
pub fn past_grids(values: &Column) -> bool {
    matches!(values.get(0), Num::Int(x, _) if x > i64::MAX.into())
}

/// Labels as one grid restating them (floats within the allowance), or
/// stored (`_labels_to_runs`).
fn labels_to_runs(store: &Arc<Store>, values: &Column) -> Result<Vec<Run>> {
    let stored = || {
        vec![Run::Labels(crate::coords::window::Window::whole(
            store.clone(),
        ))]
    };
    let dtype = &store.dtype;
    if !matches!(dtype.kind(), 'i' | 'u' | 'f' | 'm' | 'M') || past_grids(values) {
        return Ok(stored());
    }
    if let Some(grid) = fractional_grid(values) {
        let grid = Run::Exact(grid);
        if grid_holds(&grid, values, dtype) {
            return Ok(vec![grid]);
        }
    }
    let n = values.len();
    let mut steps = vec![diffs(&values.window(0, 1, 2))?.get(0)];
    if dtype.is_float() {
        steps.push(((values.get(n - 1) - values.get(0))? / Num::PyInt(n as i128 - 1))?);
    }
    let mut grids = vec![];
    for spacing in steps {
        let range = Range::new(
            Some(values.get(0)),
            None,
            Some(Step::Num(spacing)),
            Some(vec![n]),
        );
        if let Ok((grid, _)) = range_run(&range) {
            grids.push(grid);
        }
    }
    // a grid holding the labels exactly first, else the one spanning them
    // if it holds them within float exactness; each grid's labels are
    // computed once
    let mut last = None;
    for grid in grids {
        if !dtype.is_float() {
            if grid_holds(&grid, values, dtype) {
                return Ok(vec![grid]);
            }
            continue;
        }
        let labels = grid_labels(&grid, n, dtype);
        if holds(&grid, labels.as_ref(), values, dtype) {
            return Ok(vec![grid]);
        }
        last = Some((grid, labels));
    }
    if let Some((grid, labels)) = last
        && within_allowance(&grid, labels.as_ref(), values, dtype)?
    {
        return Ok(vec![grid]);
    }
    Ok(stored())
}

/// Labels placed on a declared step's grid (`_step_runs`): a grid per
/// stretch of consecutive positions where grids restate every stretch,
/// else one stored run with no step.
fn step_runs(
    store: &Arc<Store>,
    values: &Column,
    step: Num,
    dtype: CoordDType,
    limit: usize,
) -> Result<(Vec<Run>, CoordDType)> {
    let stored = || {
        (
            vec![Run::Labels(crate::coords::window::Window::whole(
                store.clone(),
            ))],
            dtype.clone(),
        )
    };
    let n = values.len();
    // np.abs(np.asarray(step)): a Python number takes numpy's default type
    let magnitude = step.cast(step.dtype().num_ty().unwrap_or(NumTy::F64)).abs();
    let signed = if values.get(n - 1).gt(values.get(0)) {
        magnitude
    } else {
        -magnitude
    };
    let deltas = diffs(values)?;
    let counts = on_grid(&deltas, signed)?;
    let fractional = matches!(store.dtype.kind(), 'i' | 'u') && magnitude.as_f64().fract() != 0.0;
    let (Some(counts), false) = (counts, fractional) else {
        return Ok(stored());
    };
    let splits: Vec<usize> = (0..counts.len())
        .filter(|i| counts[*i] != 1)
        .map(|i| i + 1)
        .collect();
    if too_many_segments(splits.len() + 1, limit) {
        return Ok(stored());
    }
    let mut runs = vec![];
    let mut dtypes = vec![store.dtype.clone()];
    let bounds: Vec<usize> = std::iter::once(0)
        .chain(splits)
        .chain(std::iter::once(n))
        .collect();
    for pair in bounds.windows(2) {
        let block = values.window(pair[0], 1, pair[1] - pair[0]);
        let range = Range::new(
            Some(block.get(0)),
            None,
            Some(Step::Num(signed)),
            Some(vec![block.len()]),
        );
        let (grid, grid_dtype) = range_run(&range)?;
        if !restated(&grid, &block, &grid_dtype)? {
            return Ok(stored());
        }
        runs.push(grid);
        dtypes.push(grid_dtype);
    }
    let promoted = DType::promote_all(&dtypes).ok_or_else(|| Error::coord("No common dtype."))?;
    Ok((runs, CoordDType::native(promoted)))
}

/// The nearest whole number of steps in each spacing, or None where one
/// is under one step or misses a whole number by half a step (`_on_grid`).
fn on_grid(deltas: &Column, step: Num) -> Result<Option<Vec<i64>>> {
    let (deltas, step) = match deltas {
        Column::Time(v, t) => {
            let ns: Vec<Num> = v
                .iter()
                .map(|x| {
                    Num::Time(x, *t)
                        .cast(NumTy::Time(TimeTy::ns(true)))
                        .cast(NumTy::I64)
                })
                .collect();
            (ns, Num::PyInt(to_tick(step)?))
        }
        other => (other.nums().collect(), step),
    };
    let mut counts = Vec::with_capacity(deltas.len());
    for d in deltas {
        let count = crate::coords::query::round_like((d / step)?);
        let off = (d - (count * step)?)?;
        let doubled = (Num::PyInt(2) * off.abs())?;
        if count.lt(Num::PyInt(1)) || doubled.ge(step.abs()) || count.is_null() {
            return Ok(None);
        }
        counts.push(count.cast(NumTy::I64).int_value().unwrap_or(0) as i64);
    }
    Ok(Some(counts))
}

/// Whether `count` segments pass `max_index_runs`, warning if so.
pub fn too_many_segments(count: usize, limit: usize) -> bool {
    if count <= limit {
        return false;
    }
    let msg = "These labels would make {} segments, more than dascore.config.max_index_runs ({}), so they are kept as one list with no step: fill_gaps, split_gaps, get_gaps and the refusal of several segments no longer see those gaps. Raise dascore.config.max_index_runs to keep them as segments.";
    let args = vec![count.into(), limit.into()];
    warn(Warning {
        category: Category::DasCore,
        template: msg.into(),
        args,
    });
    true
}

/// Whether a grid restates these labels exactly (`_grid_holds`): the first
/// ones tell where an uneven clock leaves it.
pub fn grid_holds(grid: &Run, values: &Column, dtype: &DType) -> bool {
    let n = values.len();
    let first = n.min(4096);
    grid.len() == n
        && [(0, first), (first, n)].iter().all(|&(from, to)| {
            let at: Vec<i64> = (from as i64..to as i64).collect();
            let labels = grid.grid_labels(&at, dtype).ok();
            holds(
                grid,
                labels.as_ref(),
                &values.window(from, 1, to - from),
                dtype,
            )
        })
}

/// A grid's labels, where it has `count` of them and can compute them.
fn grid_labels(grid: &Run, count: usize, dtype: &DType) -> Option<Column> {
    if grid.len() != count {
        return None;
    }
    let indices: Vec<i64> = (0..count as i64).collect();
    grid.grid_labels(&indices, dtype).ok()
}

/// `grid_holds`, given the grid's labels.
fn holds(grid: &Run, labels: Option<&Column>, values: &Column, dtype: &DType) -> bool {
    let Some(labels) = labels else {
        return false;
    };
    if let Run::Exact(g) = grid
        && g.check(dtype).is_err()
    {
        return false;
    }
    labels.array_equal(values, false)
}

/// Whether a grid holds these labels, float ones within twice the
/// allowance (`_restated`).
fn restated(grid: &Run, values: &Column, dtype: &DType) -> Result<bool> {
    let labels = grid_labels(grid, values.len(), dtype);
    if holds(grid, labels.as_ref(), values, dtype) {
        return Ok(true);
    }
    within_allowance(grid, labels.as_ref(), values, dtype)
}

/// Whether a grid's labels hold floats within twice the float allowance.
fn within_allowance(
    grid: &Run,
    labels: Option<&Column>,
    values: &Column,
    dtype: &DType,
) -> Result<bool> {
    if !values.dtype().is_float() || grid.len() != values.len() {
        return Ok(false);
    }
    let labels = match labels {
        Some(l) => l.clone(),
        None => {
            let indices: Vec<i64> = (0..values.len() as i64).collect();
            grid.grid_labels(&indices, dtype)?
        }
    };
    let allowance = float_allowance(values, grid.grid_step(dtype)?.as_f64(), None);
    let worst = max_abs_diff(&labels, values);
    Ok(worst <= 2.0 * allowance)
}

/// The largest |a - b|, in the type numpy subtracts them in; NaN if any is.
fn max_abs_diff(a: &Column, b: &Column) -> f64 {
    let both32 = matches!((a, b), (Column::F32(_), Column::F32(_)));
    let mut worst = f64::NEG_INFINITY;
    for (&x, &y) in a.f64_values().iter().zip(b.f64_values().iter()) {
        let d = if both32 {
            ((x as f32) - (y as f32)).abs() as f64
        } else {
            (x - y).abs()
        };
        if d.is_nan() {
            return f64::NAN;
        }
        worst = worst.max(d);
    }
    worst
}

/// How far a float label may sit from its grid position and be on it
/// (`_float_allowance`), in units of `dtype` or of the dtype the labels
/// were stored in (float64 holding float32 values counts as float32).
pub fn float_allowance(values: &Column, step: f64, dtype: Option<FloatTy>) -> f64 {
    let dtype = dtype.unwrap_or_else(|| match values {
        Column::F64(v) if v.iter().all(|x| (x as f32) as f64 == x) => FloatTy::F32,
        Column::F32(_) => FloatTy::F32,
        _ => FloatTy::F64,
    });
    let largest = values
        .f64_values()
        .iter()
        .map(|x| x.abs())
        .fold(f64::NEG_INFINITY, f64::max);
    allowance(largest, step, dtype)
}

/// The float allowance of labels no larger than `largest`, in units of `width`.
pub fn allowance(largest: f64, step: f64, width: FloatTy) -> f64 {
    (GRID_RTOL * step.abs()).max(GRID_ULPS * spacing(largest, width))
}

/// `np.spacing(x)` in a float width, for `x >= 0`.
pub fn spacing(x: f64, width: FloatTy) -> f64 {
    match width {
        FloatTy::F64 if x.is_finite() => x.next_up() - x,
        FloatTy::F32 if (x as f32).is_finite() => ((x as f32).next_up() - x as f32) as f64,
        _ => f64::NAN,
    }
}

/// The simplest fractional-step grid whose labels are these exactly, if
/// any (`_fractional_grid`): searched in the labels' own tick unit, at
/// least 100 ticks a step.
fn fractional_grid(values: &Column) -> Option<ExactGrid> {
    let count = values.len();
    let scale = values.dtype().tick_scale()? as i128;
    let tick = |x: Num| x.cast(NumTy::I64).int_value().unwrap_or(0);
    let first = tick(values.get(0));
    let span = tick(values.get(count - 1)) - first;
    let steps = count as i128 - 1;
    if span % steps == 0 || first.abs() + span.abs() >= 1 << 63 {
        return None; // a span the count divides admits only a whole-tick grid
    }
    if Frac::new(span, steps).abs() < Frac::int(100) {
        return None;
    }
    // Over the whole length a step moves the last label by at most a tick, and
    // holds each label within one: none is two ticks off the straight line.
    let mut ticks = vec![];
    for (k, x) in values.nums().enumerate() {
        let t = tick(x) - first;
        if (t * steps - k as i128 * span).abs() >= 2 * steps {
            return None;
        }
        ticks.push(t);
    }
    let (mut low, mut high) = (Frac::new(span - 1, steps), Frac::new(span + 1, steps));
    // A step q holds every label t_k when max(t_k - kq) - min(t_k - kq) < 1;
    // the label pair the simplest q breaks most moves a bound past it.
    for _ in 0..256 {
        if low >= high {
            break;
        }
        let step = crate::values::exact::simplest_between(low, high)?;
        let (num, den) = (step.num, step.den);
        if den.checked_mul(span.abs() + 1)? >= 1 << 62 {
            return None;
        }
        let (mut top, mut bottom) = (0usize, 0usize);
        let (mut most, mut least) = (i128::MIN, i128::MAX);
        for (k, t) in ticks.iter().enumerate() {
            let offset = t * den - k as i128 * num;
            if offset > most {
                (most, top) = (offset, k);
            }
            if offset < least {
                (least, bottom) = (offset, k);
            }
        }
        if most - least < den {
            let grid = ExactGrid::new(
                first * scale,
                num * scale,
                den,
                count as i64,
                0,
                most * scale,
            )
            .ok()?;
            return grid.check(&values.dtype()).is_ok().then_some(grid);
        }
        let bound = Frac::new(ticks[top] - ticks[bottom] - 1, top as i128 - bottom as i128);
        if top > bottom {
            low = bound;
        } else {
            high = bound;
        }
    }
    None
}

/// The released snap of strictly monotonic labels within 0.1% of one
/// spacing (`snap=True`), or None where it does not apply.
fn released_snap(
    store: &Arc<Store>,
    values: &Column,
    units: Option<Arc<str>>,
    limit: usize,
) -> Result<Option<Arc<NumericCoord>>> {
    let Some((start, stop, step, uniform)) = start_stop_step(store, values)? else {
        return Ok(None);
    };
    // labels flooring a fractional-step grid keep it
    if let Some(grid) = fractional_grid(values) {
        let dtype = CoordDType {
            dtype: store.dtype.clone(),
            big_endian: store.big_endian,
        };
        let out = NumericCoord::new(vec![Run::Exact(grid)], Some(dtype), units, None)?;
        return Ok(Some(Arc::new(out)));
    }
    let range = Range::new(Some(start), Some(stop), Some(Step::Num(step)), None);
    let out = Arc::new(range_coord(&range, units.clone(), None)?);
    let out = change::change_length(&out, values.len() as i128)?;
    if uniform {
        return Ok(Some(out));
    }
    released_or_exact(out, store, values, units, limit).map(Some)
}

/// `_maybe_get_start_stop_step`: the snapped range's start, stop and step,
/// and whether the labels were uniform; None if they are not near-even.
fn start_stop_step(store: &Arc<Store>, values: &Column) -> Result<Option<(Num, Num, Num, bool)>> {
    if store.ndim() > 1 || !strictly_monotonic(values) {
        return Ok(None);
    }
    if let Column::Bool(_) = values {
        return Ok(None);
    }
    let n = values.len();
    let sorted = diffs(values)?.sorted();
    let uniform = sorted.get(0).num_eq(sorted.get(n - 2));
    if !(uniform || diffs_close_enough(&sorted)) {
        return Ok(None);
    }
    let first = values.get(0);
    let step = sorted.get((n - 1) / 2);
    let last = if first.is_time() || first.is_int() {
        (first + (Num::PyInt(n as i128 - 1) * step)?)?
    } else {
        values.get(n - 1)
    };
    Ok(Some((first, (last + step)?, step, uniform)))
}

/// `all_diffs_close_enough`: every distinct spacing (of sorted ones) within
/// 0.1% of their median.
fn diffs_close_enough(sorted: &Column) -> bool {
    fn distinct<T: Native + AsPrimitive<f64>>(v: &Values<T>, null: fn(T) -> bool) -> Vec<f64> {
        let mut out = vec![];
        let mut last = None;
        for x in v.iter().filter(|x| !null(*x)) {
            if last != Some(x) {
                out.push(x.as_());
                last = Some(x);
            }
        }
        out
    }
    let floats = match sorted {
        Column::Time(v, _) => distinct(v, |x| x == crate::values::NAT),
        other => each!(other, v => distinct(v, |x| AsPrimitive::<f64>::as_(x).is_nan())),
    };
    let Some(med) = median_sorted(&floats) else {
        return false;
    };
    floats
        .iter()
        .all(|d| (d - med).abs() <= 1e-8 + 0.001 * med.abs())
}

/// `np.median` of sorted floats; None for none.
fn median_sorted(v: &[f64]) -> Option<f64> {
    let n = v.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => Some(v[n / 2]),
        _ => Some((v[n / 2 - 1] + v[n / 2]) / 2.0),
    }
}

/// `np.median` of floats.
pub fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    median_sorted(&v).unwrap_or(f64::NAN)
}

/// The released snap, or the exact coordinate where the snap's median
/// step would relabel samples (`_released_or_exact`).
fn released_or_exact(
    snapped: Arc<NumericCoord>,
    store: &Arc<Store>,
    values: &Column,
    units: Option<Arc<str>>,
    limit: usize,
) -> Result<Arc<NumericCoord>> {
    if store.dtype.is_float() {
        let moved = max_abs_diff(snapped.labels()?, values);
        let step = snapped.step.map_or(f64::NAN, Num::as_f64);
        if moved <= float_allowance(values, step, None) {
            return Ok(snapped);
        }
    }
    let exact = Arc::new(exact_coord(store, values, None, units, limit)?);
    if exact.evenly_sampled() {
        return Ok(exact);
    }
    if change::shift(&snapped, values, &store.shape, None)? >= 0.5 {
        let spread = change::spread(&exact)?;
        return Ok(
            if change::shift(&spread, values, &store.shape, None)? < 0.5 {
                spread
            } else {
                exact
            },
        );
    }
    Ok(snapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_past_an_i128_are_written_as_python_writes_them() {
        // 2**120 * 10**9, its negative, and (2**127 - 1) * 999999999
        let big = 1i128 << 120;
        let ten = "1329227995784915872903807060280344576000000000";
        assert_eq!(decimal_product(big, 1_000_000_000), ten);
        assert_eq!(decimal_product(-big, 1_000_000_000), format!("-{ten}"));
        assert_eq!(
            decimal_product(i128::MAX, 999_999_999),
            "170141183290328048271218071984196802011115894273"
        );
        assert_eq!(decimal_product(7, 3), "21");
    }

    #[test]
    fn a_step_of_the_least_i128_is_refused() {
        let made = |step, stop, shape: Option<usize>| {
            let start = Some(Num::Int(1, IntTy::I8));
            let shape = shape.map(|n| vec![n]);
            exact_run(&Range::new(start, stop, Some(step), shape), &DType::I64)
        };
        let least = || Step::Num(Num::PyInt(i128::MIN));
        let stop = || Some(Num::PyInt(0));
        let next = Step::Num(Num::PyInt(i128::MIN + 1));
        assert!(made(next, None, Some(1)).is_ok());
        assert!(made(least(), None, Some(1)).is_err());
        assert!(made(least(), None, Some(2)).is_err());
        assert!(made(least(), stop(), None).is_err());
    }
    use crate::values::exact::floor_div;

    fn store(column: Column) -> Arc<Store> {
        let n = column.len();
        Arc::new(Store::from_column(&column, vec![n]))
    }

    fn ints(values: &[i64]) -> Column {
        Column::i64s(values.to_vec())
    }

    /// The simplest step whose floors hold every label, by brute force
    /// over small denominators.
    fn brute(labels: &[i64]) -> Option<Frac> {
        let n = labels.len() as i128;
        let span = (labels[labels.len() - 1] - labels[0]) as i128;
        for den in 1..=64 {
            for num in (span * den - den)..=(span * den + den) {
                if num % (n - 1) != 0 {
                    continue;
                }
                let step = Frac::new(num / (n - 1), den);
                let holds = (0..64 * den).any(|phase| {
                    labels.iter().enumerate().all(|(k, t)| {
                        let ideal = phase + k as i128 * step.num * (den / step.den);
                        (labels[0] as i128) + floor_div(ideal, den) == *t as i128
                    })
                });
                if holds && step.abs() >= Frac::int(100) {
                    return Some(step);
                }
            }
        }
        None
    }

    #[test]
    fn fractional_grid_matches_brute_force() {
        for (num, den, n) in [
            (1_000_000_000i128, 1024i128, 9usize),
            (700, 3, 8),
            (1000, 7, 12),
            (-1500, 7, 6),
        ] {
            let labels: Vec<i64> = (0..n as i128)
                .map(|k| floor_div(k * num, den) as i64)
                .collect();
            let found = fractional_grid(&ints(&labels)).expect("a grid");
            let want = brute(&labels).expect("brute force finds one");
            assert_eq!(found.step_ticks(), want, "{num}/{den}");
            for (k, t) in labels.iter().enumerate() {
                assert_eq!(found.tick(k as i128), *t as i128);
            }
        }
        // a whole-tick span is never fractional, nor a step under 100 ticks
        assert!(fractional_grid(&ints(&[0, 100, 200])).is_none());
        assert!(fractional_grid(&ints(&[0, 3, 7, 10])).is_none());
    }

    #[test]
    fn a_moved_label_leaves_the_grid_brute_force_finds() {
        for by in -3..=3 {
            for at in [1, 3, 6] {
                let mut labels: Vec<i64> = (0..8).map(|k| k * 700 / 3).collect();
                labels[at] += by;
                let found = fractional_grid(&ints(&labels)).map(|g| g.step_ticks());
                assert_eq!(found, brute(&labels), "label {at} moved by {by}");
            }
        }
    }

    #[test]
    fn labels_that_leave_and_meet_a_grid_stay_as_they_are() {
        // off the first step's grid at the end, or between the ends alone
        for labels in [&[0, 10, 20, 31][..], &[0, 10, 21, 30], &[0, -10, -19, -30]] {
            let labels = ints(labels);
            let out = exact_coord(&store(labels.clone()), &labels, None, None, 256).unwrap();
            assert!(matches!(out.runs(), [Run::Labels(_)]));
        }
        // past the labels looked at first
        for by in [0, 1] {
            let mut late: Vec<i64> = (0..10_000).map(|k| k * 10).collect();
            late[9_000] += by;
            let labels = ints(&late);
            let out = exact_coord(&store(labels.clone()), &labels, None, None, 256).unwrap();
            assert_eq!(matches!(out.runs(), [Run::Exact(_)]), by == 0);
        }
    }

    #[test]
    fn exact_labels_infer_a_grid() {
        let labels = ints(&[3, 5, 7, 9]);
        let out = exact_coord(&store(labels.clone()), &labels, None, None, 256).unwrap();
        assert!(matches!(out.runs(), [Run::Exact(g)] if (g.origin, g.num, g.count) == (3, 2, 4)));
        let holes = ints(&[3, 5, 9, 11]);
        let out = exact_coord(&store(holes.clone()), &holes, None, None, 256).unwrap();
        assert!(matches!(out.runs(), [Run::Labels(_)]));
    }

    #[test]
    fn float_labels_within_the_allowance_are_a_grid() {
        let values: Vec<f64> = (0..100).map(|k| k as f64 * 0.1).collect();
        let column = Column::f64s(values);
        let out = exact_coord(&store(column.clone()), &column, None, None, 256).unwrap();
        assert!(out.evenly_sampled());
        // a label off its grid by far less than the allowance is on it
        let mut jitter: Vec<f64> = (0..100).map(|k| k as f64 * 0.1).collect();
        jitter[50] += 1e-12;
        let column = Column::f64s(jitter.clone());
        let out = exact_coord(&store(column.clone()), &column, None, None, 256).unwrap();
        assert!(out.evenly_sampled());
        jitter[50] += 0.01;
        let column = Column::f64s(jitter);
        let out = exact_coord(&store(column.clone()), &column, None, None, 256).unwrap();
        assert!(!out.evenly_sampled());
    }

    #[test]
    fn declared_steps_make_a_segment_per_stretch() {
        let labels = ints(&[0, 1, 2, 5, 6]);
        let step = Some(Step::Num(Num::PyInt(1)));
        let out = exact_coord(&store(labels.clone()), &labels, step, None, 256).unwrap();
        assert_eq!(out.runs_count(), 2);
        crate::error::hold_warnings();
        let capped = exact_coord(&store(labels.clone()), &labels, step, None, 1).unwrap();
        assert_eq!(capped.runs_count(), 1);
        assert!(!capped.evenly_sampled());
        assert_eq!(crate::error::take_warnings().len(), 1);
    }

    #[test]
    fn ranges_resolve_as_dascore_does() {
        let int = |x| Some(Num::PyInt(x));
        let range = Range::new(int(0), int(10), Some(Step::Num(Num::PyInt(1))), None);
        let (run, dtype) = range_run(&range).unwrap();
        assert!(matches!(run, Run::Exact(g) if g.count == 10));
        assert_eq!(dtype, DType::I64);
        // np.asarray(2**63 - 1 + 1).dtype: the anchor plus a step is uint64
        let one = Some(Step::Num(Num::PyInt(1)));
        let range = Range::new(int(i64::MAX.into()), None, one, Some(vec![1]));
        let unsigned = DType::Int(IntTy::U64);
        assert_eq!(exact_dtype(&range).unwrap(), Some(unsigned));
        // a numpy integer's own dtype, which need not hold the step
        for (start, step) in [(19, -1), (255, -5), (0, 300)] {
            let step = Some(Step::Num(Num::PyInt(step)));
            let start = Some(Num::Int(start, IntTy::U8));
            let range = Range::new(start, None, step, Some(vec![2]));
            assert_eq!(exact_dtype(&range).unwrap(), Some(DType::Int(IntTy::U8)));
        }
        // an int span the count does not divide is a float range
        let range = Range::new(int(0), int(10), None, Some(vec![3]));
        assert!(matches!(
            range_run(&range).unwrap(),
            (Run::Float(_), DType::Float(FloatTy::F64))
        ));
        let range = Range::new(
            Some(Num::PyFloat(0.0)),
            Some(Num::PyFloat(1.0)),
            Some(Step::Num(Num::PyFloat(0.1))),
            None,
        );
        assert!(matches!(range_run(&range).unwrap().0, Run::Float(g) if g.count == 10));
    }
}
