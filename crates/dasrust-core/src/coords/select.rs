//! Selecting from a coordinate by value or by sample (`select`, `order`):
//! the selected coordinate and the indexer the data takes.

use std::sync::Arc;

use crate::coords::build::float_allowance;
use crate::coords::float_grid::FloatGrid;
use crate::coords::index::{self, Slice};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::error::{Arg, Error, Kind, Result};
use crate::values::text::py_float;
use crate::values::{Column, DType, FloatTy, IntTy, NAT, Num, NumError, NumTy, TimeTy, calendar};

pub const BLANK_QUERY: &str = "A coordinate without labels selects only by samples.";

/// One end of a range, as the edge reads it: open, a value in the
/// coordinate's units and kind, or a percent of the coordinate's range.
#[derive(Clone, Copy, Debug)]
pub enum Bound {
    Open,
    Value(Num),
    Percent(f64),
}

/// What indexes the data along the coordinate's axis.
#[derive(Clone, Debug)]
pub enum Indexer {
    Slice(Slice),
    Positions(Vec<i64>),
    Mask(Vec<bool>),
}

/// The coordinate a selection gives: the coordinate itself, its empty
/// form, or the coordinate indexed by the indexer, which `__getitem__` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chosen {
    Same,
    Empty,
    Index,
}

type Selected = (Chosen, Indexer);

/// `_get_compatible_value` once the edge has converted units and kinds:
/// percent and relative values resolve against the coordinate, and times
/// are held in nanoseconds.
pub fn compatible(coord: &NumericCoord, bound: Bound, relative: bool) -> Result<Option<Num>> {
    resolve(coord, bound, relative, true)
}

/// `_get_compatible_value(value, relative=True, from_end=False)`: a
/// negative value reaches before the start instead of back from the end.
pub fn compatible_from_start(coord: &NumericCoord, bound: Bound) -> Result<Option<Num>> {
    resolve(coord, bound, true, false)
}

fn resolve(
    coord: &NumericCoord,
    bound: Bound,
    relative: bool,
    from_end: bool,
) -> Result<Option<Num>> {
    let (value, relative) = match bound {
        Bound::Open => return Ok(None),
        Bound::Value(v) => (v, relative),
        Bound::Percent(p) => ((Num::PyFloat(p / 100.0) * coord_span(coord)?)?, true),
    };
    let value = if relative {
        relative_value(coord, value, from_end)?
    } else {
        value
    };
    // a time of the labels' kind meets labels in years or months as it is
    // (`_calendar_time`): numpy relates instants by the calendar, and
    // durations in them to each other
    let calendar = matches!(
        (coord.num_dtype(), value),
        (DType::Time(t), Num::Time(_, v)) if calendar::months(*t).is_some() && v.delta == t.delta
    );
    let value = if calendar { value } else { time_ns(value)? };
    meets(coord, value)?;
    Ok(Some(value))
}

/// Refuse a time the labels cannot be compared with, as numpy refuses
/// converting them into a unit past int64; descending labels are first
/// negated in nanoseconds (`_negate_for_search`), which dascore refuses.
fn meets(coord: &NumericCoord, value: Num) -> Result<()> {
    if let (DType::Time(ty), Num::Time(_, other)) = (coord.num_dtype(), value)
        && (ty.unit, ty.mult) != (other.unit, other.mult)
    {
        negatable(coord)?;
        coord.min()?.try_compare(value)?;
        coord.max()?.try_compare(value)?;
    }
    Ok(())
}

/// Refuse descending stored time labels nanoseconds cannot hold, which
/// dascore negates in nanoseconds to search (`_negate_for_search`).
fn negatable(coord: &NumericCoord) -> Result<()> {
    let coarse = matches!(coord.num_dtype(), DType::Time(t) if (t.unit, t.mult) != (crate::values::TimeUnit::Ns, 1));
    if coarse && coord.grid().is_none() && coord.reverse_sorted()? {
        for end in [coord.min()?, coord.max()?] {
            if end.ns_ticks().is_none() {
                return Err(crate::coords::exact_grid::past_ns("An array element"));
            }
        }
    }
    Ok(())
}

/// `max() - min()`.
fn coord_span(coord: &NumericCoord) -> Result<Num> {
    Ok((coord.max()? - coord.min()?)?)
}

/// `min + v` for a value of positive sign, `max + v` otherwise; always
/// `min + v` when not counted from the end.
fn relative_value(coord: &NumericCoord, value: Num, from_end: bool) -> Result<Num> {
    // whole numbers plus an instant are an instant to numpy, but an instant
    // has no sign to tell the end it counts from
    if let (true, Num::Time(_, t)) = (from_end, value)
        && !t.delta
    {
        let (op, a, b) = ("sign", value.ty(), coord.min()?.ty());
        return Err(NumError::Types { op, a, b }.into());
    }
    let value = if coord.is_time() && !value.is_time() {
        seconds(value)?
    } else {
        value
    };
    let anchor = if !from_end || value.ge(value.zero()) || value.is_null() {
        coord.min()?
    } else {
        coord.max()?
    };
    Ok((anchor + value)?)
}

/// A number of seconds as a duration in nanoseconds (`to_timedelta64`): NaT
/// where it is not finite, and refused where nanoseconds do not hold it.
pub fn seconds(value: Num) -> Result<Num> {
    let number = value.cast(NumTy::PyFloat).as_f64();
    let ns = (number * 1e9).round_ties_even();
    if number.is_finite() && ns.abs() >= 2f64.powi(63) {
        let shown = format!("{} seconds", py_float(number));
        return Err(crate::coords::exact_grid::past_ns(shown));
    }
    let ticks = if number.is_finite() { ns as i64 } else { NAT };
    Ok(Num::Time(ticks, TimeTy::ns(true)))
}

/// A time as dascore's `to_datetime64`/`to_timedelta64` hold it: nanoseconds.
fn time_ns(value: Num) -> Result<Num> {
    match value {
        Num::Time(t, ty) if (ty.unit, ty.mult) != (crate::values::TimeUnit::Ns, 1) => {
            let ns = crate::coords::exact_grid::to_tick(value)?;
            Ok(Num::Time(
                if t == NAT { NAT } else { ns as i64 },
                TimeTy::ns(ty.delta),
            ))
        }
        other => Ok(other),
    }
}

/// 1 or -1 for an infinite end of a range along times, 0 for any other.
fn infinite(end: Bound) -> i32 {
    let (Bound::Value(Num::PyFloat(x)) | Bound::Percent(x)) = end else {
        return 0;
    };
    match x.is_infinite() {
        true => x.signum() as i32,
        false => 0,
    }
}

/// A range along times whose infinite ends are open on the side they point
/// to; None where one leaves nothing on the other (`_without_infinite_ends`).
fn finite((a, b): (Bound, Bound), relative: bool) -> Option<(Bound, Bound)> {
    let signs = (infinite(a), infinite(b));
    let reversed = signs.0 != signs.1 && (signs.0 == 1 || signs.1 == -1);
    let closed = !matches!(a, Bound::Open) && !matches!(b, Bound::Open);
    // absolute ends name an unordered interval
    let ((a, b), signs) = match !relative && reversed && closed {
        true => ((b, a), (signs.1, signs.0)),
        false => ((a, b), signs),
    };
    (signs.0 != 1 && signs.1 != -1).then(|| (opened(a), opened(b)))
}

/// An end of a range along times, open where it is infinite.
fn opened(end: Bound) -> Bound {
    match infinite(end) {
        0 => end,
        _ => Bound::Open,
    }
}

/// `select`: a range of values, a sample range, or an array of values,
/// samples or a mask.
pub fn select_range(
    coord: &Arc<NumericCoord>,
    bounds: (Bound, Bound),
    relative: bool,
    samples: Option<(Option<i64>, Option<i64>)>,
) -> Result<Selected> {
    let (bounds, none) = match coord.is_time() {
        false => (bounds, false),
        true => match finite(bounds, relative) {
            Some(bounds) => (bounds, false),
            None => ((opened(bounds.0), opened(bounds.1)), true),
        },
    };
    if coord.is_blank() && (relative || samples.is_none()) {
        // unknown labels answer no value query, only one bounding nothing;
        // the bounds are read as absolute whatever `relative` says
        let open = |b: Bound| -> Result<bool> {
            Ok(compatible(coord, b, false)?.is_none_or(|v| v.is_null()))
        };
        // both read first, as dascore reads each before asking
        let (low, high) = (open(bounds.0)?, open(bounds.1)?);
        if !(low && high) {
            return Err(Error::coord(BLANK_QUERY));
        }
        return Ok((Chosen::Same, Indexer::Slice(Slice::ALL)));
    }
    if let Some((start, stop)) = samples {
        return Ok((Chosen::Index, Indexer::Slice(Slice::new(start, stop))));
    }
    if none {
        slice_tuple(coord, bounds, relative)?; // refuses a wrong end
        let indexer = match coord.ndim() {
            1 => Indexer::Slice(Slice::new(Some(0), Some(0))),
            _ => Indexer::Mask(vec![false; coord.size()]),
        };
        return Ok((Chosen::Empty, indexer));
    }
    if coord.direction()? == 0 {
        return select_mask(coord, bounds, relative);
    }
    let (v1, v2) = slice_tuple(coord, bounds, relative)?;
    if let (Some(a), Some(b)) = (v1, v2)
        && a.gt(b)
    {
        // crossed relative bounds name no interval at all
        return Ok((Chosen::Empty, Indexer::Slice(Slice::new(Some(0), Some(0)))));
    }
    let out = if coord.grid().is_some() {
        let sorted = coord.sorted()?;
        let mut start = get_index(coord, v1, sorted)?;
        let mut stop = get_index(coord, v2, !sorted)?;
        if !sorted {
            std::mem::swap(&mut start, &mut stop);
        }
        let start = start.filter(|s| *s != 0);
        // an index past either end is as far as the end, so the slice fits
        // an i64 (uint64 labels past an int64 have bounds past one)
        let n = coord.len()? as i128;
        let end = |x: i128| x.clamp(-1, n) as i64;
        Slice::new(start.map(end), stop.map(|x| end(x) + 1))
    } else if coord.runs_count() > 1 {
        run_window(coord, v1, v2)?
    } else {
        window(coord, v1, v2)?
    };
    if degenerate(coord, out)? {
        return Ok((Chosen::Empty, Indexer::Slice(Slice::new(Some(0), Some(0)))));
    }
    Ok((Chosen::Index, Indexer::Slice(out)))
}

/// `_get_slice_tuple` after the edge's checks: compatible values, with
/// absolute bounds swapped into order.
fn slice_tuple(
    coord: &NumericCoord,
    bounds: (Bound, Bound),
    relative: bool,
) -> Result<(Option<Num>, Option<Num>)> {
    let a = compatible(coord, bounds.0, relative)?;
    let b = compatible(coord, bounds.1, relative)?;
    Ok(match (a, b) {
        (Some(x), Some(y)) if !relative && y.lt(x) => (Some(y), Some(x)),
        other => other,
    })
}

/// Whether a slice selects nothing (`_slice_degenerate`).
fn degenerate(coord: &NumericCoord, out: Slice) -> Result<bool> {
    let n = coord.len()? as i64;
    let between = out.start.is_some() && out.start == out.stop;
    let bad_start = out.start.is_some_and(|s| s < 0 || s >= n);
    let bad_stop = out.stop.is_some_and(|s| s <= 0);
    Ok(between || bad_start || bad_stop)
}

/// Unordered labels, selected by comparing every one (`_select_by_mask`);
/// a 1-D coordinate gives int positions, an N-d one its mask.
fn select_mask(
    coord: &Arc<NumericCoord>,
    bounds: (Bound, Bound),
    relative: bool,
) -> Result<Selected> {
    let (low, high) = slice_tuple(coord, bounds, relative)?;
    let mask = coord.labels()?.within(low, high);
    if !mask.iter().any(|x| *x) {
        return Ok((Chosen::Empty, Indexer::Mask(mask)));
    }
    if mask.iter().all(|x| *x) {
        return Ok((Chosen::Same, Indexer::Slice(Slice::ALL)));
    }
    if coord.ndim() != 1 {
        return Ok((Chosen::Index, Indexer::Mask(mask)));
    }
    let positions: Vec<i64> = (0..mask.len())
        .filter(|i| mask[*i])
        .map(|i| i as i64)
        .collect();
    Ok((Chosen::Index, Indexer::Positions(positions)))
}

/// The samples inside `[v1, v2]` of one stored run (`_window`).
fn window(coord: &NumericCoord, v1: Option<Num>, v2: Option<Num>) -> Result<Slice> {
    negatable(coord)?;
    let values = coord.labels()?;
    let n = values.len();
    let (low, high) = if coord.reverse_sorted()? {
        (
            search(values, v2, false, true),
            search(values, v1, true, true),
        )
    } else {
        (
            search(values, v1, false, false),
            search(values, v2, true, false),
        )
    };
    let (low, mut high) = (low.unwrap_or(0), high.unwrap_or(n));
    // a lone NaN or NaT is searched as the greatest value; no range holds it
    if n == 1 && (v1.is_some() || v2.is_some()) && values.get(0).is_null() {
        high = 0;
    }
    Ok(Slice::new(
        (low != 0).then_some(low as i64),
        (high < n).then_some(high as i64),
    ))
}

/// A Python number as the array numpy makes of it (`np.asarray`): strong,
/// so it no longer takes the other operand's type. An int past both 64-bit
/// types stays the object it is there.
pub fn strong(value: Num) -> Num {
    match value {
        Num::PyInt(v) if !IntTy::I64.holds(v) && !IntTy::U64.holds(v) => value,
        Num::PyInt(_) | Num::PyFloat(_) => value.cast(value.dtype().num_ty().unwrap_or(NumTy::F64)),
        other => other,
    }
}

/// `np.searchsorted(values, value, side)`, of the labels negated where
/// they descend (`_negate_for_search`), reading them in place; None for an
/// open bound. The value becomes an array first, so a Python number is
/// strong.
fn search(values: &Column, value: Option<Num>, right: bool, descending: bool) -> Option<usize> {
    let key = |x: Num| if descending { negate_one(x) } else { x };
    let value = strong(key(value?));
    let mut lo = 0;
    let mut hi = values.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let v = key(values.get(mid));
        let before = if right {
            !sorts_before(value, v)
        } else {
            sorts_before(v, value)
        };
        if before {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

/// numpy's sort order: NaN and NaT after everything.
fn sorts_before(a: Num, b: Num) -> bool {
    match (a.is_null(), b.is_null()) {
        (false, true) => true,
        (true, _) => false,
        _ => a.lt(b),
    }
}

/// One value negated by its own dtype, as `_negate_for_search` negates
/// each array: times as their nanoseconds, unsigned integers and booleans
/// as floats, which do not wrap.
fn negate_one(value: Num) -> Num {
    match strong(value) {
        Num::Time(t, _) if t == NAT => Num::i64(i64::MIN),
        t @ Num::Time(..) => Num::i64(-t.ns_ticks().unwrap_or(0)),
        v @ (Num::Bool(_) | Num::Int(_, IntTy { signed: false, .. })) => Num::f64(-v.as_f64()),
        other => -other,
    }
}

/// The samples inside `[v1, v2]`, asked of each run in turn (`_run_window`).
fn run_window(coord: &Arc<NumericCoord>, v1: Option<Num>, v2: Option<Num>) -> Result<Slice> {
    let sorted = coord.sorted()?;
    let (mut low, mut high) = (None, None);
    for (run, offset) in coord.runs().iter().zip(coord.offsets()) {
        let (first, last) = coord.run_edges(run)?;
        let (near, far) = if sorted { (first, last) } else { (last, first) };
        let outside = v2.is_some_and(|x| near.gt(x)) || v1.is_some_and(|x| far.lt(x));
        if outside {
            continue;
        }
        let whole = v1.is_none_or(|x| x.le(near)) && v2.is_none_or(|x| x.ge(far));
        let (begin, stop) = if whole {
            (0, run.len() as i64)
        } else {
            // a boundary run makes the exact trim
            let part = Arc::new(coord.with_runs(vec![run.clone()], None)?);
            let bounds = (
                v1.map_or(Bound::Open, Bound::Value),
                v2.map_or(Bound::Open, Bound::Value),
            );
            let (_, indexer) = select_range(&part, bounds, false, None)?;
            let Indexer::Slice(s) = indexer else {
                return Err(Error::assertion(""));
            };
            let span = index::Span::of_slice(run.len(), s.start, s.stop, s.step)?;
            if span.stop <= span.start {
                continue;
            }
            (span.start, span.stop)
        };
        if low.is_none() {
            low = Some(*offset as i64 + begin);
        }
        high = Some(*offset as i64 + stop);
    }
    let n = coord.len()? as i64;
    Ok(match (low, high) {
        (Some(l), Some(h)) => Slice::new((l != 0).then_some(l), (h < n).then_some(h)),
        _ => Slice::new(Some(0), Some(0)),
    })
}

/// The index a value would occupy (`_get_index`); None for an open bound
/// or one past the coordinate in the direction asked. A null bound, as an
/// infinity a time conversion made NaT, is open (`_get_compatible_value`).
pub fn get_index(coord: &NumericCoord, value: Option<Num>, forward: bool) -> Result<Option<i128>> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let n = coord.len()? as i128;
    let out = match coord.grid() {
        None => searched_index(coord, &[value], forward)?[0] as i128,
        Some(Run::Float(g)) => {
            let value = placed(coord, value)?;
            match float_index(coord, g, value, forward, false)? {
                Some(i) => i,
                None => return Ok(None),
            }
        }
        Some(Run::Exact(g)) => {
            if g.num == 0 {
                zero_step_index(coord, value, forward)?
            } else if value.is_float() && !value.as_f64().is_finite() {
                if (value.as_f64() > 0.0) == coord.sorted()? {
                    n
                } else {
                    -1
                }
            } else {
                g.index_of(bound_tick(coord, value, forward)?, forward)
            }
        }
        _ => unreachable!("a grid is exact or float"),
    };
    if (forward && out < 0) || (!forward && out >= n) {
        return Ok(None);
    }
    Ok(Some(out))
}

/// One value on a float grid as an array of it is (`onto_grid`); a whole
/// number past both 64-bit types is in no array, and stays as it is.
fn placed(coord: &NumericCoord, value: Num) -> Result<Num> {
    let value = strong(value);
    if let Num::PyInt(_) = value {
        return Ok(value);
    }
    let one = Column::from_nums(&value.dtype(), [value]).expect("numeric");
    Ok(onto_grid(coord, &one)?.get(0))
}

/// `_get_index` of one value of an array (its `Sized` path): an exact grid
/// answers by ticks with no end checks, a float grid rounds with numpy.
pub fn index_many(coord: &NumericCoord, value: Num, forward: bool) -> Result<i64> {
    match coord.grid() {
        Some(Run::Exact(g)) if g.num != 0 => {
            Ok(g.index_of(bound_tick(coord, value, forward)?, forward) as i64)
        }
        Some(Run::Float(g)) => {
            let value = placed(coord, value)?;
            Ok(float_index(coord, g, value, forward, true)?.map_or(i64::MIN, |x| x as i64))
        }
        _ => Ok(get_index(coord, Some(value), forward)?.map_or(i64::MIN, |x| x as i64)),
    }
}

/// The index of each value in stored labels, found by search (`_searched_index`).
pub fn searched_index(coord: &NumericCoord, values: &[Num], forward: bool) -> Result<Vec<i64>> {
    let labels = coord.labels()?;
    let reverse = coord.reverse_sorted()?;
    let key = |x: Num| if reverse { negate_one(x) } else { x };
    let n = labels.len();
    Ok(values
        .iter()
        .map(|v| {
            let left = search(labels, Some(*v), false, reverse).unwrap_or(0);
            let right = search(labels, Some(*v), true, reverse).unwrap_or(0);
            let at = key(labels.get(left.min(n.saturating_sub(1))));
            let equal = left < n && at.num_eq(key(*v));
            (if equal || !forward { left } else { right }) as i64
        })
        .collect())
}

fn zero_step_index(coord: &NumericCoord, value: Num, forward: bool) -> Result<i128> {
    let start = coord.min()?;
    Ok(if forward {
        if value.le(start) {
            0
        } else {
            coord.len()? as i128
        }
    } else if value.ge(start) {
        0
    } else {
        -1
    })
}

/// The integer tick a query bound is equivalent to (`_bound_ticks`): a
/// bound between ticks asks for the labels past it.
fn bound_tick(coord: &NumericCoord, value: Num, forward: bool) -> Result<i128> {
    let sorted = coord.sorted()?;
    if let Num::Time(..) = value {
        let ticks = value
            .cast(NumTy::Time(TimeTy::ns(value.is_timedelta())))
            .ns_ticks()
            .unwrap_or(0) as i128;
        let scale = coord.num_dtype().tick_scale().unwrap_or(1) as i128;
        if scale > 1 {
            // a coarser unit floors each label
            return Ok(if forward == sorted {
                crate::values::exact::ceil_div(ticks, scale) * scale
            } else {
                ticks.div_euclid(scale) * scale + scale - 1
            });
        }
        return Ok(ticks);
    }
    let value = match value {
        Num::Float(x, t) => Num::Float(
            if forward == sorted {
                x.ceil()
            } else {
                x.floor()
            },
            t,
        ),
        Num::PyFloat(x) => Num::Float(
            if forward == sorted {
                x.ceil()
            } else {
                x.floor()
            },
            FloatTy::F64,
        ),
        other => other,
    };
    // a bound past the int64 range lies past the coordinate either way, as
    // dascore clips it; uint64 labels past an int64, which dascore holds as
    // labels and compares exactly, take bounds one past their range
    let unsigned = matches!(coord.num_dtype(), DType::Int(IntTy { signed: false, .. }));
    let (low, high) = match unsigned && coord.max()?.int_value() > Some(i64::MAX as i128) {
        true => (-1, u64::MAX as i128 + 1),
        false => (i64::MIN as i128, i64::MAX as i128),
    };
    let clipped = match value {
        Num::Float(x, _) => x.clamp(low as f64, high as f64) as i128,
        other => other.int_value().unwrap_or(0).clamp(low, high),
    };
    Ok(clipped)
}

/// The index of a value on a float grid (`_get_float_index`).
fn float_index(
    coord: &NumericCoord,
    grid: &FloatGrid,
    value: Num,
    forward: bool,
    array: bool,
) -> Result<Option<i128>> {
    let n = coord.len()? as i128;
    if grid.parent.is_some() {
        let sorted = coord.sorted()?;
        let left = forward == sorted;
        let pos = range_search(coord, value, left)? as i128;
        let mut out = if left { pos } else { pos - 1 };
        if coord.reverse_sorted()? {
            out = n - 1 - out;
        }
        return Ok(Some(out));
    }
    let (start, step) = (grid.origin, grid.step);
    if array {
        // np.round(x, 10) of the array path, then the reached-label check
        let ratio = ((value - start)? / step)?.cast(NumTy::PyFloat).as_f64();
        let fraction = crate::values::exact::np_round(ratio, 10);
        let out = if forward {
            fraction.ceil()
        } else {
            fraction.floor()
        };
        let out = out.clamp(-9.2e18, 9.2e18) as i128;
        return include_reached(coord, grid, value, out, forward).map(Some);
    }
    let ratio = (value - start)? / step;
    let fraction = match ratio {
        Err(NumError::ZeroDivision(_)) => {
            return zero_step_index(coord, value, forward).map(Some);
        }
        other => crate::values::exact::py_round(other?.as_f64(), 10),
    };
    let out = if !fraction.is_finite() {
        if !step.truthy() {
            return zero_step_index(coord, value, forward).map(Some);
        }
        if fraction > 0.0 { n } else { -1 }
    } else {
        let out = if forward {
            fraction.ceil()
        } else {
            fraction.floor()
        } as i128;
        if fraction != out as f64 {
            include_reached(coord, grid, value, out, forward)?
        } else {
            out
        }
    };
    Ok(Some(out))
}

/// Step an index one sample toward the bound if that label meets it.
fn include_reached(
    coord: &NumericCoord,
    grid: &FloatGrid,
    value: Num,
    out: i128,
    forward: bool,
) -> Result<i128> {
    let neighbor = if forward { out - 1 } else { out + 1 };
    let label = grid.labels(&[neighbor as i64], coord.num_dtype())?.get(0);
    let reached = if forward != coord.reverse_sorted()? {
        label.ge(value)
    } else {
        label.le(value)
    };
    let inside = neighbor >= 0 && neighbor < coord.len()? as i128;
    Ok(if reached && inside { neighbor } else { out })
}

/// A binary search over evaluated labels (`_range_searchsorted` without
/// an estimate): the first position whose label is not before the bound.
fn range_search(coord: &NumericCoord, bound: Num, left: bool) -> Result<usize> {
    let size = coord.len()?;
    let reverse = coord.reverse_sorted()?;
    let (mut low, mut high) = (0usize, size);
    while low < high {
        let middle = low + (high - low) / 2;
        let at = if reverse { size - 1 - middle } else { middle };
        let label = coord.index_values(&[at as i64])?.get(0);
        let before = if left {
            label.lt(bound)
        } else {
            label.le(bound)
        };
        if before {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    Ok(low)
}

/// A float grid's terms for looking labels up (`_lookup_terms`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LookupTerms {
    pub first: f64,
    pub step: f64,
    /// How far a value may lie from a label and be it.
    pub slack: f64,
    /// The labels' spacing where Python computes them (float64 terms on a
    /// float64 coordinate), else zero.
    pub spacing: f64,
    pub last: f64,
}

/// The lookup terms of a coordinate that is one float grid; None for any
/// other.
pub fn lookup_terms(coord: &NumericCoord) -> Result<Option<LookupTerms>> {
    let Some(Run::Float(grid)) = coord.grid() else {
        return Ok(None);
    };
    let dtype = coord.num_dtype();
    let ends = grid.labels(&[0, grid.count - 1], dtype)?;
    let (first, last) = (ends.get(0).as_f64(), ends.get(1).as_f64());
    let step = grid.step()?.cast(NumTy::PyFloat).as_f64();
    let width = match dtype {
        DType::Float(t) => Some(*t),
        _ => None,
    };
    let slack = 2.0 * float_allowance(&ends, step, width.or(Some(FloatTy::F64)));
    // labels Python can compute: float64 terms on a float64 coordinate
    let terms = NumTy::promote(grid.origin.ty(), grid.step.ty())
        .and_then(|t| NumTy::promote(t, NumTy::PyFloat));
    let simple = (grid.k0, grid.stride, grid.parent) == (0, 1, None)
        && *dtype == DType::F64
        && terms.map(NumTy::dtype) == Some(DType::F64)
        && !coord.dtype.big_endian;
    let spacing = match simple {
        true => (last - first) / ((grid.count - 1).max(1) as f64),
        false => 0.0,
    };
    Ok(Some(LookupTerms {
        first,
        step,
        slack,
        spacing,
        last,
    }))
}

/// Float values within a float grid's allowance of a label, as that label
/// (`_onto_grid`), in a dtype holding both; as they are where the
/// allowance reaches half a step, which would leave the label ambiguous.
pub fn onto_grid(coord: &NumericCoord, values: &Column) -> Result<Column> {
    let Some(Run::Float(grid)) = coord.grid() else {
        return Ok(values.clone());
    };
    if !values.dtype().is_float() || values.is_empty() {
        return Ok(values.clone());
    }
    let Some(terms) = lookup_terms(coord)? else {
        return Ok(values.clone());
    };
    let LookupTerms {
        first,
        step,
        slack,
        spacing,
        last,
    } = terms;
    if step == 0.0 || 2.0 * slack >= step.abs() {
        return Ok(values.clone());
    }
    let dtype = coord.num_dtype();
    let out_dtype = DType::promote(&values.dtype(), dtype).unwrap_or(DType::F64);
    let numbers = |out: Vec<Num>| Ok(Column::from_nums(&out_dtype, out).expect("numeric"));
    if spacing != 0.0 && values.len() == 1 {
        let value = values.get(0).as_f64();
        let index = (value - first) / step;
        let index = if index.is_finite() {
            index.round_ties_even()
        } else {
            -1.0
        };
        let label = if index == (grid.count - 1) as f64 {
            last
        } else {
            index * spacing + first
        };
        let near = 0.0 <= index && index < grid.count as f64 && (label - value).abs() <= slack;
        return numbers(vec![if near { Num::f64(label) } else { values.get(0) }]);
    }
    let indices: Vec<i64> = values
        .nums()
        .map(|v| {
            let raw = ((v.as_f64() - first) / step).round_ties_even();
            let raw = if raw.is_nan() {
                0.0
            } else {
                raw.clamp(-9.2e18, 9.2e18)
            };
            // an empty grid has no last label to clamp to
            (raw as i64).min(grid.count - 1).max(0)
        })
        .collect();
    let labels = grid.labels(&indices, dtype)?;
    let near = |(label, value): (Num, Num)| {
        let near = (label.as_f64() - value.as_f64()).abs() <= slack;
        if near { label } else { value }
    };
    numbers(labels.nums().zip(values.nums()).map(near).collect())
}

/// Values relative to the coordinate's ends (`relative=True`), in a dtype
/// holding them all.
pub fn relative_values(coord: &NumericCoord, values: &Column) -> Result<Column> {
    let mut dtype = values.dtype();
    let mut out = Vec::with_capacity(values.len());
    for v in values.nums() {
        let value = compatible(coord, Bound::Value(v), true)?.unwrap_or(v);
        // widened to hold every value, as numpy's where would
        dtype = DType::promote(&dtype, &value.dtype()).unwrap_or(dtype);
        out.push(value);
    }
    Column::from_nums(&dtype, out).ok_or_else(|| Error::coord("relative values are numbers"))
}

/// `select` by an array of values: a mask of the labels it holds.
pub fn select_values(coord: &NumericCoord, values: &Column) -> Result<Selected> {
    let probes = onto_grid(coord, values)?;
    coord.labels()?.meets(&probes)?;
    let mask = coord.labels()?.isin(&probes);
    Ok((Chosen::Index, Indexer::Mask(mask)))
}

/// `select` by an array of sample positions: a mask of those positions.
pub fn select_samples(coord: &NumericCoord, positions: &[i64]) -> Result<Selected> {
    if coord.ndim() != 1 {
        return Err(Error::coord("Select only works on 1D coords."));
    }
    let n = coord.len()?;
    let wanted: std::collections::HashSet<i64> = positions.iter().copied().collect();
    let mask: Vec<bool> = (0..n as i64).map(|i| wanted.contains(&i)).collect();
    Ok((Chosen::Index, Indexer::Mask(mask)))
}

/// `order` by an array of values: the positions of the labels in that order,
/// found exactly; the coordinate is `coord[positions]`.
pub fn order_values(
    coord: &NumericCoord,
    values: &Column,
    argsort: Option<&[i64]>,
) -> Result<Vec<i64>> {
    let labels = coord.labels()?;
    let probes = onto_grid(coord, values)?;
    labels.meets(&probes)?;
    let falls = !coord.sorted()? && coord.reverse_sorted()?;
    if (falls || coord.sorted()?)
        && let Some(inds) = labels.places(&probes, falls)
    {
        return Ok(inds);
    }
    let held = probes.isin(labels);
    let missing: Vec<Num> = probes
        .nums()
        .zip(&held)
        .filter(|(_, h)| !**h)
        .map(|(v, _)| v)
        .collect();
    refuse_missing(&missing)?;
    let inds = if coord.sorted()? {
        value_index(labels, &probes, false)
    } else if coord.reverse_sorted()? {
        value_index(labels, &probes, true)
    } else {
        // unordered: numpy's own argsort, from the edge
        let argsort =
            argsort.ok_or_else(|| Error::assertion("an unordered order needs numpy's argsort"))?;
        let at: Vec<usize> = argsort.iter().map(|i| *i as usize).collect();
        let sorted = labels.take(&at);
        value_index(&sorted, &probes, false)
            .iter()
            .map(|i| argsort[*i as usize])
            .collect()
    };
    Ok(inds)
}

/// The positions of each value in sorted labels, every duplicate kept
/// (`_get_value_index`).
fn value_index(labels: &Column, values: &Column, descending: bool) -> Vec<i64> {
    let bounds: Vec<(usize, usize)> = values
        .nums()
        .map(|v| {
            (
                search(labels, Some(v), false, descending).unwrap_or(0),
                search(labels, Some(v), true, descending).unwrap_or(0),
            )
        })
        .collect();
    if bounds.iter().all(|(l, r)| *r == l + 1) {
        return bounds.iter().map(|(l, _)| *l as i64).collect();
    }
    bounds
        .iter()
        .flat_map(|(l, r)| (*l..*r).map(|i| i as i64))
        .collect()
}

/// `_maybe_array_to_slice`.
pub fn maybe_slice(inds: Vec<i64>, length: i64) -> Indexer {
    if inds.len() < 2 {
        return Indexer::Positions(inds);
    }
    let (first, last) = (inds[0], inds[inds.len() - 1]);
    if last - first == inds.len() as i64 - 1 && inds.windows(2).all(|w| w[1] > w[0]) {
        if inds.len() as i64 == length {
            return Indexer::Slice(Slice::ALL);
        }
        return Indexer::Slice(Slice::new(Some(first), Some(last + 1)));
    }
    Indexer::Positions(inds)
}

/// Refuse sample positions the coordinate does not hold (`order` by samples).
pub fn order_samples(coord: &NumericCoord, positions: &[Num]) -> Result<()> {
    let n = coord.len()? as i128;
    let missing: Vec<Num> = positions
        .iter()
        .filter(|p| {
            // a timedelta compares with the length in its own ticks
            let at = match p {
                Num::Time(t, _) => *t as i128,
                other => other.int_value().unwrap_or(0),
            };
            at < -n || at >= n
        })
        .copied()
        .collect();
    refuse_missing(&missing)
}

/// Refuse values to order by which the coordinate lacks (`_refuse_order_missing`).
fn refuse_missing(missing: &[Num]) -> Result<()> {
    if missing.is_empty() {
        return Ok(());
    }
    // shown with str(), as dascore joins them
    let shown: Vec<String> = (0..missing.len().min(3))
        .map(|i| format!("{{{i}!s}}"))
        .collect();
    let mut shown = shown.join(", ");
    if missing.len() > 3 {
        shown.push_str(", ...");
    }
    let template = format!(
        "order got {} value(s) the coordinate does not hold ({shown}). Select only values the coordinate holds.",
        missing.len()
    );
    let args = missing.iter().take(3).map(|x| Arg::Num(*x)).collect();
    Err(Error::new(Kind::Coord, template, args))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::exact_grid::ExactGrid;
    use crate::values::CoordDType;
    use crate::values::column::Values;

    #[test]
    fn places_are_those_the_general_search_finds() {
        // every request over few labels, held or not, repeated in either or not
        for falls in [false, true] {
            for labels in [vec![1, 2, 4, 5, 7, 8], vec![1, 2, 2, 5, 7, 7], vec![3]] {
                let mut labels: Vec<i64> = labels;
                if falls {
                    labels.reverse();
                }
                let held = Column::I64(Values::owned(labels.clone()));
                for code in 0..9_i64.pow(4) {
                    let asked: Vec<i64> = (0..4).map(|k| code / 9_i64.pow(k) % 9).collect();
                    let once = |v: &i64| labels.iter().filter(|x| *x == v).count() == 1;
                    let probes = Column::I64(Values::owned(asked.clone()));
                    let found = held.places(&probes, falls);
                    assert_eq!(found.is_some(), asked.iter().all(once));
                    if let Some(found) = found {
                        assert_eq!(found, value_index(&held, &probes, falls));
                    }
                }
            }
        }
        // a NaN is held by none, nor is another dtype looked up here
        let floats = Column::F64(Values::owned(vec![1.0, 2.0, f64::NAN]));
        assert_eq!(
            floats.places(&Column::F64(Values::owned(vec![f64::NAN])), false),
            None
        );
        assert_eq!(
            floats.places(&Column::F32(Values::owned(vec![1.0])), false),
            None
        );
    }

    #[test]
    fn crossed_bounds_swap_unless_relative() {
        // dc.get_coord(start=0, stop=10, step=1).select((7, 3)) takes 3..8,
        // and with relative=True nothing
        let grid = Run::Exact(ExactGrid::new(0, 1, 1, 10, 0, 0).unwrap());
        let i64s = Some(CoordDType::native(DType::I64));
        let coord = Arc::new(NumericCoord::new(vec![grid], i64s, None, None).unwrap());
        let bounds = (Bound::Value(Num::PyInt(7)), Bound::Value(Num::PyInt(3)));
        let taken = select_range(&coord, bounds, false, None).unwrap();
        let three = Slice::new(Some(3), Some(8));
        assert!(matches!(taken, (Chosen::Index, Indexer::Slice(s)) if s == three));
        let none = select_range(&coord, bounds, true, None).unwrap();
        assert_eq!(none.0, Chosen::Empty);
    }
}
