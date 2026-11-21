//! The coordinate a row's untrimmed envelope states, rebuilt in the
//! coordinate core, and selections replayed on it as a loaded patch's
//! coordinate takes them.

use std::sync::Arc;

use arrow_array::Array;

use super::{Amount, Rel, Sel};
use crate::coords::build::{self, Range, Step};
use crate::coords::index;
use crate::coords::numeric::NumericCoord;
use crate::coords::select::{self, Bound as End, Chosen, Indexer};
use crate::relation::defs::{Bound, Def};
use crate::relation::{CoordCol, Family};
use crate::values::{DType, FloatTy, Num, NumTy, TimeTy};

/// A def's envelope ends and step, as the frame states them: no step
/// unless the coordinate is one grid.
fn stated(def: &Def) -> Option<(&Bound, &Bound, &Bound)> {
    let step = def.step.as_ref().filter(|_| def.exact)?;
    Some((def.min.as_ref()?, def.max.as_ref()?, step))
}

/// A bound as a number of the coordinate's family; integers and floats of
/// a stored numeric dtype are cast to it.
fn number(b: &Bound, family: Family, dtype: Option<&DType>, step: bool) -> Option<Num> {
    Some(match (b, family) {
        (Bound::Ticks(t), Family::Time | Family::Dur) => {
            Num::Time(*t, TimeTy::ns(step || family == Family::Dur))
        }
        (Bound::Num(x), Family::Num) => match dtype {
            Some(DType::Int(ty)) => Num::Int(*x as i128, *ty),
            Some(DType::Float(FloatTy::F32)) => Num::Float(FloatTy::F32.round(*x), FloatTy::F32),
            _ => Num::f64(*x),
        },
        _ => return None,
    })
}

/// The exact grid's terms the frame states for a def: only where its
/// envelope cannot restate them.
pub fn grid(def: &Def) -> Option<(i64, i64, i64, i64)> {
    match (def.terms, def.len) {
        (Some((n, d, o)), Some(len)) if d != 1 || o != 0 || n < 0 => Some((n, d, o, len)),
        _ => None,
    }
}

/// A row's stored dtype and units.
fn stored(col: &CoordCol, i: usize) -> (Option<DType>, Option<Arc<str>>) {
    let dtype = col
        .dtype
        .is_valid(i)
        .then(|| DType::named(col.dtype.value(i)))
        .flatten();
    let units = col
        .units
        .is_valid(i)
        .then(|| Arc::from(col.units.value(i)))
        .filter(|u: &Arc<str>| !u.is_empty());
    (dtype, units)
}

/// The evenly sampled coordinate row `i` states before any selection, or
/// None where it states none (`coord_from_row` on the untrimmed frame).
pub fn row_coord(col: &CoordCol, i: usize, def: &Def) -> Option<Arc<NumericCoord>> {
    let (dtype, units) = stored(col, i);
    let (lo, hi, step) = stated(def)?;
    let numeric = dtype.as_ref().filter(|d| d.is_int() || d.is_float());
    if let Some(d) = numeric {
        let big = |b: &Bound| matches!(b, Bound::Num(x) if x.abs() > 2f64.powi(53));
        if d.itemsize() > 8 || (d.is_int() && (big(lo) || big(hi))) {
            return None;
        }
    }
    let (lo, hi, step) = (
        number(lo, col.family, numeric, false)?,
        number(hi, col.family, numeric, false)?,
        number(step, col.family, numeric, true)?,
    );
    if !step.truthy() {
        return None;
    }
    let ticks =
        matches!(col.family, Family::Time | Family::Dur) || numeric.is_some_and(DType::is_int);
    if let (Some((n, d, o, len)), true) = (grid(def), ticks) {
        let range = Range {
            start: Some(if n < 0 { hi } else { lo }),
            shape: Some(vec![len as usize]),
            terms: Some((n as i128, d as i128, o as i128)),
            ..Range::default()
        };
        return build::grid_coord(range, units, None).ok().map(Arc::new);
    }
    if step.lt(step.zero()) {
        return None;
    }
    let range = Range::new(
        Some(lo),
        Some((hi + step).ok()?),
        Some(Step::Num(step)),
        None,
    );
    build::range_coord(&range, units, None).ok().map(Arc::new)
}

/// The coordinate row `i` holds before any selection, sized even where
/// it runs down (`_held_coord`); None where it cannot say.
pub fn held_coord(col: &CoordCol, i: usize, def: &Def) -> Option<Arc<NumericCoord>> {
    if let Some(coord) = row_coord(col, i, def) {
        return (!coord.is_blank()).then_some(coord);
    }
    let (lo, hi, step) = stated(def)?;
    let (_, units) = stored(col, i);
    let (lo, hi, step) = (
        number(lo, col.family, None, false)?,
        number(hi, col.family, None, false)?,
        number(step, col.family, None, true)?,
    );
    if !step.truthy() {
        return None;
    }
    let (start, stop) = if step.lt(step.zero()) {
        (hi, (lo + step).ok()?)
    } else {
        (lo, (hi + step).ok()?)
    };
    let range = Range::new(Some(start), Some(stop), Some(Step::Num(step)), None);
    let coord = build::range_coord(&range, units, None).ok()?;
    (!coord.is_blank()).then(|| Arc::new(coord))
}

/// A bound of a range as the core takes it.
fn end(b: &Option<Bound>, family: Family) -> End {
    match b {
        None => End::Open,
        Some(Bound::Ticks(t)) => End::Value(Num::ns(*t, family == Family::Dur)),
        Some(Bound::Num(x)) => End::Value(Num::PyFloat(*x)),
        Some(Bound::Str(_)) => End::Open,
    }
}

/// A relative end as the core takes it for a coordinate of these units;
/// None where the coordinate cannot take it.
pub fn relative_end(r: &Rel, time: bool, units: Option<&str>) -> Option<End> {
    Some(match r {
        Rel::Open => End::Open,
        Rel::Percent(p) => End::Percent(*p),
        Rel::Unresolved => return None,
        Rel::Offset(o) if time && !o.finite => End::Open,
        Rel::Offset(o) => match (&o.amount, time) {
            (Amount::Number { num, .. }, false) => End::Value(Num::PyFloat(*num)),
            (Amount::Number { ticks, .. }, true) | (Amount::Quantity { ticks, .. }, true) => {
                End::Value(Num::ns((*ticks)?, true))
            }
            (Amount::Duration(t), true) => End::Value(Num::ns(*t, true)),
            (Amount::Quantity { by_unit, .. }, false) => {
                let units = units?;
                let (_, m) = by_unit.iter().find(|(u, _)| &**u == units)?;
                End::Value(Num::PyFloat(*m))
            }
            (Amount::Duration(_), false) => return None,
        },
    })
}

/// A selection replayed on a coordinate, None where it cannot be.
pub fn select(
    coord: &Arc<NumericCoord>,
    sel: &Sel,
    family: Family,
    units: Option<&str>,
) -> Option<Arc<NumericCoord>> {
    let chosen = match sel {
        Sel::Range(range) => {
            let span = range.span(units)?;
            let bounds = (end(&span.lo, family), end(&span.hi, family));
            select::select_range(coord, bounds, false, None)
        }
        Sel::Samples(lo, hi) => {
            select::select_range(coord, (End::Open, End::Open), false, Some((*lo, *hi)))
        }
        Sel::Relative(lo, hi) => {
            let time = coord.is_time();
            let bounds = (
                relative_end(lo, time, units)?,
                relative_end(hi, time, units)?,
            );
            select::select_range(coord, bounds, true, None)
        }
        Sel::Opaque => return None,
    };
    match chosen.ok()? {
        (Chosen::Same, _) => Some(coord.clone()),
        (Chosen::Empty, _) => index::sliced(coord, index::Slice::new(Some(0), Some(0))).ok(),
        (Chosen::Index, Indexer::Slice(s)) => index::sliced(coord, s).ok(),
        _ => None,
    }
}

/// A coordinate's least and greatest labels as the relation holds them.
pub fn extremes(coord: &NumericCoord) -> Option<(Bound, Bound)> {
    let held = |x: Num| match x {
        Num::Time(..) => x.ns_ticks().map(Bound::Ticks),
        _ if x.is_null() => None,
        _ => Some(Bound::Num(x.cast(NumTy::F64).as_f64())),
    };
    Some((held(coord.min().ok()?)?, held(coord.max().ok()?)?))
}
