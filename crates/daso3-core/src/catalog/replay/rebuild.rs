//! The coordinate a row's untrimmed envelope states, rebuilt in the
//! coordinate core, and selections replayed on it as a loaded patch's
//! coordinate takes them.

use std::sync::Arc;

use arrow_array::Array;

use super::{Amount, Rel, Sel};
use crate::coords::build::{self, Range, Step};
use crate::coords::index;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::select::{self, Bound as End, Chosen, Indexer};
use crate::relation::defs::{Bound, Def};
use crate::relation::{CoordCol, Family, Relation};
use crate::values::{CoordDType, DType, Num, NumTy};

/// A def's envelope ends and step, as the frame states them: no step
/// unless the coordinate is one grid.
fn stated(def: &Def) -> Option<(&Bound, &Bound, &Bound)> {
    let step = def.step.as_ref().filter(|_| def.exact)?;
    Some((def.min.as_ref()?, def.max.as_ref()?, step))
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
/// None where it states none (`coord_from_row` on the untrimmed frame):
/// an exact or recorded float grid rebuilds the file's own labels.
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
        lo.number(col.family, numeric, false)?,
        hi.number(col.family, numeric, false)?,
        step.number(col.family, numeric, true)?,
    );
    if !step.truthy() {
        return None;
    }
    let ticks =
        matches!(col.family, Family::Time | Family::Dur) || numeric.is_some_and(DType::is_int);
    if let (Some(g), true) = (def.grid(), ticks) {
        let range = Range {
            start: Some(if g.num < 0 { hi } else { lo }),
            shape: Some(vec![g.count as usize]),
            terms: Some((g.num.into(), g.den.into(), g.phase.into())),
            ..Range::default()
        };
        return build::grid_coord(range, units, None).ok().map(Arc::new);
    }
    // the file's own float labels, where the row states all of them
    if let (Some(grid), Some(d)) = (def.float_grid(), numeric)
        && units == def.units.clone().filter(|u| !u.is_empty())
    {
        let dtype = Some(CoordDType::native(d.clone()));
        let coord = build::from_runs(vec![Run::Float(grid)], dtype, units.clone(), None).ok()?;
        let at = |x: crate::error::Result<Num>, y: Num| x.is_ok_and(|x| x.num_eq(y));
        if at(coord.min(), lo) && at(coord.max(), hi) {
            return Some(Arc::new(coord));
        }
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
        lo.number(col.family, None, false)?,
        hi.number(col.family, None, false)?,
        step.number(col.family, None, true)?,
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
            // a numeric coordinate takes a duration as its patch does
            (Amount::Duration(t), _) => End::Value(Num::ns(*t, true)),
            (Amount::Quantity { by_unit, .. }, false) => {
                let units = units?;
                let (_, m) = by_unit.iter().find(|(u, _)| &**u == units)?;
                End::Value(Num::PyFloat(*m))
            }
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
            let span = range.span_for(family, units)?;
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

/// Row `i`'s coordinate on `name` as the index states it, cut to the
/// row's envelope (`_row_coordinate`), where its labels are integers or
/// ticks, which the index holds exactly; None otherwise.
pub fn indexed_coord(rel: &Relation, i: usize, name: &str) -> Option<Arc<NumericCoord>> {
    let col = rel.coords_named(name).find(|c| c.held(i))?;
    let (dtype, _) = stored(col, i);
    let ticks = matches!(col.family, Family::Time | Family::Dur);
    if !ticks && !dtype.as_ref().is_some_and(DType::is_int) {
        return None;
    }
    let whole = row_coord(col, i, rel.defs.get(col.def.value(i)))?;
    let numeric = dtype.as_ref().filter(|d| d.is_int());
    let bound = |b: Option<Bound>| Some(End::Value(b?.number(col.family, numeric, false)?));
    let bounds = (bound(col.lo.get(i))?, bound(col.hi.get(i))?);
    match select::select_range(&whole, bounds, false, None).ok()? {
        (Chosen::Same, _) => Some(whole),
        (Chosen::Index, Indexer::Slice(s)) => index::sliced(&whole, s).ok(),
        _ => None,
    }
}

/// Per dimension, the `(start, stop)` samples a row keeps of an array, and
/// the array's length.
pub type Window = Vec<((i64, i64), usize)>;

/// The samples a trimmed row keeps of the array its definition describes
/// (`_stored_window`); None where a dimension is not one grid, or keeps
/// none of its samples.
pub fn stored_window(rel: &Relation, i: usize) -> Option<Window> {
    let dims = rel.rows.dims.is_valid(i).then(|| rel.rows.dims.value(i))?;
    let mut out = vec![];
    for dim in dims.split(',') {
        let col = rel.coords_named(dim).find(|c| c.held(i))?;
        let whole = row_coord(col, i, rel.defs.get(col.def.value(i)))?;
        let (dtype, _) = stored(col, i);
        let numeric = dtype.as_ref().filter(|d| d.is_int() || d.is_float());
        let bound = |b: Option<Bound>| Some(End::Value(b?.number(col.family, numeric, false)?));
        let bounds = (bound(col.lo.get(i))?, bound(col.hi.get(i))?);
        let n = whole.len().ok()?;
        let span = match select::select_range(&whole, bounds, false, None).ok()? {
            (Chosen::Same, _) => (0, n as i64),
            (Chosen::Index, Indexer::Slice(s)) => {
                let span = index::Span::of_slice(n, s.start, s.stop, s.step).ok()?;
                (span.start, span.stop)
            }
            _ => return None,
        };
        if span.0 >= span.1 {
            return None;
        }
        out.push((span, n));
    }
    Some(out)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::Defs;
    use crate::relation::codec::tests::{numeric, sample};
    use crate::values::FloatTy;
    use arrow_array::StringArray;

    /// One grid's definition: its ends and step, and its length.
    fn def(family: Family, (min, max, step): (Bound, Bound, Bound), len: i64) -> Def {
        Def {
            key: Arc::from("sum:x"),
            family,
            dtype: None,
            len: Some(len),
            units: None,
            exact: true,
            min: Some(min),
            max: Some(max),
            step: Some(step),
            terms: None,
            float: None,
            run_count: Some(1),
            direction: None,
            runs: vec![],
        }
    }

    fn nums(min: f64, max: f64, step: f64) -> (Bound, Bound, Bound) {
        (Bound::Num(min), Bound::Num(max), Bound::Num(step))
    }

    /// The coordinate a row holding `def`, stored as `dtype`, rebuilds.
    fn rebuilt(def: Def, dtype: &str) -> Option<Arc<NumericCoord>> {
        let mut defs = Defs::default();
        let family = def.family;
        let code = defs.code(def);
        let col = CoordCol::of_defs(
            Arc::from("x"),
            family,
            vec![Some(code)],
            vec![Some(Arc::from("x"))],
            vec![Some(Arc::from(dtype))],
            &defs,
        );
        row_coord(&col, 0, defs.get(code))
    }

    #[test]
    fn a_row_rebuilds_its_grid_in_its_stored_dtype_and_units() {
        let labels = |c: &NumericCoord| -> Vec<f64> {
            c.labels()
                .expect("labels")
                .nums()
                .map(Num::as_f64)
                .collect()
        };
        let narrow = rebuilt(def(Family::Num, nums(1.5, 3.5, 0.5), 5), "float32");
        let narrow = narrow.expect("a float32 grid");
        assert_eq!(narrow.num_dtype(), &DType::Float(FloatTy::F32));
        assert_eq!(labels(&narrow), [1.5, 2.0, 2.5, 3.0, 3.5]);
        let int = rebuilt(def(Family::Num, nums(10.0, 14.0, 1.0), 5), "int64");
        let int = int.expect("an integer grid");
        assert!(int.num_dtype().is_int());
        assert_eq!(labels(&int), [10.0, 11.0, 12.0, 13.0, 14.0]);
        let metres = Def {
            units: Some(Arc::from("m")),
            ..def(Family::Num, nums(-2.0, 6.0, 2.0), 5)
        };
        let metres = rebuilt(metres, "float64").expect("a grid");
        assert_eq!(metres.units.as_deref(), Some("m"));
        assert_eq!(labels(&metres), [-2.0, 0.0, 2.0, 4.0, 6.0]);
    }

    #[test]
    fn an_integer_grid_past_two_to_the_53_is_not_rebuilt() {
        // the index's float cannot have held the integer exactly
        let past = 2f64.powi(53) + 2.0;
        let def = def(Family::Num, nums(0.0, past, 2.0), 5);
        assert!(rebuilt(def, "int64").is_none());
    }

    #[test]
    fn an_exact_tick_grid_rebuilds_its_own_labels() {
        // three samples a second, which a whole-tick step cannot count
        let t0 = 1_704_153_600_000_000_000;
        let ends = (
            Bound::Ticks(t0),
            Bound::Ticks(t0 + 1_000_000_000),
            Bound::Ticks(333_333_333),
        );
        let grid = Def {
            terms: Some((1_000_000_000, 3, 0)),
            ..def(Family::Time, ends, 4)
        };
        let coord = rebuilt(grid, "datetime64[ns]").expect("a grid");
        assert_eq!(coord.len().unwrap(), 4);
        let last = Bound::Ticks(t0 + 1_000_000_000);
        assert_eq!(extremes(&coord), Some((Bound::Ticks(t0), last)));
    }

    #[test]
    fn the_index_states_integer_coordinates_exactly_and_floats_not() {
        assert!(indexed_coord(&sample(), 0, "distance").is_none());
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0, 1.0, 5)])]);
        rel.coords[0].dtype = StringArray::from(vec![Some("int64")]);
        assert!(indexed_coord(&rel, 0, "x").is_some());
    }
}
