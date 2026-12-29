//! The coordinate a row states, rebuilt in the coordinate core, and
//! selections of it as a loaded patch's coordinate takes them.

use std::sync::Arc;

use arrow_array::Array;

use super::{Amount, Rel, Sel};
use crate::coords::build::{self, Range, Snap, Step};
use crate::coords::float_grid::FloatGrid;
use crate::coords::index::{self, Span};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::select::{self, Bound as End, Chosen, Indexer};
use crate::error::Result;
use crate::relation::defs::{Bound, Def};
use crate::relation::{CoordCol, Family, Relation};
use crate::values::tolerance::{GRID_SNAP_RTOL, READ_PAD};
use crate::values::{Column, CoordDType, DType, FloatTy, Num, NumTy, TimeTy, TimeUnit};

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
/// an exact or recorded float grid rebuilds the file's own labels. Ends
/// and a falling step alone do not say how a file counts its labels.
pub fn row_coord(col: &CoordCol, i: usize, def: &Def) -> Option<Arc<NumericCoord>> {
    sized(col, i, def, false)
}

/// The coordinate row `i` states, one that falls from its greatest label
/// where `falling` (`_sized_coord`).
fn sized(col: &CoordCol, i: usize, def: &Def, falling: bool) -> Option<Arc<NumericCoord>> {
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
            shape: Some(vec![usize::try_from(g.count).ok()?]),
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
        let at = |x: Result<Num>, y: Num| x.is_ok_and(|x| x.num_eq(y));
        if at(coord.min(), lo) && at(coord.max(), hi) {
            return Some(Arc::new(coord));
        }
    }
    let (start, stop) = match step.lt(step.zero()) {
        true if !falling => return None,
        true => (hi, lo),
        false => (lo, hi),
    };
    // an integer dtype need not hold a step, nor the label one past its last
    let wide = |x: Num| match x {
        Num::Int(x, _) => Num::PyInt(x),
        x => x,
    };
    let step = wide(step);
    let stop = Some((wide(stop) + step).ok()?);
    let range = Range::new(Some(start), stop, Some(Step::Num(step)), None);
    build::range_coord(&range, units, None).ok().map(Arc::new)
}

/// The coordinate row `i` states (`row_coord`), counted as its file counts
/// it (`coord_at_stored_unit`), where the row holds times in nanoseconds;
/// None too where its dtype names no unit, or one too coarse to count the
/// step.
pub fn stored_coord(col: &CoordCol, i: usize, def: &Def) -> Option<Arc<NumericCoord>> {
    counted(row_coord(col, i, def)?, col, i)
}

fn counted(coord: Arc<NumericCoord>, col: &CoordCol, i: usize) -> Option<Arc<NumericCoord>> {
    if !coord.is_time() {
        return Some(coord);
    }
    let (Some(DType::Time(ty)), _) = stored(col, i) else {
        return None;
    };
    if ty.mult != 1 || ty.unit == TimeUnit::Generic {
        return None;
    }
    if ty == TimeTy::ns(ty.delta) {
        return Some(coord);
    }
    let start = coord.index_values(&[0]).ok()?.get(0);
    let start = start.cast(NumTy::Time(ty));
    let step = coord.step?.cast(NumTy::Time(ty.with_delta(true)));
    if !step.truthy() {
        return None;
    }
    let range = Range::new(Some(start), None, Some(Step::Num(step)), None);
    let held = build::from_shape(coord.shape.clone(), range, None, None);
    held.ok().map(Arc::new)
}

/// The labels a row holds of the coordinate in a column, or None where it
/// tells no more of them than their ends (`_known_coord`). Ticks rebuild
/// exactly, counted in the unit their file counts in; floats from the grid
/// the index records, or one that needs no rounding even in single
/// precision. A row trimmed before holds those inside its envelope.
pub fn known(rel: &Relation, column: usize, i: usize) -> Option<Arc<NumericCoord>> {
    let col = &rel.coords[column];
    let def = rel.defs.get(col.def.value(i));
    let (_, units) = stored(col, i);
    let step = col.step.get(i)?;
    if units != def.units.clone().filter(|u| !u.is_empty()) {
        return None;
    }
    let ends = (col.lo.get(i)?, col.hi.get(i)?);
    // a stretch of a coordinate of several, or one thinned, states its own step
    let own = def.exact && def.step.as_ref() == Some(&step);
    let recorded = |g: &FloatGrid| def.float_grid().is_some_and(|d| d.same(g));
    if let (false, Some(whole)) = (own, sized(col, i, def, true))
        && let [Run::Float(g)] = whole.runs()
        && recorded(g)
        && let Some(left) = thinned(&whole, [&ends.0, &ends.1], &step)
    {
        return Some(left);
    }
    let whole = match own {
        true => sized(col, i, def, true),
        false => {
            let stretch = Def {
                exact: true,
                min: Some(ends.0.clone()),
                max: Some(ends.1.clone()),
                step: Some(step),
                terms: None,
                float: None,
                ..def.clone()
            };
            sized(col, i, &stretch, true)
        }
    }?;
    let whole = counted(whole, col, i)?;
    if let ([Run::Float(g)], true) = (whole.runs(), whole.num_dtype().is_float())
        && !(recorded(g) || single(g))
    {
        return None;
    }
    if !own || (def.min.as_ref(), def.max.as_ref()) == (Some(&ends.0), Some(&ends.1)) {
        // a rounded step leads past the greatest label
        return Some(whole).filter(|x| own || extremes(x).as_ref() == Some(&ends));
    }
    // a plan's window is known only to rounding, and a tenth of a step
    // past a label is no other label
    let pad = match col.step.get(i)? {
        Bound::Num(step) => READ_PAD * step.abs(),
        _ => 0.0,
    };
    let end = |b, pad: f64| match b {
        Bound::Num(x) => Some(Bound::Num(x + pad)),
        ticks => Some(ticks),
    };
    let bounds = (
        self::end(&end(ends.0, -pad), col.family, false),
        self::end(&end(ends.1, pad), col.family, false),
    );
    let span = span_of(&whole, select::select_range(&whole, bounds, false, None))?;
    (!span.is_empty()).then(|| index::slice_runs(&whole, span).ok())?
}

/// The labels a row holds of `whole` where a selection left every n-th of
/// them, `step` apart: those from one of its ends to the other. None where
/// an end is no label of it, or n of them do not lead from one to the other.
fn thinned(
    whole: &Arc<NumericCoord>,
    ends: [&Bound; 2],
    step: &Bound,
) -> Option<Arc<NumericCoord>> {
    let (Bound::Num(step), Num::Float(own, _)) = (step, whole.step?) else {
        return None;
    };
    let first = whole.index_values(&[0]).ok()?.get(0).as_f64();
    let place = |end: &Bound| {
        let Bound::Num(x) = end else { return None };
        let at = ((x - first) / own).round() as i64;
        let label = whole.index_values(&[at]).ok()?.get(0).as_f64();
        let held = (0..whole.len().ok()? as i64).contains(&at);
        (held && (label - x).abs() <= GRID_SNAP_RTOL * own.abs()).then_some(at)
    };
    let (a, b) = (place(ends[0])?, place(ends[1])?);
    let every = (step / own).round() as i64;
    let led = every > 1 && (b - a) % every == 0;
    let span = Span {
        start: a.min(b),
        stop: a.max(b) + 1,
        step: every,
    };
    led.then(|| index::slice_runs(whole, span).ok())?
}

/// Whether a float grid's labels need no rounding even in single precision,
/// in which some of a file's float64 labels were computed.
fn single(grid: &FloatGrid) -> bool {
    let narrow = |x: Num| Num::Float(FloatTy::F32.round(x.as_f64()), FloatTy::F32);
    let (origin, step) = (narrow(grid.origin), narrow(grid.step));
    origin.num_eq(grid.origin)
        && step.num_eq(grid.step)
        && FloatGrid::plain(origin, step, grid.count).is_ok_and(|g| g.arithmetic_exact())
}

/// The positions a selection of a coordinate in order picks, None where it
/// was refused.
fn span_of(coord: &NumericCoord, chosen: Result<(Chosen, Indexer)>) -> Option<Span> {
    let n = coord.len().ok()?;
    match chosen.ok()? {
        (Chosen::Same, _) => Span::of_slice(n, None, None, None).ok(),
        (Chosen::Empty, _) => Span::of_slice(n, Some(0), Some(0), None).ok(),
        (Chosen::Index, Indexer::Slice(s)) => Span::of_slice(n, s.start, s.stop, s.step).ok(),
        _ => None,
    }
}

/// A bound of a range as the core takes it, a whole number where `whole`.
fn end(b: &Option<Bound>, family: Family, whole: bool) -> End {
    match b {
        Some(Bound::Num(x)) if whole => End::Value(Num::PyInt(*x as i128)),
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
        Rel::Offset(o) if time && o.given.is_nan() => End::Open,
        Rel::Offset(o) if time && o.given.is_infinite() => End::Value(Num::PyFloat(o.given)),
        Rel::Offset(o) => match (&o.amount, time) {
            (Amount::Number { num, .. }, false) => End::Value(Num::PyFloat(*num)),
            (Amount::Number { ticks, .. }, true) | (Amount::Quantity { ticks, .. }, true) => {
                End::Value(Num::ns((*ticks)?, true))
            }
            (Amount::Duration(t, ty), true) => {
                End::Value(Num::ns(Num::Time(*t, *ty).ns_ticks()?, true))
            }
            // a numeric coordinate takes a duration as its patch does
            (Amount::Duration(t, ty), false) => End::Value(Num::Time(*t, *ty)),
            (Amount::Quantity { by_unit, .. }, false) => {
                let units = units?;
                let (_, m) = by_unit.iter().find(|(u, _)| &**u == units)?;
                End::Value(Num::PyFloat(*m))
            }
        },
    })
}

/// The bounds a range puts on a coordinate, and whether they count from its
/// ends; None for no range, or one the coordinate cannot take.
fn bounds(sel: &Sel, family: Family, units: Option<&str>) -> Option<((End, End), bool)> {
    match sel {
        Sel::Range(range) => {
            let span = range.span_for(family, units)?;
            let [lo, hi] = span.whole;
            Some((
                (end(&span.lo, family, lo), end(&span.hi, family, hi)),
                false,
            ))
        }
        Sel::Relative(lo, hi) => {
            let time = matches!(family, Family::Time | Family::Dur);
            let (lo, hi) = (
                relative_end(lo, time, units)?,
                relative_end(hi, time, units)?,
            );
            Some(((lo, hi), true))
        }
        Sel::Samples(..) | Sel::Labels | Sel::Opaque => None,
    }
}

/// The samples of a coordinate between two positions.
pub fn sampled(coord: &Arc<NumericCoord>, range: (Option<i64>, Option<i64>)) -> Option<Span> {
    let open = (End::Open, End::Open);
    span_of(coord, select::select_range(coord, open, false, Some(range)))
}

/// The samples a selection picks of a coordinate, None where the coordinate
/// refuses it.
pub fn picked(coord: &Arc<NumericCoord>, sel: &Sel, col: &CoordCol, i: usize) -> Option<Span> {
    if let Sel::Samples(lo, hi) = sel {
        return sampled(coord, (*lo, *hi));
    }
    let (_, units) = stored(col, i);
    let (bounds, relative) = bounds(sel, col.family, units.as_deref())?;
    span_of(coord, select::select_range(coord, bounds, relative, None))
}

/// A range's bounds inside the ends of a coordinate, all that is known of
/// it (`_range_ends`): the lower past the upper where the range holds
/// nothing, and None where the bounds cannot be placed.
pub fn between(
    (lo, hi): &(Bound, Bound),
    sel: &Sel,
    col: &CoordCol,
    i: usize,
) -> Option<(Bound, Bound)> {
    let (dtype, units) = stored(col, i);
    if let (Sel::Range(range), Family::Str) = (sel, col.family) {
        let span = range.span_for(Family::Str, None)?;
        let clamped = |x: &Bound, y: &Option<Bound>, inner: fn(Bound, Bound) -> Bound| {
            inner(x.clone(), y.as_ref().unwrap_or(x).clone())
        };
        return Some((
            clamped(lo, &span.lo, Bound::max),
            clamped(hi, &span.hi, Bound::min),
        ));
    }
    let ((a, b), relative) = bounds(sel, col.family, units.as_deref())?;
    // the frame holds integers as floats, which a bound may lie between
    let dtype = dtype.filter(|d| !d.is_int());
    let number = |b: &Bound| b.number(col.family, dtype.as_ref(), false);
    let (lo, hi) = (number(lo)?, number(hi)?);
    let labels = Column::from_nums(&lo.dtype(), [lo, hi])?;
    let store = index::stored(&labels, &CoordDType::native(labels.dtype()));
    // the grid of the two, which in floats may end beside the upper one
    let ends = build::from_data(Arc::new(store), None, Snap::Exact, units, None, 2).ok()?;
    let placed = |end| {
        Some(
            select::compatible(&ends, end, relative)
                .ok()?
                .filter(|x| !x.is_null()),
        )
    };
    let (a, b) = (placed(a)?, placed(b)?);
    if let (Some(a), Some(b)) = (a, b)
        && a.gt(b)
    {
        return Some((held(a)?, held(b)?));
    }
    let a = a.map_or(lo, |a| if lo.gt(a) { lo } else { a });
    let b = b.map_or(hi, |b| if hi.lt(b) { hi } else { b });
    Some((held(a)?, held(b)?))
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
                let span = Span::of_slice(n, s.start, s.stop, s.step).ok()?;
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

/// A label as the relation holds it.
fn held(x: Num) -> Option<Bound> {
    match x {
        Num::Time(..) => x.ns_ticks().map(Bound::Ticks),
        _ if x.is_null() => None,
        _ => Some(Bound::Num(x.cast(NumTy::F64).as_f64())),
    }
}

/// A coordinate's least and greatest labels as the relation holds them.
pub fn extremes(coord: &NumericCoord) -> Option<(Bound, Bound)> {
    Some((held(coord.min().ok()?)?, held(coord.max().ok()?)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::replay::tests::{grid, row};
    use crate::relation::codec::tests::numeric;
    use crate::relation::{Bounds, Defs};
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
        held_as(def, dtype, row_coord)
    }

    fn held_as(
        def: Def,
        dtype: &str,
        of: fn(&CoordCol, usize, &Def) -> Option<Arc<NumericCoord>>,
    ) -> Option<Arc<NumericCoord>> {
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
        of(&col, 0, defs.get(code))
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
    fn a_row_in_nanoseconds_counts_as_its_file_does() {
        let t0 = 1_704_153_600_000_000_000;
        let step = 2_000_000;
        let ends = [t0, t0 + 3 * step, step].map(Bound::Ticks);
        let [min, max, step] = ends;
        let def = Def {
            terms: Some((2_000_000, 1, 0)),
            units: Some(Arc::from("s")),
            ..def(Family::Time, (min.clone(), max.clone(), step), 4)
        };
        let coord = |dtype| held_as(def.clone(), dtype, stored_coord);
        let micro = coord("datetime64[us]").expect("a grid of whole microseconds");
        assert_eq!(micro.dtype.name(), "datetime64[us]");
        assert_eq!(
            (micro.len().unwrap(), extremes(&micro)),
            (4, Some((min, max)))
        );
        // no unit, one too coarse for the step, and one of several seconds
        for dtype in ["datetime64", "datetime64[s]", "datetime64[2us]"] {
            assert!(coord(dtype).is_none(), "{dtype}");
        }
    }

    #[test]
    fn a_row_tells_the_labels_its_definition_holds_exactly() {
        let told = |step: f64, dtype: &str, units: Option<&str>| {
            let mut rel = numeric(&[(1, 0, &[("x", 0.0, 4.0 * step, step, 5)])]);
            rel.coords[0].dtype = StringArray::from(vec![dtype]);
            rel.coords[0].units = StringArray::from(vec![units]);
            known(&rel, 0, 0).is_some()
        };
        assert!(told(1.0, "int64", None) && told(0.5, "float64", None));
        // floats known to their rounding, and labels stated in other units
        assert!(!told(0.1, "float64", None) && !told(1.0, "int64", Some("m")));
        // every second label, by the row's own step, unless that is rounded
        let mut rel = numeric(&[(1, 0, &[("x", 0.0, 9.0, 1.0, 10)])]);
        let nums = |lo: f64, hi: f64| (Bound::Num(lo), Bound::Num(hi));
        for (hi, held) in [(8.0, Some(5)), (9.0, None)] {
            rel.coords[0].restate_ends(&[(0, nums(0.0, hi))]);
            rel.coords[0].step = Bounds::of(Family::Num, [Some(Bound::Num(2.0))]);
            assert_eq!(known(&rel, 0, 0).map(|x| x.len().unwrap()), held);
        }
    }

    #[test]
    fn a_thinned_row_tells_every_nth_label_of_the_recorded_grid() {
        let mut rel = row(vec![("x", grid(0.0, 0.1, 13))]);
        let whole = known(&rel, 0, 0).expect("the recorded labels");
        let label = |k: i64| whole.index_values(&[k]).expect("a label").get(0).as_f64();
        let nums = |lo: f64, hi: f64| (Bound::Num(lo), Bound::Num(hi));
        for (every, first, last, held) in [(2, 3, 9, 4), (3, 1, 10, 4), (4, 0, 12, 4)] {
            let step = Bound::Num(0.1 * f64::from(every));
            rel.coords[0].step = Bounds::of(Family::Num, [Some(step)]);
            rel.coords[0].restate_ends(&[(0, nums(label(first), label(last)))]);
            let left = known(&rel, 0, 0).expect("the labels left");
            let at: Vec<i64> = (0..held).map(|k| first + k * i64::from(every)).collect();
            let of = whole.index_values(&at).expect("labels");
            let told: Vec<f64> = left
                .labels()
                .expect("labels")
                .nums()
                .map(Num::as_f64)
                .collect();
            assert_eq!(told, of.nums().map(Num::as_f64).collect::<Vec<_>>());
        }
        // ends which are no labels, past the last, or no whole steps apart
        for (lo, hi) in [(0.05, 0.85), (0.4, 1.6), (0.0, label(7))] {
            rel.coords[0].restate_ends(&[(0, nums(lo, hi))]);
            assert!(known(&rel, 0, 0).is_none(), "{lo} to {hi}");
        }
    }
}
