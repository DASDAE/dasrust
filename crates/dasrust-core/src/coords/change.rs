//! Changing a coordinate: its length, its spacing and its labels.

use std::sync::Arc;

use crate::coords::blank::Blank;
use crate::coords::build::{Range, Step, range_coord};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::err;
use crate::error::{Error, Kind, Result};
use crate::values::tolerance::NS_PER_S;
use crate::values::{Column, DType, Frac, Num, NumTy, TimeTy, TimeUnit};

/// Refuse a length that is not a non-negative integer (`_validate_new_length`).
fn valid_length(length: i128) -> Result<i64> {
    if length < 0 {
        return Err(err!(
            Parameter,
            "change_length requires a non-negative length, not {}.",
            length
        ));
    }
    // a length past an index is refused, as one is when built
    i64::try_from(length)
        .map_err(|_| Error::overflow("cannot fit 'int' into an index-sized integer"))
}

/// The coordinate at another length, its end moved (`change_length`).
pub fn change_length(coord: &Arc<NumericCoord>, length: i128) -> Result<Arc<NumericCoord>> {
    if let Some(blank) = coord.blank_run() {
        if coord.ndim() != 1 {
            return Err(Error::coord("change_length only works on 1D coords."));
        }
        let length = valid_length(length)? as usize;
        if length == coord.len()? {
            return Ok(coord.clone());
        }
        let run = Run::Blank(Blank::new(vec![length], blank.start, None));
        return Ok(Arc::new(coord.with_runs(vec![run], None)?));
    }
    let Some(grid) = coord.grid() else {
        let msg = "Coordinate type <class 'dascore.core.coords.NumericCoord'> does not implement change_length";
        return Err(Error::new(Kind::NotImplemented, msg, vec![]));
    };
    let length = valid_length(length)?;
    if coord.len()? as i64 == length {
        return Ok(coord.clone());
    }
    let run = grid.grid_resized(length, coord.num_dtype())?;
    Ok(Arc::new(coord.with_runs(vec![run], None)?))
}

/// The labels spread evenly from the min to the max, as released (`_spread`).
pub fn spread(coord: &NumericCoord) -> Result<Arc<NumericCoord>> {
    let (low, high) = (coord.min()?, coord.max()?);
    let n = coord.len()?;
    let mut step = if n == 1 {
        // one in the coordinate's own units: a second for time
        match coord.num_dtype() {
            DType::Time(_) => Num::ns(NS_PER_S as i64, true),
            _ => Num::PyInt(1),
        }
    } else {
        let mut duration = (high - low)?;
        let (step, small) = if duration.is_timedelta() {
            if let (Num::Time(_, t), true) = (duration, low.is_datetime())
                && matches!(t.unit, TimeUnit::Y | TimeUnit::M)
            {
                let days = NumTy::Time(TimeTy {
                    delta: false,
                    unit: TimeUnit::D,
                    mult: 1,
                });
                duration = (high.cast(days) - low.cast(days))?;
            }
            // a span nanoseconds cannot hold is refused, as `to_int` refuses it
            if let Num::Time(ticks, t) = duration {
                crate::coords::exact_grid::ns_of(ticks, t, duration)?;
            }
            let ns = duration
                .cast(NumTy::Time(TimeTy::ns(true)))
                .cast(NumTy::I64)
                .as_f64();
            let raw = (ns / (n as f64 - 1.0)).round_ties_even();
            // int(np.round(raw)) then np.timedelta64(.., "ns"), as Python refuses
            if raw.is_nan() {
                return Err(crate::err!(Value, "cannot convert float NaN to integer"));
            }
            if !(-9.223_372_036_854_775e18..9.223_372_036_854_775e18).contains(&raw) {
                return Err(crate::err!(Overflow, "int too big to convert"));
            }
            // judged before rounding: a step is a whole tick
            (Num::ns(raw as i64, true), ns / (n as f64 - 1.0) < 1.0)
        } else {
            let step = (duration / Num::PyInt(n as i128 - 1))?;
            (step, !step.gt(step.zero()))
        };
        if small {
            return Err(err!(
                Coord,
                "The labels span {}, too little to spread {} samples over evenly, so no step can be inferred to snap them.",
                duration,
                n
            ));
        }
        step
    };
    let (start, stop) = if coord.reverse_sorted()? {
        step = -step;
        (high, (low + step)?)
    } else {
        (low, (high + step)?)
    };
    let range = Range::new(Some(start), Some(stop), Some(Step::Num(step)), None);
    let out = Arc::new(range_coord(&range, coord.units.clone(), None)?);
    change_length(&out, n as i128)
}

/// The furthest a coordinate's label sits from these labels, in steps
/// (`_shift`).
/// `np.max`'s step: a NaN on either side wins.
fn nan_max(most: f64, x: f64) -> f64 {
    if most.is_nan() || x.is_nan() {
        f64::NAN
    } else {
        most.max(x)
    }
}

pub fn shift(
    coord: &NumericCoord,
    data: &Column,
    shape_of: &[usize],
    step: Option<Num>,
) -> Result<f64> {
    let step = step
        .or(coord.step)
        .ok_or_else(|| Error::coord("A shift needs a step."))?;
    let labels = coord.labels()?;
    if labels.len() != data.len() {
        let shape = |s: &[usize]| {
            let inner: Vec<String> = s.iter().map(usize::to_string).collect();
            if s.len() == 1 {
                format!("({},)", inner[0])
            } else {
                format!("({})", inner.join(","))
            }
        };
        let (a, b) = (shape(&coord.shape), shape(shape_of));
        return Err(Error::value(format!(
            "operands could not be broadcast together with shapes {a} {b} "
        )));
    }
    // to_int gives int64 nanoseconds, whose difference wraps as numpy's does
    let moved = if let DType::Time(t) = data.dtype() {
        let ns = DType::Time(TimeTy::ns(t.delta));
        let ticks = |c: &Column| match c.cast(&ns) {
            Some(Column::Time(v, _)) => v.to_vec(),
            _ => vec![i64::MIN; c.len()],
        };
        let most = ticks(labels)
            .into_iter()
            .zip(ticks(data))
            .map(|(a, b)| a.wrapping_sub(b).wrapping_abs() as f64)
            .fold(f64::NEG_INFINITY, nan_max);
        most / (step.ns_ticks().unwrap_or(i64::MIN) as f64).abs()
    } else {
        let (a, b) = (labels.f64_values(), data.f64_values());
        let most = a
            .iter()
            .zip(b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(f64::NEG_INFINITY, nan_max);
        most / step.as_f64().abs()
    };
    Ok(moved)
}

/// Every label moved by `delta`; the runs move with them (`_shifted`).
pub fn shifted(coord: &NumericCoord, delta: Num) -> Result<Arc<NumericCoord>> {
    let dtype = coord.num_dtype();
    let mut runs = vec![];
    let mut exact = false;
    for run in coord.runs() {
        runs.push(match run {
            Run::Blank(_) => return Err(Error::assertion("")),
            Run::Labels(w) => {
                let labels = coord.run_labels(run, None)?;
                let moved = add_scalar(&labels, delta)?;
                let dtype = crate::values::CoordDType::native(moved.dtype());
                let store = crate::coords::index::stored_shaped(&moved, &dtype, w.shape());
                Run::Labels(crate::coords::window::Window::whole(Arc::new(store)))
            }
            Run::Exact(g) => {
                exact = true;
                let tick = crate::coords::exact_grid::to_tick(delta)?;
                Run::Exact(crate::coords::exact_grid::ExactGrid {
                    origin: g.origin + tick,
                    ..*g
                })
            }
            Run::Float(g) => {
                let start = (g.labels(&[0], dtype)?.get(0) + delta)?;
                Run::Float(crate::coords::float_grid::FloatGrid::plain(
                    start,
                    g.step()?,
                    g.count,
                )?)
            }
        });
    }
    // a shift off the dtype states the labels it lands on, not the ones it left
    let dtype = if exact {
        coord.dtype.clone()
    } else {
        crate::values::CoordDType::native((coord.min()? + delta)?.dtype())
    };
    Ok(Arc::new(coord.with_runs(runs, Some(dtype))?))
}

/// `labels + delta`, as numpy adds a scalar to an array.
fn add_scalar(labels: &Column, delta: Num) -> Result<Column> {
    let mut values = vec![];
    for v in labels.nums() {
        values.push((v + delta)?);
    }
    let dtype = match values.first() {
        Some(v) => v.dtype(),
        None => (labels.get_or_zero() + delta)?.dtype(),
    };
    Column::from_nums(&dtype, values).ok_or_else(|| Error::coord("shifted labels are numbers"))
}

/// What an update of a grid's limits gives (`_range_limits`), and of other
/// coordinates' (`update_limits`), before any `new(**kwargs)`.
pub fn update_limits(
    coord: &Arc<NumericCoord>,
    min: Option<Num>,
    max: Option<Num>,
    step: Option<Step>,
) -> Result<Arc<NumericCoord>> {
    if coord.is_blank() {
        return Err(Error::assertion("a blank's limits update through new"));
    }
    if let Some(grid) = coord.grid() {
        return range_limits(coord, grid, min, max, step);
    }
    if coord.runs_count() > 1 && min.is_some() && max.is_some() {
        return Err(Error::parameter(
            "Cannot specify both min and max in update_limits.",
        ));
    }
    if [min.is_some(), max.is_some(), step.is_some()]
        .iter()
        .filter(|x| **x)
        .count()
        > 1
    {
        return Err(Error::value(
            "At most one parameter can be specified in update_limits.",
        ));
    }
    let stated = step.filter(|s| !matches!(s, Step::Num(n) if n.is_null()));
    if let Some(step) = stated
        && coord.len()? > 0
    {
        if coord.runs_count() > 1 {
            let msg = "A coordinate of several segments has no single step; use fill_gaps or snap_coords to put it on one grid first.";
            return Err(Error::parameter(msg));
        }
        let snapped = spread(coord)?;
        return update_limits(&snapped, None, None, Some(step));
    }
    if let Some(min) = min {
        return shifted(coord, (min - coord.min()?)?);
    }
    if let Some(max) = max {
        return shifted(coord, (max - coord.max()?)?);
    }
    Ok(coord.clone())
}

fn range_limits(
    coord: &Arc<NumericCoord>,
    grid: &Run,
    min: Option<Num>,
    max: Option<Num>,
    step: Option<Step>,
) -> Result<Arc<NumericCoord>> {
    if min.is_some() && max.is_some() && step.is_some() {
        return Err(Error::value(
            "At most two parameters can be specified in update_limits.",
        ));
    }
    let n = coord.len()? as i128;
    if let (Some(low), Some(high)) = (min, max) {
        // min is the new start, max the new exclusive stop; the count is
        // kept, and a spacing below one tick becomes floats
        let span = if matches!(grid, Run::Exact(_)) {
            crate::coords::exact_grid::to_tick(high)? - crate::coords::exact_grid::to_tick(low)?
        } else {
            0
        };
        if n == 0 {
            // Python's Fraction of a span over no samples
            let template = "Fraction({}, 0)";
            return Err(Error::new(Kind::ZeroDivision, template, vec![span.into()]));
        }
        let frac = Frac::new(span, n);
        if frac.abs() >= Frac::int(1) {
            let start = crate::coords::exact_grid::to_tick(low)?;
            let new = crate::coords::exact_grid::ExactGrid::new(
                start, frac.num, frac.den, n as i64, 0, 0,
            )?;
            return Ok(Arc::new(coord.with_runs(vec![Run::Exact(new)], None)?));
        }
        let new_step = ((high - low)? / Num::PyInt(n))?;
        let range = Range::new(Some(low), Some(high), Some(Step::Num(new_step)), None);
        return Ok(Arc::new(range_coord(&range, coord.units.clone(), None)?));
    }
    let mut out = coord.clone();
    if let Some(step) = step {
        out = with_step(coord, grid, step)?;
    }
    if let Some(low) = min {
        out = shifted(&out, (low - out.min()?)?)?;
    }
    if let Some(high) = max {
        out = shifted(&out, (high - out.max()?)?)?;
    }
    Ok(out)
}

/// The same start and count on a new cadence (`_with_step`).
fn with_step(coord: &NumericCoord, grid: &Run, step: Step) -> Result<Arc<NumericCoord>> {
    let start = grid.grid_labels(&[0], coord.num_dtype())?.get(0);
    let range = Range::new(Some(start), None, Some(step), None);
    let out =
        crate::coords::build::from_shape(coord.shape.clone(), range, coord.units.clone(), None)?;
    Ok(Arc::new(out))
}

/// `snap(step, max_shift, warn)`: the labels spread evenly, or placed on a
/// step's grid; refusing a move past `max_shift` steps, warning past one,
/// and labels of several axes.
pub fn snap(
    coord: &Arc<NumericCoord>,
    step: Option<Num>,
    max_shift: Option<Num>,
    warn: bool,
    limit: usize,
) -> Result<Arc<NumericCoord>> {
    if coord.is_blank() || (coord.grid().is_some() && step.is_none()) {
        return Ok(coord.clone());
    }
    if coord.ndim() != 1 {
        return Err(crate::err!(Coord, "snap only works on 1D coords."));
    }
    let out = match step {
        None => spread(coord)?,
        Some(step) => on_step(coord, step, limit)?,
    };
    if coord.len()? < 2 || (max_shift.is_none() && !warn) {
        return Ok(out);
    }
    let values = coord.labels()?;
    let moved = shift(&out, values, &coord.shape, step.or(out.step))?;
    if let Some(most) = max_shift
        && Num::PyFloat(moved).gt(most)
    {
        let msg = "Snapping would move labels by up to {:.3g} steps, more than max_shift ({}).";
        return Err(crate::err!(Coord, msg, moved, most));
    }
    if warn && moved > 1.0 {
        let msg = "Snapping moved labels by up to {:.3g} steps; a gap in them is spread over the grid. Use fill_gaps to keep it.";
        crate::error::warn(crate::error::Warning {
            category: crate::error::Category::User,
            template: msg.into(),
            args: vec![moved.into()],
        });
    }
    Ok(out)
}

/// Every label at the nearest position of a step's grid through the first
/// (`_on_step`), in segments up to `limit` (`max_index_runs`).
fn on_step(coord: &NumericCoord, step: Num, limit: usize) -> Result<Arc<NumericCoord>> {
    let values = coord.labels()?;
    let magnitude = step.abs();
    let step = if coord.direction()? >= 0 {
        magnitude
    } else {
        -magnitude
    };
    if values.is_empty() {
        return Err(crate::err!(
            Index,
            "index 0 is out of bounds for axis 0 with size 0"
        ));
    }
    let first = values.get(0);
    let mut positions = vec![];
    for v in values.nums() {
        let ratio = ((v - first)? / step)?;
        let ratio = ratio.cast(NumTy::PyFloat).as_f64().round_ties_even();
        positions.push(Num::f64(ratio).cast(NumTy::I64));
    }
    if positions.windows(2).any(|w| w[0].num_eq(w[1])) {
        return Err(crate::err!(
            Coord,
            "Two labels snap onto one position of a grid of step {}.",
            step
        ));
    }
    let mut placed = vec![];
    for p in positions {
        placed.push(((p * step)? + first)?);
    }
    let dtype = placed[0].dtype();
    let column = Column::from_nums(&dtype, placed)
        .ok_or_else(|| Error::coord("snapped labels are numbers"))?;
    let store = Arc::new(crate::coords::index::stored(
        &column,
        &crate::values::CoordDType::native(dtype),
    ));
    crate::coords::build::from_data(
        store,
        Some(Step::Num(step)),
        crate::coords::build::Snap::Exact,
        coord.units.clone(),
        None,
        limit,
    )
}

/// The coordinate with other units set, not converted (`set_units`).
pub fn with_units(coord: &NumericCoord, units: Option<Arc<str>>) -> Result<Arc<NumericCoord>> {
    let out = NumericCoord::new(
        coord.runs().to_vec(),
        Some(coord.dtype.clone()),
        units,
        coord.step,
    )?;
    Ok(Arc::new(out.stating(coord.fraction_step)?))
}
