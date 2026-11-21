//! Changing a coordinate: its length, its spacing and its labels.

use std::sync::Arc;

use crate::coords::blank::Blank;
use crate::coords::build::{Range, Step, range_coord};
use crate::coords::error::{Error, Result};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::err;
use crate::values::{Column, DType, Num, NumTy, TimeTy, TimeUnit};

/// Refuse a length that is not a non-negative integer (`_validate_new_length`).
pub fn valid_length(length: i128) -> Result<i64> {
    if length < 0 {
        return Err(err!(
            Parameter,
            "change_length requires a non-negative length, not {}.",
            length
        ));
    }
    Ok(length as i64)
}

/// The coordinate at another length, its end moved (`change_length`).
pub fn change_length(coord: &Arc<NumericCoord>, length: i128) -> Result<Arc<NumericCoord>> {
    if let Some(blank) = coord.blank_run() {
        if coord.ndim() != 1 {
            return Err(Error::coord("change_length only works on 1D coords."));
        }
        let run = Run::Blank(Blank::new(
            vec![valid_length(length)? as usize],
            blank.start,
            None,
        ));
        return Ok(Arc::new(coord.with_runs(vec![run], None)?));
    }
    let Some(grid) = coord.grid() else {
        let msg = "Coordinate type <class 'dascore.core.coords.NumericCoord'> does not implement change_length";
        return Err(Error::new(
            crate::coords::error::Kind::NotImplemented,
            msg,
            vec![],
        ));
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
            DType::Time(_) => Num::ns(1_000_000_000, true),
            _ => Num::PyInt(1),
        }
    } else {
        let mut duration = (high - low)?;
        let step = if duration.is_timedelta() {
            if let (Num::Time(_, t), true) = (duration, low.is_datetime()) {
                if matches!(t.unit, TimeUnit::Y | TimeUnit::M) {
                    let days = NumTy::Time(TimeTy {
                        delta: false,
                        unit: TimeUnit::D,
                        mult: 1,
                    });
                    duration = (high.cast(days) - low.cast(days))?;
                }
            }
            let ns = duration
                .cast(NumTy::Time(TimeTy::ns(true)))
                .cast(NumTy::I64)
                .as_f64();
            let raw = ns / (n - 1) as f64;
            Num::ns(raw.round_ties_even() as i64, true)
        } else {
            (duration / Num::PyInt(n as i128 - 1))?
        };
        if !step.gt(step.zero()) {
            return Err(Error::assertion(""));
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
pub fn shift(coord: &NumericCoord, data: &Column, step: Option<Num>) -> Result<f64> {
    let step = step
        .or(coord.step)
        .ok_or_else(|| Error::coord("A shift needs a step."))?;
    let labels = coord.labels()?;
    let ns = |x: Num| x.ns_ticks().map_or(f64::NAN, |t| t as f64);
    let moved = if data.dtype().is_time() {
        labels
            .nums()
            .zip(data.nums())
            .map(|(a, b)| (ns(a) - ns(b)).abs())
            .fold(f64::NEG_INFINITY, f64::max)
            / ns(step).abs()
    } else {
        labels
            .nums()
            .zip(data.nums())
            .map(|(a, b)| (a.as_f64() - b.as_f64()).abs())
            .fold(f64::NEG_INFINITY, f64::max)
            / step.as_f64().abs()
    };
    Ok(moved)
}
