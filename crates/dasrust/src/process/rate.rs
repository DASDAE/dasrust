//! How a dimension is sampled, as dascore reads it: its rate, its step or
//! labels as numbers, and what is said of one sampled otherwise.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::exact_grid::ExactGrid;
use dasrust_core::coords::index::{Slice, sliced};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::run::Run;
use dasrust_core::error::Kind;
use dasrust_core::manager::CoordManager;
use dasrust_core::values::text::py_list;
use dasrust_core::values::{FloatTy, Frac, Num};

use super::interpolate::numbers;
use super::refused;
use crate::error::Result;

/// Samples along a dimension in one of its units, or in a second where its
/// labels are times.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rate {
    pub(super) hertz: f64,
    /// Whether dascore reckons with it in float32, as numpy does with a
    /// float32 coordinate's step.
    pub(super) single: bool,
}

impl Rate {
    /// A number as dascore reckons with it beside the rate.
    pub(super) fn round(&self, x: f64) -> f64 {
        match self.single {
            true => f64::from(x as f32),
            false => x,
        }
    }
}

/// `get_dim_sampling_rate`: refused where the dimension's labels are not
/// evenly spaced, which `caller` asks.
pub(super) fn sampling_rate(coords: &CoordManager, dim: &str, caller: &str) -> Result<Rate> {
    let coord = coords.coord(dim)?;
    let held = coord.numeric().filter(|c| c.evenly_sampled());
    let step = held.and_then(|c| c.step.filter(|step| !step.is_null()));
    let (Some(held), Some(step)) = (held, step) else {
        return Err(refused(Kind::CoordData, uneven(dim, coord, caller)));
    };
    Ok(match step {
        Num::Float(x, FloatTy::F32) => Rate {
            hertz: f64::from(1.0 / x as f32),
            single: true,
        },
        // dascore's own rounds a step of whole numbers too, and is followed
        step if held.is_time() => Rate {
            hertz: 1.0 / spacing(held, step)?,
            single: false,
        },
        step => Rate {
            hertz: 1.0 / seconds(step)?,
            single: false,
        },
    })
}

/// The grid of times whose step is no whole number of nanoseconds; dascore
/// reckons with one cut to whole ones there.
pub(super) fn fractional(coord: &NumericCoord) -> Option<&ExactGrid> {
    let (Some(Run::Exact(grid)), true) = (coord.grid(), coord.is_time()) else {
        return None;
    };
    let shown = coord.step?.ns_ticks().map(|ns| Frac::int(ns.into()));
    (shown != Some(grid.step_ticks())).then_some(grid)
}

/// What lies between the samples along a dimension, or their labels.
pub(super) enum Spaced {
    /// One step; whether numpy computes float32 data in float64 with it, as
    /// it does with a duration's.
    Step(f64, bool),
    /// Labels of their own, times in seconds. Whole numbers and datetimes are
    /// counted from the first, as float64 holds neither to the last digit;
    /// durations are not.
    Labels(Vec<f64>),
}

/// `Patch.get_coord`.
fn coord<'a>(coords: &'a CoordManager, dim: &str) -> Result<&'a Coord> {
    if coords.entry(dim).is_none() {
        let mut held = coords.names();
        held.sort();
        let held = py_list(&held);
        let message = format!("Coordinate '{dim}' not found in Patch coordinates: {held}");
        return Err(refused(Kind::Coord, message));
    }
    Ok(coords.coord(dim)?)
}

/// `Patch.get_coord(dim, require_evenly_sampled=True)`, which `caller`
/// asks.
pub(super) fn even(coords: &CoordManager, dim: &str, caller: &str) -> Result<()> {
    let coord = coord(coords, dim)?;
    match coord.numeric().is_some_and(|c| c.evenly_sampled()) {
        true => Ok(()),
        false => Err(refused(Kind::Coord, uneven(dim, coord, caller))),
    }
}

/// The labels in the other order.
pub(super) fn turned(coord: &Arc<NumericCoord>) -> Result<Arc<NumericCoord>> {
    let back = Slice {
        step: Some(-1),
        ..Slice::ALL
    };
    Ok(sliced(coord, back)?)
}

/// `_refuse_segments`: `caller` would compute across the segments of a
/// dimension that has several.
pub(super) fn unsegmented(coords: &CoordManager, dim: &str, caller: &str) -> Result<()> {
    let count = segments(coord(coords, dim)?);
    if count > 1 {
        let message = format!(
            "{caller} does not cross from one of the {count} segments of {dim} to the next. \
             Select one of them, or put the samples on an even grid with interpolate."
        );
        return Err(refused(Kind::Coord, message));
    }
    Ok(())
}

fn segments(coord: &Coord) -> usize {
    coord.numeric().map_or(1, |c| c.runs_count())
}

/// `_get_dx_or_spacing_and_axes` of one dimension, refused where its labels
/// are in no order.
pub(super) fn spaced(coords: &CoordManager, dim: &str) -> Result<Spaced> {
    let coord = coord(coords, dim)?;
    if !(coord.sorted()? || coord.reverse_sorted()?) {
        let message = format!(
            "Coordinate {dim} is not sorted. Put the samples in the order of its labels first."
        );
        return Err(refused(Kind::Coord, message));
    }
    let held = numbers(coord, dim)?;
    if let Some(step) = held.step.filter(|_| held.evenly_sampled()) {
        return Ok(Spaced::Step(spacing(held, step)?, step.is_time()));
    }
    let labels = held.labels()?;
    let first = labels.get_or_zero();
    let offsets = labels.nums().map(|label| match label.int_value() {
        Some(at) => Ok((at - first.int_value().unwrap_or(0)) as f64),
        None if label.is_datetime() => seconds((label - first)?),
        None => seconds(label),
    });
    Ok(Spaced::Labels(offsets.collect::<Result<_>>()?))
}

/// The step of a coordinate as a number, seconds along times: that of its
/// grid, of which the step it shows is cut to a whole tick, a nanosecond or
/// one (`_exact_step`).
pub(super) fn spacing(coord: &NumericCoord, step: Num) -> Result<f64> {
    let shown = seconds(step)?;
    Ok(match coord.grid() {
        Some(Run::Exact(grid)) => grid.step_exact(coord.num_dtype()).to_f64(),
        _ => shown,
    })
}

/// A step as a number: a duration in seconds, as numpy divides it by one,
/// and any other as it is.
pub(super) fn seconds(step: Num) -> Result<f64> {
    const SECOND: i128 = 1_000_000_000_000_000_000;
    let Num::Time(ticks, ty) = step else {
        return Ok(step.as_f64());
    };
    if step.is_null() {
        return Ok(f64::NAN);
    }
    let units = i128::from(ticks) * i128::from(ty.mult);
    match ty.unit.attos() {
        Some(attos) if attos >= SECOND => Ok((units * (attos / SECOND)) as f64),
        Some(attos) => Ok(units as f64 / (SECOND / attos) as f64),
        None => {
            let message = format!("A duration in {} is no seconds.", ty.unit_text());
            Err(refused(Kind::Type, message))
        }
    }
}

/// Why a coordinate is not evenly sampled, and what to do about it.
fn uneven(dim: &str, coord: &Coord, caller: &str) -> String {
    if coord.numeric().is_none() {
        return format!(
            "Coordinate {dim} is not evenly sampled as required by {caller}: its labels are text."
        );
    }
    let (why, fix) = match segments(coord) {
        1 => ("no step".to_string(), "Put"),
        count => (format!("{count} segments"), "Select one of them, or put"),
    };
    format!(
        "Coordinate {dim} is not evenly sampled as required by {caller}: it has {why}. {fix} the \
         samples on an even grid with interpolate."
    )
}
