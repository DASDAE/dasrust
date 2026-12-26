//! How a dimension is sampled, as dascore reads it: its rate, its step or
//! labels as numbers, and what is said of one sampled otherwise.

use dasrust_core::coords::Coord;
use dasrust_core::coords::exact_grid::ExactGrid;
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::run::Run;
use dasrust_core::error::Kind;
use dasrust_core::manager::CoordManager;
use dasrust_core::values::text::{py_float, py_list};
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
        return Err(refused(Kind::CoordData, uneven(dim, coord, caller)?));
    };
    Ok(match step {
        Num::Float(x, FloatTy::F32) => Rate {
            hertz: f64::from(1.0 / x as f32),
            single: true,
        },
        _ => Rate {
            hertz: 1.0 / spacing(held, step)?,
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

/// A step as a message shows it.
pub(super) fn step_shown(coord: &Coord) -> Result<String> {
    let step = coord.numeric().and_then(|c| c.step);
    Ok(match step {
        Some(step) if step.is_time() => format!("{} s", py_float(seconds(step)?)),
        Some(step) if step.is_int() => (step.int_value().unwrap_or(0)).to_string(),
        Some(step) => py_float(step.as_f64()),
        None => "None".into(),
    })
}

/// What lies between the samples along a dimension, or their labels.
pub(super) enum Spaced {
    /// One step; whether numpy computes float32 data in float64 with it, as
    /// it does with a duration's.
    Step(f64, bool),
    /// Labels of their own, whole numbers and times (in seconds) counted from
    /// the first, as float64 holds neither to the last digit.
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
        false => Err(refused(Kind::Coord, uneven(dim, coord, caller)?)),
    }
}

/// `_refuse_segments`: a dimension of several segments has gaps `caller`
/// would compute across.
pub(super) fn unsegmented(coords: &CoordManager, dim: &str, caller: &str) -> Result<()> {
    let coord = coord(coords, dim)?;
    match coord.numeric().is_some_and(|c| c.runs_count() > 1) {
        true => Err(refused(Kind::Coord, uneven(dim, coord, caller)?)),
        false => Ok(()),
    }
}

/// `_get_dx_or_spacing_and_axes` of one dimension, refused where its labels
/// are in no order.
pub(super) fn spaced(coords: &CoordManager, dim: &str) -> Result<Spaced> {
    let coord = coord(coords, dim)?;
    if !(coord.sorted()? || coord.reverse_sorted()?) {
        let message =
            format!("Coordinate {dim} is not sorted as required by _get_dx_or_spacing_and_axes");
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

/// The step of a coordinate as a number, seconds along times: those of its
/// grid, whose fractions of a nanosecond the step it shows is cut of, as is
/// the one dascore reckons with.
fn spacing(coord: &NumericCoord, step: Num) -> Result<f64> {
    let shown = seconds(step)?;
    Ok(match coord.grid() {
        Some(Run::Exact(grid)) if coord.is_time() => grid.step_exact(coord.num_dtype()).to_f64(),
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

/// `_uneven_message`: why a coordinate is not evenly sampled, and what
/// makes it so.
fn uneven(dim: &str, coord: &Coord, caller: &str) -> Result<String> {
    let count = coord.numeric().map_or(1, |c| c.runs_count());
    let snap = "Patch.snap_coords to put the labels on a grid";
    let split = ", Patch.split_gaps to split at them";
    let (why, fix) = match coord.numeric().filter(|_| count > 1) {
        None => ("it has no step".to_string(), snap.to_string()),
        Some(coord) => {
            let on_grids = coord.segments()?.iter().all(|s| s.step.is_some());
            let fix = match on_grids {
                true => format!("Patch.fill_gaps to fill gaps{split}, or {snap}"),
                false => format!("{snap}{split}"),
            };
            (format!("it has {count} segments"), fix)
        }
    };
    Ok(format!(
        "Coordinate {dim} is not evenly sampled as required by {caller}: {why}. Use {fix}."
    ))
}
