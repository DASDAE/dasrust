//! The sampling rate along a dimension, as dascore reads it.

use dasrust_core::coords::Coord;
use dasrust_core::error::Kind;
use dasrust_core::manager::CoordManager;
use dasrust_core::values::{FloatTy, Num};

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
    let step = coord
        .numeric()
        .filter(|c| c.evenly_sampled())
        .and_then(|c| c.step)
        .filter(|step| !step.is_null());
    let Some(step) = step else {
        return Err(refused(Kind::CoordData, uneven(dim, coord, caller)?));
    };
    Ok(match step {
        Num::Float(x, FloatTy::F32) => Rate {
            hertz: f64::from(1.0 / x as f32),
            single: true,
        },
        _ => Rate {
            hertz: 1.0 / seconds(step)?,
            single: false,
        },
    })
}

/// A step as a number: a duration in seconds, any other as it is.
fn seconds(step: Num) -> Result<f64> {
    if !step.is_time() {
        return Ok(step.as_f64());
    }
    match step.ns_ticks() {
        Some(ns) => Ok(ns as f64 / 1e9),
        None => Err(refused(Kind::Overflow, "A step past i64 nanoseconds.")),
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
