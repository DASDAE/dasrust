//! Even labels read on past their ends: those of padded data, as dascore's
//! `Pad` makes them, and those about a zero.

use std::sync::Arc;

use dasrust_core::coords::build::{Range, Step, range_coord};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::{Coord, change};
use dasrust_core::kernels::spectral::fast_length;
use dasrust_core::manager::CoordManager;
use dasrust_core::values::Num;

use super::interpolate::numbers;
use crate::coords::MAX_INDEX_RUNS;
use crate::error::Result;

/// The samples each dimension lacks of a length its transform is quick at
/// (`pad(dim="fft")`).
pub(super) fn extra(coords: &CoordManager, dims: &[String]) -> Result<Vec<usize>> {
    let lacking = |dim: &String| {
        let n = coords.coord(dim)?.length()?;
        Ok(fast_length(n) - n)
    };
    dims.iter().map(lacking).collect()
}

/// The evenly spaced labels of a dimension, `more` of them past its end.
pub(super) fn extended(coords: &CoordManager, dim: &str, more: usize) -> Result<Coord> {
    if more == 0 {
        return Ok(coords.coord(dim)?.clone());
    }
    let grid = gridded(numbers(coords.coord(dim)?, dim)?)?;
    // the grid read on, not laid out anew: its labels stay the same bits
    let run = grid.runs()[0].grid_sliced(0, 1, (grid.len()? + more) as i64)?;
    Ok(Arc::new(grid.with_runs(vec![run], None)?).into())
}

/// `count` labels `apart` from one another, `before` of them before `zero`,
/// which is there: each is a whole number of times as far from it.
pub(super) fn about_zero(
    zero: Num,
    apart: Step,
    before: usize,
    count: usize,
    units: Option<Arc<str>>,
) -> Result<Coord> {
    let range = Range {
        start: Some(zero),
        step: Some(apart),
        shape: Some(vec![count]),
        ..Range::default()
    };
    let after = range_coord(&range, units, None)?;
    let run = after.runs()[0].grid_sliced(-(before as i64), 1, count as i64)?;
    Ok(Arc::new(after.with_runs(vec![run], None)?).into())
}

/// A coordinate of evenly spaced labels as the grid they lie on.
pub(super) fn gridded(coord: &Arc<NumericCoord>) -> Result<Arc<NumericCoord>> {
    match coord.grid() {
        Some(_) => Ok(coord.clone()),
        None => Ok(change::snap(coord, None, None, false, MAX_INDEX_RUNS)?),
    }
}
