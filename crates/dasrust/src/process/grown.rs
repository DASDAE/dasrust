//! The labels of dimensions read on past their end, as dascore's `Pad`
//! makes those of padded data.

use std::sync::Arc;

use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::{Coord, change};
use dasrust_core::kernels::spectral::fast_length;
use dasrust_core::manager::CoordManager;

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

/// A coordinate of evenly spaced labels as the grid they lie on.
pub(super) fn gridded(coord: &Arc<NumericCoord>) -> Result<Arc<NumericCoord>> {
    match coord.grid() {
        Some(_) => Ok(coord.clone()),
        None => Ok(change::snap(coord, None, None, false, MAX_INDEX_RUNS)?),
    }
}
