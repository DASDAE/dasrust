//! The coordinates of data padded at the ends of its dimensions, as
//! dascore's `Pad` makes them.

use std::sync::Arc;

use dasrust_core::coords::build::labelled;
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::string::StringCoord;
use dasrust_core::coords::{Coord, change};
use dasrust_core::kernels::spectral::fast_length;
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::reshape::nested;
use dasrust_core::manager::update::{Update, update};
use dasrust_core::values::{Column, DType, Num, Store, TimeTy};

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

/// The coordinates with the evenly spaced labels of each dimension carried
/// on past its end by as many samples, and what rides it blank there. A
/// coordinate of several dimensions is dropped: no transform keeps one.
pub(super) fn extended(
    coords: &CoordManager,
    dims: &[String],
    extra: &[usize],
) -> Result<CoordManager> {
    let mut change = Update::default();
    let longer: Vec<(&String, usize)> = (dims.iter().zip(extra.iter().copied()))
        .filter(|(_, more)| *more > 0)
        .collect();
    if longer.is_empty() {
        return Ok(coords.clone());
    }
    for (dim, more) in &longer {
        let grid = gridded(numbers(coords.coord(dim)?, dim)?)?;
        // the grid read on, not laid out anew: its labels stay the same bits
        let run = grid.runs()[0].grid_sliced(0, 1, (grid.len()? + more) as i64)?;
        let made = Arc::new(grid.with_runs(vec![run], None)?);
        let made = nested(dim, vec![dim.to_string()], Coord::Numeric(made));
        change.adds.push(made);
        change.grid.push(dim.to_string());
    }
    for entry in &coords.entries {
        let on = |(dim, _): &&(&String, usize)| entry.dims.contains(dim) && entry.name != **dim;
        match (longer.iter().find(on), &entry.dims[..]) {
            (None, _) => {}
            (Some((dim, more)), [_]) => {
                let made = blank_after(&entry.coord, *more)?;
                change
                    .adds
                    .push(nested(&entry.name, vec![dim.to_string()], made));
            }
            (Some(_), _) => change.drops.push(entry.name.clone()),
        }
    }
    let made = update(&Arc::new(coords.clone()), change, MAX_INDEX_RUNS)?;
    Ok(Arc::unwrap_or_clone(made))
}

/// A coordinate of evenly spaced labels as the grid they lie on.
pub(super) fn gridded(coord: &Arc<NumericCoord>) -> Result<Arc<NumericCoord>> {
    match coord.grid() {
        Some(_) => Ok(coord.clone()),
        None => Ok(change::snap(coord, None, None, false, MAX_INDEX_RUNS)?),
    }
}

/// The labels with blanks after them: NaN, NaT, false or no text, integers
/// as floats to hold the first, and durations, which numpy counts among
/// these (`_grown_coord`).
fn blank_after(coord: &Coord, more: usize) -> Result<Coord> {
    let held = match coord {
        Coord::Text(text) => {
            let (store, length) = (text.store(), coord.length()? + more);
            let mut bytes = store.bytes().to_vec();
            bytes.resize(length * store.dtype.itemsize(), 0);
            let store = Store::new(store.dtype.clone(), store.big_endian, vec![length], bytes);
            return Ok(Coord::Text(Arc::new(StringCoord::new(Arc::new(store))?)));
        }
        Coord::Numeric(held) => held,
    };
    let labels = held.labels()?;
    let labels = match labels.dtype() {
        DType::Int(_) | DType::Time(TimeTy { delta: true, .. }) => {
            Column::f64s(labels.f64_values().into_owned())
        }
        _ => labels.clone(),
    };
    let dtype = labels.dtype();
    let blank = match dtype {
        DType::Time(ty) => Num::Time(i64::MIN, ty),
        DType::Float(width) => Num::Float(f64::NAN, width),
        _ => Num::Bool(false),
    };
    let blanks = Column::from_nums(&dtype, std::iter::repeat_n(blank, more));
    let made = blanks.and_then(|blanks| Column::concat(&dtype, &[labels, blanks]));
    let made = made.expect("labels of one dtype");
    Ok(labelled(&made, held.units.clone(), MAX_INDEX_RUNS)?)
}
