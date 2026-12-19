//! The coordinates of a result, put together of the patch's and new ones.

use dasrust_core::manager::CoordManager;
use dasrust_core::manager::build::{Input, get_coord_manager};

use crate::coords::MAX_INDEX_RUNS;
use crate::error::Result;

/// An input put among others, in the place of one of its name.
pub(super) fn put(inputs: &mut Vec<Input>, input: Input) {
    match inputs.iter_mut().find(|held| held.name == input.name) {
        Some(held) => *held = input,
        None => inputs.push(input),
    }
}

/// The inputs as the coordinates of a patch of these dimensions.
pub(super) fn built(inputs: &[Input], dims: Vec<String>) -> Result<CoordManager> {
    let made = get_coord_manager(inputs, Some(dims), None, &[], MAX_INDEX_RUNS)?;
    Ok(made)
}
