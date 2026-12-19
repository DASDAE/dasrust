//! Planning over the relation: the cells and seams of a dimension, one
//! grid per stretch, the windows `chunk` cuts on it and the members
//! feeding each, and the gap and coverage reports judged the same way.
//! The kernels follow numpy's and Python's arithmetic operation for
//! operation, so every answer is what dascore's planner gives.

pub mod along;
pub mod auxiliary;
pub mod cells;
pub mod chunk;
pub mod concat;
pub mod cut;
pub mod derived;
pub mod emptied;
mod fill;
pub mod framing;
pub mod grids;
pub mod intervals;
pub mod kinds;
pub mod labels;
pub mod output;
mod output_attrs;
pub mod pieces;
pub mod planner;
pub mod police;
pub mod report;
pub mod seams;
pub mod snapping;
pub mod windows;
