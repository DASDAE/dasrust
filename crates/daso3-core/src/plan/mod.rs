//! Planning over the relation: the cells and seams of a dimension, one
//! grid per stretch, the windows `chunk` cuts on it and the members
//! feeding each, and the gap and coverage reports judged the same way.
//! The kernels follow numpy's and Python's arithmetic operation for
//! operation, so every answer is what dascore's planner gives.

pub mod along;
pub mod aux;
pub mod cells;
pub mod chunk;
pub mod collapse;
pub mod concat;
pub mod derived;
pub mod error;
pub mod grids;
pub mod intervals;
pub mod lattice;
pub mod numbers;
pub mod planner;
pub mod police;
pub mod report;
pub mod seams;
