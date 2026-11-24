//! Lazy arrays: recipes over sources, composed without reading, and the
//! fill that writes their samples into a buffer.

pub mod block;
pub mod cast;
pub mod coalesce;
pub mod fill;
pub mod identity;
pub mod jobs;
pub mod join;
pub mod recipe;
pub mod source;
pub mod stride;
pub mod validate;

#[cfg(test)]
mod cases;
#[cfg(test)]
mod fill_tests;
#[cfg(test)]
mod tests;
