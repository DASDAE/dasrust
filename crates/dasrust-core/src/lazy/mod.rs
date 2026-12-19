//! Lazy arrays: recipes over sources, composed without reading, and the
//! fill that writes their samples into a buffer.

pub mod block;
pub mod cast;
pub mod chain_jobs;
pub mod chunk;
pub mod coalesce;
pub mod columns;
pub mod fill;
pub mod identity;
pub mod jobs;
pub mod join;
pub mod laid;
pub mod members;
pub mod output;
pub mod recipe;
pub mod rows;
pub mod source;
pub mod stride;
pub mod validate;

#[cfg(test)]
mod cases;
#[cfg(test)]
mod fill_tests;
#[cfg(test)]
mod tests;
