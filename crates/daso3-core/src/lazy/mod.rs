//! Lazy arrays: recipes over sources, composed without reading, and the
//! fill that writes their samples into a buffer.

pub mod block;
pub mod cast;
pub mod coalesce;
pub mod error;
pub mod identity;
pub mod recipe;
pub mod source;
pub mod validate;

#[cfg(test)]
mod cases;
#[cfg(test)]
mod tests;
