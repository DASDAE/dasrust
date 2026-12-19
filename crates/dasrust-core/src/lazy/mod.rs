//! Lazy arrays: recipes over sources, composed without reading, and the
//! fill that writes their samples into a buffer.

pub mod block;
pub mod cast;
#[cfg(feature = "kernels")]
pub mod chain_jobs;
pub mod chunk;
pub mod coalesce;
pub mod columns;
#[cfg(feature = "kernels")]
pub mod fill;
pub mod identity;
#[cfg(feature = "kernels")]
pub mod jobs;
pub mod join;
pub mod laid;
pub mod members;
#[cfg(feature = "kernels")]
pub mod output;
pub mod recipe;
pub mod rows;
pub mod source;
pub mod stride;
pub mod validate;

#[cfg(test)]
mod cases;
#[cfg(all(test, feature = "kernels"))]
mod fill_tests;
#[cfg(test)]
mod tests;
