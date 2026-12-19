//! The dasrust engine: logic with no Python in it.

pub mod assemble;
pub mod catalog;
pub mod coords;
pub mod error;
#[cfg(feature = "index")]
pub mod index;
pub mod io;
pub mod kernels;
pub mod lazy;
pub mod manager;
pub mod plan;
pub mod pool;
pub mod relation;
#[cfg(test)]
mod tempdir;
pub mod values;
pub mod version;
