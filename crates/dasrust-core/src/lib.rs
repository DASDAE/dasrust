//! The dasrust engine: logic with no Python in it, which the `dasrust`
//! crate and DASRust's Python bindings build on. It is internal, and its
//! API may change in any release: use [`dasrust`](https://docs.rs/dasrust).

#[cfg(feature = "spool")]
pub mod assemble;
#[cfg(feature = "spool")]
pub mod catalog;
pub mod coords;
pub mod error;
#[cfg(feature = "index")]
pub mod index;
#[cfg(feature = "readers")]
pub mod io;
#[cfg(feature = "kernels")]
pub mod kernels;
pub mod layout;
pub mod lazy;
pub mod manager;
#[cfg(any(feature = "index", feature = "readers"))]
pub mod path;
#[cfg(feature = "spool")]
pub mod plan;
pub mod pool;
#[cfg(feature = "spool")]
pub mod relation;
#[cfg(all(test, any(feature = "index", feature = "readers")))]
mod tempdir;
pub mod units;
pub mod values;
pub mod version;
