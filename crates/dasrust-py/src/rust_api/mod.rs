//! `_engine._rust_api`, for the tests: the Rust API (`crates/dasrust`) run
//! on what a dasrust patch holds, or on files, and answered as plain Python,
//! so the tests can compare it with dasrust's Python, which the boundary
//! suite keeps equal to dascore's.

mod index;
pub mod patch;
mod process;
mod read;
mod spool;
mod write;

use pyo3::prelude::*;

/// Add `_rust_api` to the engine's module.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "_rust_api")?;
    patch::register(&m)?;
    process::register(&m)?;
    read::register(&m)?;
    spool::register(&m)?;
    index::register(&m)?;
    write::register(&m)?;
    parent.add_submodule(&m)
}
