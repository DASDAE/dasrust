//! `_engine._rust_api`, for the tests: the Rust API (`crates/dasrust`) run
//! on what a dasrust patch holds and answered as plain Python, so the tests
//! can compare it with dasrust's Python, which the boundary suite keeps
//! equal to dascore's.

mod patch;

use pyo3::prelude::*;

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "_rust_api")?;
    patch::register(&m)?;
    parent.add_submodule(&m)
}
