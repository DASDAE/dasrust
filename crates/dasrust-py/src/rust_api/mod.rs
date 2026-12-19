//! For the tests: the Rust API (`crates/dasrust`) called from Python, its
//! answers as plain Python values, so its parity with dasrust's own Python
//! can be checked. Registered as `_engine._rust_api`.

mod read;

use pyo3::prelude::*;

/// Add `_rust_api` to the engine's module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let api = PyModule::new(m.py(), "_rust_api")?;
    read::register(&api)?;
    m.add_submodule(&api)
}
