//! Python bindings for the daso3 engine, built as `daso3._engine`.

use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", daso3_core::version::VERSION)?;
    Ok(())
}
