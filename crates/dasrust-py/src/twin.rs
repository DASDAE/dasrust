//! The dascore twin an object keeps once it is asked for one.

use std::sync::OnceLock;

use pyo3::PyTraverseError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;

/// A once-cell holding the dascore object built to match a dasrust one.
#[derive(Default)]
pub struct Twin(OnceLock<Py<PyAny>>);

impl Twin {
    /// The twin, built by `build` the first time.
    pub fn get<'py>(
        &self,
        py: Python<'py>,
        build: impl FnOnce() -> PyResult<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(twin) = self.0.get() {
            return Ok(twin.bind(py).clone());
        }
        let made = build()?.unbind();
        Ok(self.0.get_or_init(|| made).bind(py).clone())
    }

    /// The twin to the collector: a private attribute, which its owner
    /// forwards to it, may refer back to the owner.
    pub fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(self.0.get())
    }
}
