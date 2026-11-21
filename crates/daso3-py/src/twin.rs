//! The dascore twin an object keeps once it is asked for one.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

/// A once-cell holding the dascore object built to match a daso3 one.
pub struct Twin(PyOnceLock<Py<PyAny>>);

impl Default for Twin {
    fn default() -> Twin {
        Twin(PyOnceLock::new())
    }
}

impl Twin {
    /// The twin, built by `build` the first time.
    pub fn get<'py>(
        &self,
        py: Python<'py>,
        build: impl FnOnce() -> PyResult<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.0
            .get_or_try_init(py, || build().map(Bound::unbind))
            .map(|x| x.bind(py).clone())
    }
}
