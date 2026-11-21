//! The dascore twin an engine object keeps once it is asked for one.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

/// A once-cell holding the dascore object built to match an engine one.
pub struct Twin(PyOnceLock<Py<PyAny>>);

impl Default for Twin {
    fn default() -> Twin {
        Twin(PyOnceLock::new())
    }
}

impl Twin {
    /// The twin, built by `build(owner)` the first time.
    pub fn get(&self, owner: &Bound<'_, PyAny>, build: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = owner.py();
        self.0
            .get_or_try_init(py, || Ok::<_, PyErr>(build.call1((owner,))?.unbind()))
            .map(|x| x.clone_ref(py))
    }

    /// The twin, if one has been built.
    pub fn built(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.0.get(py).map(|x| x.clone_ref(py))
    }
}
