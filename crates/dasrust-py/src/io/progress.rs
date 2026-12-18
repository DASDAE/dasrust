//! A delegated scanner advances the update's existing bar per candidate,
//! including files it skips and files containing several patches.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator};

/// A private Rich instance forwards tracking without starting another display.
pub fn proxy<'py>(steps: &Bound<'py, PyIterator>) -> PyResult<Bound<'py, PyAny>> {
    let py = steps.py();
    let console_kwargs = PyDict::new(py);
    console_kwargs.set_item("quiet", true)?;
    let console = python!(py, "rich.console", "Console")?.call((), Some(&console_kwargs))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("console", console)?;
    kwargs.set_item("disable", true)?;
    kwargs.set_item("auto_refresh", false)?;
    let out = python!(py, "rich.progress", "Progress")?.call((), Some(&kwargs))?;
    out.setattr("track", Bound::new(py, Track(steps.clone().unbind()))?)?;
    Ok(out)
}

#[pyclass]
struct Track(Py<PyIterator>);

#[pymethods]
impl Track {
    #[pyo3(signature = (sequence, **_kwargs))]
    fn __call__(
        &self,
        sequence: &Bound<'_, PyAny>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Tracked> {
        Ok(Tracked {
            sequence: sequence.try_iter()?.unbind(),
            steps: self.0.clone_ref(sequence.py()),
            pending: false,
        })
    }
}

#[pyclass]
struct Tracked {
    sequence: Py<PyIterator>,
    steps: Py<PyIterator>,
    pending: bool,
}

#[pymethods]
impl Tracked {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        if self.pending {
            super::ingest::advance(self.steps.bind(py), 1)?;
            self.pending = false;
        }
        let next = self.sequence.bind(py).clone().next().transpose()?;
        self.pending = next.is_some();
        Ok(next)
    }
}
