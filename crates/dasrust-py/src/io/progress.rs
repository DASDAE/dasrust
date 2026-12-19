//! A delegated scanner advances the update's existing bar per candidate,
//! including files it skips and files containing several patches. A scan
//! that is dascore's whole draws its own bar, stopped here where it raises.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator};

/// `scan` run, the bar it draws stopped where it raises: dascore 1.0.0b1's
/// leaves its tracker suspended in the frame that raised, whose display's
/// threads can then hang the interpreter's exit (DASDAE/dascore#1836).
pub fn stopped<T>(py: Python<'_>, scan: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    let out = scan();
    // a reader's own scan may raise the cause of the error here; causes are
    // followed 32 deep, as ones set by hand may loop
    let mut error = out.as_ref().err().map(|e| e.clone_ref(py));
    for _ in 0..32 {
        let Some(raised) = error else { break };
        if let Err(unstopped) = clear_scans(py, &raised) {
            unstopped.write_unraisable(py, None);
        }
        error = raised.cause(py);
    }
    out
}

/// Clear the frames of the ended scans an error's traceback passed through,
/// which drops their trackers; Python reports an error of closing one as
/// ignored. An error raised again keeps the frames of scans it met before,
/// and one still running refuses to be cleared.
fn clear_scans(py: Python<'_>, error: &PyErr) -> PyResult<()> {
    let mut at = error.traceback(py).map(Bound::into_any);
    while let Some(trace) = at {
        let frame = trace.getattr("tb_frame")?;
        let name = frame.getattr("f_code")?.getattr("co_name")?;
        if name.eq("_iter_scan_steps")? {
            match frame.call_method0("clear") {
                Err(e) if !e.is_instance_of::<PyRuntimeError>(py) => return Err(e),
                _ => (),
            }
        }
        at = Some(trace.getattr("tb_next")?).filter(|next| !next.is_none());
    }
    Ok(())
}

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
