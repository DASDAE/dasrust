//! The engine pool's size and integer wrapping, as daso3's settings.

use std::sync::Mutex;

use daso3_core::pool::{self, locked};
use daso3_core::values::num::{close_wrapping, open_wrapping, set_wrapping};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Set how many threads the engine runs its parallel kernels on: `threads`,
/// or the default for None (DASO3_NUM_THREADS where set, else one in a
/// worker process and every core elsewhere). The pool keeps the size it
/// started with, so another size once it runs is refused.
#[pyfunction]
#[pyo3(signature = (threads=None))]
pub fn set_num_threads(threads: Option<usize>) -> PyResult<()> {
    if pool::set_threads(threads) {
        return Ok(());
    }
    let msg = format!(
        "The engine pool already runs {} threads; set its size before first use.",
        pool::threads()
    );
    Err(PyValueError::new_err(msg))
}

/// How many threads the engine runs its parallel kernels on.
#[pyfunction]
pub fn get_num_threads() -> usize {
    pool::threads()
}

/// Note whether this process is a multiprocessing worker, which runs one
/// engine thread by default.
pub fn note_worker(py: Python<'_>) -> PyResult<()> {
    let parent = python!(py, "multiprocessing", "parent_process")?.call0()?;
    pool::set_worker(!parent.is_none());
    Ok(())
}

/// Set whether integer and time arithmetic wraps past its type as numpy's
/// does, instead of raising OverflowError (daso3's default), for the
/// process; the setting before. `daso3.integer_wrapping()` sets it for a
/// block of code.
#[pyfunction]
pub fn set_integer_wrapping(enabled: bool) -> bool {
    set_wrapping(enabled)
}

/// Integer and time arithmetic wrapping past its type for a block of code,
/// as numpy's does: `with daso3.integer_wrapping(): ...` opts out of the
/// OverflowError daso3 raises instead; the setting before comes back after.
#[pyclass(frozen, module = "daso3._engine", name = "integer_wrapping")]
pub struct IntegerWrapping {
    on: bool,
    /// The ids of the blocks it opened, innermost last.
    open: Mutex<Vec<u64>>,
}

/// The next block's id.
static BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[pymethods]
impl IntegerWrapping {
    #[new]
    #[pyo3(signature = (enabled = true))]
    fn new(enabled: bool) -> IntegerWrapping {
        IntegerWrapping {
            on: enabled,
            open: Mutex::new(vec![]),
        }
    }

    fn __enter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        let id = BLOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        open_wrapping(id, slf.get().on);
        locked(&slf.get().open).push(id);
        slf
    }

    fn __exit__(
        &self,
        _kind: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> bool {
        if let Some(id) = locked(&self.open).pop() {
            close_wrapping(id);
        }
        false
    }
}
