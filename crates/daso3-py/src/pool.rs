//! The engine pool's size, as daso3's setting.

use daso3_core::pool;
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
/// does, instead of raising OverflowError (daso3's default); the setting
/// before.
#[pyfunction]
pub fn set_integer_wrapping(enabled: bool) -> bool {
    daso3_core::values::num::set_wrapping(enabled)
}
