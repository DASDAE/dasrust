//! The engine pool's size and integer wrapping, as dasrust's settings.

use dasrust_core::pool;
use dasrust_core::values::num::{close_wrapping, open_wrapping, set_wrapping};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Set how many threads the engine runs its parallel kernels on: `threads`,
/// or the default for None (DASRUST_NUM_THREADS where set, else one in a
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
/// does, instead of raising OverflowError (dasrust's default), for the
/// process, at once; the setting before. `dasrust.integer_wrapping()` sets it
/// for a block of code, and restores the setting it found as it closes, as
/// `np.errstate` restores what `np.seterr` set inside it.
#[pyfunction]
pub fn set_integer_wrapping(enabled: bool) -> bool {
    set_wrapping(enabled)
}

/// Integer and time arithmetic wrapping past its type for a block of code,
/// as numpy's does: `with dasrust.integer_wrapping(): ...` opts out of the
/// OverflowError dasrust raises instead; the setting before comes back after.
#[pyclass(frozen, module = "dasrust._engine", name = "integer_wrapping")]
pub struct IntegerWrapping {
    on: bool,
}

/// The next block's id.
static BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[pymethods]
impl IntegerWrapping {
    #[new]
    #[pyo3(signature = (enabled = true))]
    fn new(enabled: bool) -> IntegerWrapping {
        IntegerWrapping { on: enabled }
    }

    fn __enter__(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self>> {
        let id = BLOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        open_wrapping(id, slf.get().on);
        crate::py::open_block(slf.as_any(), id.into_pyobject(slf.py())?.into_any())?;
        Ok(slf)
    }

    fn __exit__(
        slf: &Bound<'_, Self>,
        _kind: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        // the block this context opened latest, not another thread's
        if let Some(id) = crate::py::close_block(slf.as_any())? {
            close_wrapping(id.extract()?);
        }
        Ok(false)
    }
}
