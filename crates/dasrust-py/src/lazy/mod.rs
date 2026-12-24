//! `dasrust.LazyArray`: a recipe with numpy's protocol, filled once by the
//! engine with the interpreter released, and the host that reads what the
//! engine cannot through dascore's readers.

mod array;
mod dascore;
mod host;
mod memory;

pub use array::{LazyArray, LazyPieces, lazy_concat, lazy_filled, lazy_held, lazy_reads};
pub use host::{fill_running, filled_with};
pub use memory::memory_recipe;

use dasrust_core::values::CoordDType;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::convert::dtype_in;

/// A dtype a lazy array holds: any but objects, whose samples are
/// references the engine does not own.
fn sample_dtype(dtype: &Bound<'_, PyAny>) -> PyResult<CoordDType> {
    let out = dtype_in(dtype)?;
    if out.dtype.kind() == 'O' {
        return Err(PyTypeError::new_err(
            "dasrust lazy arrays do not hold objects.",
        ));
    }
    Ok(out)
}
