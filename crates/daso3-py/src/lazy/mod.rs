//! `daso3.LazyArray`: a recipe with numpy's protocol, filled once by the
//! engine with the interpreter released, and the host that reads what the
//! engine cannot through dascore's readers.

mod array;
mod dascore;
mod host;
mod memory;

pub use array::{LazyArray, lazy_concat, lazy_filled, lazy_reads};
pub use host::filled_with;

use daso3_core::coords::numeric::CoordDType;
use daso3_core::lazy::error::{Error, Kind};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::convert::{dtype_in, numpy};

/// A lazy array error as the class dascore or numpy raises.
fn to_py(py: Python<'_>, error: Error) -> PyErr {
    let dascore = |name: &str| -> PyErr {
        match py
            .import("dascore.exceptions")
            .and_then(|m| m.getattr(name))
            .and_then(|class| class.call1((error.message.clone(),)))
        {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        }
    };
    match error.kind {
        Kind::Parameter => dascore("ParameterError"),
        Kind::Patch => dascore("PatchError"),
        Kind::Value => PyValueError::new_err(error.message),
        Kind::Os => PyOSError::new_err(error.message),
        Kind::Axis => match numpy(py)
            .and_then(|np| np.getattr("exceptions")?.getattr("AxisError"))
            .and_then(|class| class.call1((error.message,)))
        {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        },
    }
}

/// A dtype a lazy array holds: any but objects, whose samples are
/// references the engine does not own.
fn sample_dtype(dtype: &Bound<'_, PyAny>) -> PyResult<CoordDType> {
    let out = dtype_in(dtype)?;
    if out.dtype.kind() == 'O' {
        return Err(PyTypeError::new_err(
            "daso3 lazy arrays do not hold objects.",
        ));
    }
    Ok(out)
}
