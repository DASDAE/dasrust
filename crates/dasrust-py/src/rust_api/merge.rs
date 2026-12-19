//! Merges of the Rust API on dasrust patches: each patch rebuilt as P1a's
//! hooks rebuild one, merged along a dimension in Rust, and each output
//! given back as those hooks give a patch.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::patch::{answer, patch_in, raised};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(merge, m)?)
}

/// `dasrust::merge(patches, dim)`, each output as a dict.
#[pyfunction]
fn merge<'py>(
    py: Python<'py>,
    patches: &Bound<'py, PyList>,
    dim: &str,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let given: Vec<dasrust::Patch> = patches
        .iter()
        .map(|p| patch_in(&p))
        .collect::<PyResult<_>>()?;
    let merged = dasrust::merge(&given, dim).map_err(|e| raised(py, e))?;
    merged.iter().map(|p| answer(py, p)).collect()
}
