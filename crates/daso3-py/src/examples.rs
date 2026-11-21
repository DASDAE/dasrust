//! dascore's examples, their patches converted to daso3's.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};

use crate::patch::from_dascore;

/// A dascore patch as daso3's, in a tuple too; anything else as it is.
fn converted<'py>(value: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if let Ok(items) = value.cast::<PyTuple>() {
        let items = items.iter().map(converted).collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, items)?.into_any());
    }
    if value.is_instance(python!(py, "dascore", "Patch")?)? {
        return from_dascore(&value);
    }
    Ok(value)
}

/// One of dascore's example functions, giving daso3 patches.
#[pyclass(frozen, dict, module = "daso3.examples")]
pub struct Example {
    function: Py<PyAny>,
}

#[pymethods]
impl Example {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        converted(self.function.bind(py).call(args, kwargs)?)
    }
}

/// Load one of dascore's example patches, as a daso3 patch.
///
/// See <https://dascore.org/api/dascore/examples/get_example_patch.html>.
#[pyfunction]
#[pyo3(
    signature = (*args, **kwargs),
    text_signature = "(example_name='random_das', **kwargs)"
)]
pub fn get_example_patch<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let found = python!(py, "dascore.examples", "get_example_patch")?;
    from_dascore(&found.call(args, kwargs)?)
}

/// A name of dascore's examples: a function gives daso3 patches, anything
/// else is dascore's own.
#[pyfunction]
pub fn example<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let found = py.import("dascore.examples")?.getattr(name)?;
    if !found.is_callable() || found.is_instance_of::<PyType>() {
        return Ok(found);
    }
    let out = Bound::new(
        py,
        Example {
            function: found.clone().unbind(),
        },
    )?;
    python!(py, "functools", "update_wrapper")?.call1((&out, &found))?;
    Ok(out.into_any())
}
