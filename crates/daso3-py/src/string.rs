//! The string coordinate as a Python object.

use std::sync::Arc;

use daso3_core::coords::string::StringCoord as Engine;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::convert::{column_out, dtype_out, numpy, store_array, store_copy};
use crate::errors::engine;
use daso3_core::coords::numeric::CoordDType;
use daso3_core::values::{Column, DType};

/// A string coordinate held by the engine.
#[pyclass(frozen, module = "daso3._engine")]
pub struct StringCoord {
    inner: Arc<Engine>,
}

#[pymethods]
impl StringCoord {
    /// A coordinate of a copy of these `<U` labels.
    #[new]
    fn new(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<StringCoord> {
        let store = store_copy(values)?;
        let inner = engine(py, None, || Engine::new(store))?;
        Ok(StringCoord {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        store_array(py, &self.inner.store)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape())
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let store = &self.inner.store;
        dtype_out(
            py,
            &CoordDType {
                dtype: store.dtype.clone(),
                big_endian: store.big_endian,
            },
        )
    }

    #[getter]
    fn data_id(&self) -> String {
        self.inner.data_id()
    }

    #[getter]
    fn sorted(&self) -> bool {
        self.inner.sorted()
    }

    #[getter]
    fn reverse_sorted(&self) -> bool {
        self.inner.reverse_sorted()
    }

    /// The least label as numpy's str scalar, or None.
    fn min(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.extreme(py, self.inner.min())
    }

    fn max(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.extreme(py, self.inner.max())
    }

    /// Which labels equal one of these (`np.isin`), as a mask of their shape.
    fn isin<'py>(&self, py: Python<'py>, probes: Vec<String>) -> PyResult<Bound<'py, PyAny>> {
        self.mask(py, self.inner.isin(&probes))
    }

    /// Which labels a glob matches, as SQLite's GLOB does.
    fn glob<'py>(&self, py: Python<'py>, pattern: &str) -> PyResult<Bound<'py, PyAny>> {
        self.mask(py, self.inner.glob(pattern))
    }
}

impl StringCoord {
    fn extreme(&self, py: Python<'_>, value: Option<&str>) -> PyResult<Py<PyAny>> {
        match value {
            Some(v) => Ok(numpy(py)?.getattr("str_")?.call1((v,))?.unbind()),
            None => Ok(py.None()),
        }
    }

    fn mask<'py>(&self, py: Python<'py>, mask: Vec<bool>) -> PyResult<Bound<'py, PyAny>> {
        let shape = self.inner.shape().to_vec();
        column_out(
            py,
            &Column::bools(mask),
            &CoordDType::native(DType::Bool),
            &shape,
        )
    }
}
