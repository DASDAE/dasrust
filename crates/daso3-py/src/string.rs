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
        let samples = store.size();
        let inner = engine(py, None, samples, || Engine::new(store))?;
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
    fn data_id(&self, py: Python<'_>) -> PyResult<String> {
        self.run(py, |c| c.data_id())
    }

    #[getter]
    fn sorted(&self, py: Python<'_>) -> PyResult<bool> {
        self.run(py, |c| c.sorted())
    }

    #[getter]
    fn reverse_sorted(&self, py: Python<'_>) -> PyResult<bool> {
        self.run(py, |c| c.reverse_sorted())
    }

    /// The least label as numpy's str scalar, or None.
    fn min(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = self.run(py, |c| c.min().map(str::to_string))?;
        self.extreme(py, value.as_deref())
    }

    fn max(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = self.run(py, |c| c.max().map(str::to_string))?;
        self.extreme(py, value.as_deref())
    }

    /// Which labels equal one of these (`np.isin`), as a mask of their shape.
    fn isin<'py>(&self, py: Python<'py>, probes: Vec<String>) -> PyResult<Bound<'py, PyAny>> {
        let mask = self.run(py, |c| c.isin(&probes))?;
        self.mask(py, mask)
    }

    /// Which labels a glob matches, as SQLite's GLOB does.
    fn glob<'py>(&self, py: Python<'py>, pattern: &str) -> PyResult<Bound<'py, PyAny>> {
        let mask = self.run(py, |c| c.glob(pattern))?;
        self.mask(py, mask)
    }
}

impl StringCoord {
    /// A call on the labels, detached past `DETACHED` of them (see `engine`).
    fn run<T: Send>(&self, py: Python<'_>, f: impl FnOnce(&Engine) -> T + Send) -> PyResult<T> {
        let inner = &self.inner;
        engine(py, None, inner.store.size(), || Ok(f(inner)))
    }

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
