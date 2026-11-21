//! The `LazyArray` pyclass: a recipe read once, then held, with numpy's
//! protocol.

use daso3_core::lazy::fill;
use daso3_core::lazy::recipe::Recipe;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PyInt, PySlice, PyTuple};

use super::dascore::recipe_of;
use super::host::filled;
use super::memory::memory_recipe;
use super::{sample_dtype, to_py};
use crate::convert::{dtype_out, numpy};

/// An array described by a recipe, read only when its data are asked for,
/// then held: dascore's `LazyArray` with numpy's protocol.
#[pyclass(frozen, module = "daso3.lazy", name = "LazyArray")]
pub struct LazyArray {
    recipe: Recipe,
    cache: PyOnceLock<Py<PyAny>>,
}

impl LazyArray {
    fn of(recipe: Recipe) -> LazyArray {
        LazyArray {
            recipe,
            cache: PyOnceLock::new(),
        }
    }

    /// The array, filled on first use; every later use answers from it.
    fn data<'py>(&self, py: Python<'py>) -> PyResult<&Bound<'py, PyAny>> {
        self.cache
            .get_or_try_init(py, || filled(py, &self.recipe).map(Bound::unbind))
            .map(|array| array.bind(py))
    }

    /// The step-1 slices a key gives, or None for any other key.
    fn spans(&self, key: &Bound<'_, PyAny>) -> PyResult<Option<Vec<(i64, i64)>>> {
        let items: Vec<Bound<'_, PyAny>> = match key.cast::<PyTuple>() {
            Ok(tuple) => tuple.iter().collect(),
            Err(_) => vec![key.clone()],
        };
        let shape = self.recipe.shape();
        let ellipses = items
            .iter()
            .filter(|x| x.is_instance_of::<PyEllipsis>())
            .count();
        if ellipses > 1 || items.len() - ellipses > shape.len() {
            return Ok(None);
        }
        let explicit = items.len() - ellipses;
        let mut spans: Vec<(i64, i64)> = vec![];
        for item in items {
            if item.is_instance_of::<PyEllipsis>() {
                for _ in explicit..shape.len() {
                    spans.push((0, shape[spans.len()]));
                }
                continue;
            }
            let Ok(slice) = item.cast::<PySlice>() else {
                return Ok(None);
            };
            let found = slice.indices(shape[spans.len()] as isize)?;
            if found.step != 1 {
                return Ok(None);
            }
            let (start, stop) = (found.start as i64, found.stop as i64);
            spans.push((start, stop.max(start)));
        }
        Ok(Some(spans))
    }

    /// The axes numpy's `transpose(*axes)` names, or None where numpy must
    /// read them.
    fn axes(&self, given: &Bound<'_, PyTuple>) -> Option<Vec<i64>> {
        let ndim = self.recipe.ndim() as i64;
        let first = given.get_item(0).ok();
        if given.is_empty() || (given.len() == 1 && first.as_ref().is_some_and(|x| x.is_none())) {
            return Some((0..ndim).rev().collect());
        }
        let items: Vec<Bound<'_, PyAny>> = match first.filter(|_| given.len() == 1) {
            Some(one) if !one.is_instance_of::<PyInt>() => {
                one.try_iter().ok()?.collect::<PyResult<_>>().ok()?
            }
            _ => given.iter().collect(),
        };
        // numpy takes axes as integers only, a bool not among them.
        if items.iter().any(|x| x.is_instance_of::<PyBool>()) {
            return None;
        }
        items.iter().map(|x| x.extract::<i64>().ok()).collect()
    }
}

#[pymethods]
impl LazyArray {
    #[new]
    fn new(data: &Bound<'_, PyAny>) -> PyResult<LazyArray> {
        let ndarray = numpy(data.py())?.getattr("ndarray")?;
        let recipe = if data.is_instance(&ndarray)? {
            memory_recipe(data)?
        } else {
            recipe_of(data)?
        };
        Ok(LazyArray::of(recipe))
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.recipe.shape())
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        dtype_out(py, self.recipe.dtype())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.recipe.ndim()
    }

    #[getter]
    fn size(&self) -> i64 {
        self.recipe.size()
    }

    #[getter]
    fn nbytes(&self) -> i64 {
        self.recipe.size() * self.recipe.dtype().dtype.itemsize() as i64
    }

    /// The id of the array; nothing is read to work it out.
    #[getter]
    fn data_id(&self, py: Python<'_>) -> PyResult<String> {
        self.recipe
            .data_id()
            .map(|id| id.to_string())
            .map_err(|e| to_py(py, e))
    }

    fn __len__(&self) -> PyResult<usize> {
        match self.recipe.shape().first() {
            Some(&n) => Ok(n as usize),
            None => Err(PyTypeError::new_err("len() of unsized object")),
        }
    }

    fn __bool__(&self, py: Python<'_>) -> PyResult<bool> {
        let size = self.recipe.size();
        if size != 1 {
            let msg = format!(
                "The truth value of an array of {size} elements is ambiguous. \
                 Use a.any() or a.all() on the loaded array."
            );
            return Err(PyValueError::new_err(msg));
        }
        self.data(py)?.is_truthy()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let shape = PyTuple::new(py, self.recipe.shape())?.repr()?;
        let dtype = dtype_out(py, self.recipe.dtype())?.str()?;
        Ok(format!("LazyArray(shape={shape}, dtype={dtype})"))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(array) = self.cache.get(py) {
            return Ok(array.bind(py).get_item(key)?.unbind());
        }
        match self.spans(key)? {
            Some(spans) => Ok(Py::new(py, LazyArray::of(self.recipe.slice(&spans)))?.into_any()),
            None => Ok(self.data(py)?.get_item(key)?.unbind()),
        }
    }

    #[getter(T)]
    fn transposed(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.transpose(py, &PyTuple::empty(py))
    }

    #[pyo3(signature = (*axes))]
    fn transpose(&self, py: Python<'_>, axes: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        if let Some(array) = self.cache.get(py) {
            return Ok(array.bind(py).call_method1("transpose", axes)?.unbind());
        }
        match self.axes(axes) {
            Some(order) => {
                let recipe = self.recipe.transpose(&order).map_err(|e| to_py(py, e))?;
                Ok(Py::new(py, LazyArray::of(recipe))?.into_any())
            }
            None => Ok(self.data(py)?.call_method1("transpose", axes)?.unbind()),
        }
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let data = self.data(py)?;
        if dtype.is_none() && copy != Some(true) {
            return Ok(data.clone());
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", dtype)?;
        kwargs.set_item("copy", copy)?;
        numpy(py)?.getattr("array")?.call((data,), Some(&kwargs))
    }

    /// A lazy array pickles as the array it holds, read once.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let rebuild = py.import("daso3._engine")?.getattr("lazy_filled")?;
        PyTuple::new(
            py,
            [rebuild, PyTuple::new(py, [self.data(py)?])?.into_any()],
        )
    }
}

/// A lazy array already holding `array`, which becomes read-only.
#[pyfunction]
pub fn lazy_filled(py: Python<'_>, array: &Bound<'_, PyAny>) -> PyResult<LazyArray> {
    let out = LazyArray::of(memory_recipe(array)?);
    array.getattr("flags")?.setattr("writeable", false)?;
    let _ = out.cache.set(py, array.clone().unbind());
    Ok(out)
}

/// Lazy arrays laid end to end along `axis`, reading nothing.
#[pyfunction]
#[pyo3(signature = (arrays, axis=0))]
pub fn lazy_concat(
    py: Python<'_>,
    arrays: Vec<Bound<'_, LazyArray>>,
    axis: i64,
) -> PyResult<LazyArray> {
    let recipes: Vec<&Recipe> = arrays.iter().map(|a| &a.get().recipe).collect();
    let dtypes = arrays
        .iter()
        .map(|a| dtype_out(py, a.get().recipe.dtype()))
        .collect::<PyResult<Vec<_>>>()?;
    let promoted = match dtypes.is_empty() {
        true => None,
        false => Some(sample_dtype(
            &numpy(py)?
                .getattr("result_type")?
                .call1(PyTuple::new(py, dtypes)?)?,
        )?),
    };
    daso3_core::lazy::join::concat(&recipes, axis, promoted)
        .map(LazyArray::of)
        .map_err(|e| to_py(py, e))
}

/// How many stored members fills have read so far.
#[pyfunction]
pub fn lazy_reads() -> usize {
    fill::reads()
}
