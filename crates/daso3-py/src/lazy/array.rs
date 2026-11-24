//! The `LazyArray` pyclass: a recipe read once, then held, with numpy's
//! protocol.

use daso3_core::lazy::fill;
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::{Layout, Stat};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PyInt, PyList, PySlice, PyTuple, PyType};

use super::dascore::{recipe_of, source_recipe};
use super::host::filled;
use super::memory::memory_recipe;
use super::sample_dtype;
use crate::convert::{dtype_out, numpy};
use crate::errors::to_py;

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

    /// The array an `ArraySource` names, read by plain reads at `found`'s
    /// offsets where the source records none, while the file keeps the
    /// stat they were found at.
    pub(crate) fn found(
        source: &Bound<'_, PyAny>,
        found: Option<(Layout, Stat)>,
    ) -> PyResult<LazyArray> {
        match source_recipe(source, found)? {
            Some(recipe) => Ok(LazyArray::of(recipe)),
            None => LazyArray::new(source),
        }
    }

    /// The array, filled on first use; every later use answers from it.
    pub(crate) fn data<'py>(&self, py: Python<'py>) -> PyResult<&Bound<'py, PyAny>> {
        self.cache
            .get_or_try_init(py, || filled(py, &self.recipe).map(Bound::unbind))
            .map(|array| array.bind(py))
    }

    /// Whether the array has been read and is held.
    pub(crate) fn is_filled(&self, py: Python<'_>) -> bool {
        self.cache.get(py).is_some()
    }

    /// A new lazy array of `recipe`, as a Python object.
    pub(crate) fn lazy(py: Python<'_>, recipe: Recipe) -> PyResult<Py<PyAny>> {
        Ok(Py::new(py, LazyArray::of(recipe))?.into_any())
    }

    /// An integer as numpy takes one for a length or an axis: not a bool.
    fn int_of(value: &Bound<'_, PyAny>) -> Option<i64> {
        (!value.is_instance_of::<PyBool>())
            .then(|| value.extract().ok())
            .flatten()
    }

    /// A shape as numpy takes one: an integer, or a tuple or list of them.
    fn shape_of(value: &Bound<'_, PyAny>) -> Option<Vec<i64>> {
        if let Some(n) = LazyArray::int_of(value) {
            return Some(vec![n]);
        }
        let items: Vec<Bound<'_, PyAny>> = match (value.cast::<PyTuple>(), value.cast::<PyList>()) {
            (Ok(tuple), _) => tuple.iter().collect(),
            (_, Ok(list)) => list.iter().collect(),
            _ => return None,
        };
        items.iter().map(LazyArray::int_of).collect()
    }

    /// The shape numpy's `reshape(*shape)` names, or None where numpy must
    /// read it (an unknown length, a bool, anything but integers).
    fn new_shape(given: &Bound<'_, PyTuple>) -> Option<Vec<i64>> {
        match given.len() {
            1 => LazyArray::shape_of(&given.get_item(0).ok()?),
            _ => given.iter().map(|x| LazyArray::int_of(&x)).collect(),
        }
    }

    /// The axes numpy's `squeeze(axis)` names: Some(None) for every axis of
    /// length 1, None where numpy must read them.
    fn squeeze_axes(axis: Option<&Bound<'_, PyAny>>) -> Option<Option<Vec<i64>>> {
        let Some(axis) = axis.filter(|x| !x.is_none()) else {
            return Some(None);
        };
        if axis.is_instance_of::<PyBool>() {
            return None;
        }
        if let Ok(one) = axis.extract::<i64>() {
            return Some(Some(vec![one]));
        }
        let items = axis.cast::<PyTuple>().ok()?;
        if items.iter().any(|x| x.is_instance_of::<PyBool>()) {
            return None;
        }
        items.extract().ok().map(Some)
    }

    /// The span a 1-D array of consecutive ascending integers takes of an
    /// axis of length `n`, which numpy indexes as that slice; None for any
    /// other index.
    fn run_of(item: &Bound<'_, PyAny>, n: i64) -> PyResult<Option<(i64, i64)>> {
        let py = item.py();
        if !item.is_instance(&numpy(py)?.getattr("ndarray")?)? {
            return Ok(None);
        }
        let kind: String = item.getattr("dtype")?.getattr("kind")?.extract()?;
        if !matches!(kind.as_str(), "i" | "u") || item.getattr("ndim")?.extract::<usize>()? != 1 {
            return Ok(None);
        }
        let Ok(values) = item.call_method0("tolist")?.extract::<Vec<i64>>() else {
            return Ok(None);
        };
        let (Some(&first), Some(&last)) = (values.first(), values.last()) else {
            return Ok(Some((0, 0)));
        };
        let consecutive = values.windows(2).all(|w| w[0].checked_add(1) == Some(w[1]));
        let inside = 0 <= first && first <= last && last < n;
        Ok((consecutive && inside).then(|| (first, last + 1)))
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
        let mut arrays = 0;
        for item in items {
            if item.is_instance_of::<PyEllipsis>() {
                for _ in explicit..shape.len() {
                    spans.push((0, shape[spans.len()]));
                }
                continue;
            }
            let Ok(slice) = item.cast::<PySlice>() else {
                // One index array among slices keeps the axes where they are.
                arrays += 1;
                match LazyArray::run_of(&item, shape[spans.len()])? {
                    Some(span) if arrays == 1 => spans.push(span),
                    _ => return Ok(None),
                }
                continue;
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
            .map_err(|e| to_py(py, e, None))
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
                let recipe = self
                    .recipe
                    .transpose(&order)
                    .map_err(|e| to_py(py, e, None))?;
                Ok(Py::new(py, LazyArray::of(recipe))?.into_any())
            }
            None => Ok(self.data(py)?.call_method1("transpose", axes)?.unbind()),
        }
    }

    /// The array without length-1 axes, as numpy's `squeeze(axis)`.
    #[pyo3(signature = (axis=None))]
    fn squeeze(&self, py: Python<'_>, axis: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let numpy_does = |array: &Bound<'_, PyAny>| -> PyResult<Py<PyAny>> {
            let kwargs = PyDict::new(py);
            kwargs.set_item("axis", axis)?;
            Ok(array.call_method("squeeze", (), Some(&kwargs))?.unbind())
        };
        if let Some(array) = self.cache.get(py) {
            return numpy_does(array.bind(py));
        }
        // numpy takes axis 0 or -1 of a 0-d array alone, so it answers those.
        let zero_d = self.recipe.ndim() == 0 && axis.is_some_and(|x| !x.is_none());
        match LazyArray::squeeze_axes(axis).filter(|_| !zero_d) {
            Some(axes) => {
                let recipe = self.recipe.squeezed(axes.as_deref());
                LazyArray::lazy(py, recipe.map_err(|e| to_py(py, e, None))?)
            }
            None => numpy_does(self.data(py)?),
        }
    }

    /// The array in a new shape, as numpy's `reshape`; read nothing for
    /// while that only adds axes of length 1 after its own.
    #[pyo3(signature = (*shape, **kwargs))]
    fn reshape(
        &self,
        py: Python<'_>,
        shape: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let numpy_does = |array: &Bound<'_, PyAny>| -> PyResult<Py<PyAny>> {
            Ok(array.call_method("reshape", shape, kwargs)?.unbind())
        };
        if let Some(array) = self.cache.get(py) {
            return numpy_does(array.bind(py));
        }
        let in_c_order = match kwargs {
            None => true,
            Some(given) => {
                let order = given.get_item("order")?;
                given.len() == 1 && order.is_some_and(|x| x.eq("C").unwrap_or(false))
            }
        };
        let own = self.recipe.shape();
        let appended = LazyArray::new_shape(shape).filter(|new| {
            new.len() >= own.len()
                && new[..own.len()] == own[..]
                && new[own.len()..].iter().all(|&n| n == 1)
        });
        match appended.filter(|_| in_c_order) {
            Some(new) => {
                let mut recipe = self.recipe.slice(&[]);
                for _ in own.len()..new.len() {
                    recipe = recipe.expand(recipe.ndim());
                }
                LazyArray::lazy(py, recipe)
            }
            None => numpy_does(self.data(py)?),
        }
    }

    /// A copy, as numpy's `copy()`: of an array not read yet, another lazy
    /// array of the same samples.
    #[pyo3(signature = (*args, **kwargs))]
    fn copy(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        if self.cache.get(py).is_none() && args.is_empty() && kwargs.is_none_or(|x| x.is_empty()) {
            return LazyArray::lazy(py, self.recipe.slice(&[]));
        }
        Ok(self.data(py)?.call_method("copy", args, kwargs)?.unbind())
    }

    /// numpy's functions, as on the array read; `broadcast_to` the shape it
    /// has gives the array itself, read nothing for.
    fn __array_function__(
        slf: &Bound<'_, Self>,
        func: &Bound<'_, PyAny>,
        types: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let ndarray = numpy(py)?.getattr("ndarray")?;
        let lazy = slf.get_type();
        // As numpy's arrays answer: for arrays and lazy arrays only.
        for kind in types.try_iter()? {
            let kind = kind?;
            if !kind.is(&lazy) && !kind.cast::<PyType>()?.is_subclass(&ndarray)? {
                return Ok(py.NotImplemented());
            }
        }
        if func.is(numpy(py)?.getattr("broadcast_to")?) && !slf.get().is_filled(py) {
            let shape = match kwargs.get_item("shape")? {
                Some(shape) => Some(shape),
                None => args.get_item(1).ok(),
            };
            let shape = shape.and_then(|x| LazyArray::shape_of(&x));
            let first = args.get_item(0).ok();
            if first.is_some_and(|x| x.is(slf)) && shape == Some(slf.get().recipe.shape()) {
                return Ok(slf.clone().into_any().unbind());
            }
        }
        Ok(func
            .getattr("_implementation")?
            .call(args, Some(kwargs))?
            .unbind())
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
        .map_err(|e| to_py(py, e, None))
}

/// How many stored members fills have read so far.
#[pyfunction]
pub fn lazy_reads() -> usize {
    fill::reads()
}
