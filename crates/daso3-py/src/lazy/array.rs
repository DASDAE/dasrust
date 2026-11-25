//! The `LazyArray` pyclass: a recipe read once, then held, with numpy's
//! protocol.

use std::sync::atomic::{AtomicUsize, Ordering};

use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::Plain;
use daso3_core::lazy::{fill, stride};
use daso3_core::values::DType;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PyInt, PyList, PySlice, PyTuple, PyType};

use super::columns::from_columns;
use super::dascore::{recipe_of, source_recipe};
use super::host::filled;
use super::memory::memory_recipe;
use super::sample_dtype;
use crate::convert::{dtype_out, numpy, positions_in};
use crate::errors::to_py;

/// A key as the step-one box of the array it reads, what it takes of each
/// axis of that box, and the key taking that from the box as numpy reads
/// it (an ellipsis where it was).
type Boxed<'py> = (
    Vec<(i64, i64)>,
    Vec<Bound<'py, PyAny>>,
    Vec<Bound<'py, PyAny>>,
);

/// The bytes of the base a stepped read fills at a time.
const BLOCK_BYTES: i64 = 64 << 20;

/// The slice taking samples from `first` by `step` of an axis `length`
/// long, to its end in that direction.
fn taken<'py>(py: Python<'py>, first: i64, step: i64, length: i64) -> PyResult<Bound<'py, PyAny>> {
    let stop = (step > 0).then_some(length);
    python!(py, "builtins", "slice")?.call1((first, stop, step))
}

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

    /// The array an `ArraySource` names, read by plain reads at the rows the
    /// engine `found` where the source records no offsets, while the file
    /// is the one they were found in.
    pub(crate) fn found(source: &Bound<'_, PyAny>, found: Option<Plain>) -> PyResult<LazyArray> {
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

    /// A new lazy array of `recipe`, as a Python object the cycle collector
    /// leaves alone: it traverses none of a lazy array's fields, so the
    /// array closes no cycle it could find, and a rechunk makes millions.
    pub(crate) fn lazy(py: Python<'_>, recipe: Recipe) -> PyResult<Py<PyAny>> {
        let out = Py::new(py, LazyArray::of(recipe))?;
        // SAFETY: a live object of a collected type, the interpreter attached.
        unsafe { pyo3::ffi::PyObject_GC_UnTrack(out.as_ptr().cast()) };
        Ok(out.into_any())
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

    /// A key of slices of any step, integers, an ellipsis and at most one
    /// 1-D array of integers, as the step-one box of the array it reads and
    /// the key taking its samples from that box; None for any other key.
    fn boxed<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Option<Boxed<'py>>> {
        let py = key.py();
        let items: Vec<Bound<'py, PyAny>> = match key.cast::<PyTuple>() {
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
        let slice = python!(py, "builtins", "slice")?;
        let whole = slice.call1((py.None(),))?;
        let (mut spans, mut rest, mut key) = (vec![], vec![], vec![]);
        let mut arrays = 0;
        for item in items {
            if item.is_instance_of::<PyEllipsis>() {
                for _ in explicit..shape.len() {
                    spans.push((0, shape[spans.len()]));
                    rest.push(whole.clone());
                }
                // it parts the advanced indices around it, as numpy places them
                key.push(item);
                continue;
            }
            let n = shape[spans.len()];
            if let Ok(s) = item.cast::<PySlice>() {
                let found = s.indices(n as isize)?;
                let step = found.step as i64;
                let (lo, hi, first) =
                    stride::bounding(found.start as i64, step, found.slicelength as i64);
                spans.push((lo, hi));
                // the same samples, counted from the box's first
                rest.push(taken(py, first, step, hi - lo)?);
                key.push(rest[rest.len() - 1].clone());
                continue;
            }
            if let Some(i) = LazyArray::int_of(&item) {
                let at = if i < 0 { i + n } else { i };
                if !(0..n).contains(&at) {
                    return Ok(None);
                }
                spans.push((at, at + 1));
                rest.push(PyInt::new(py, 0).into_any());
                key.push(rest[rest.len() - 1].clone());
                continue;
            }
            // one array of integers
            let array = numpy(py)?.getattr("asarray")?.call1((&item,))?;
            let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
            let flat = array.getattr("ndim")?.extract::<usize>()? == 1;
            arrays += 1;
            if !matches!(kind.as_str(), "i" | "u") || !flat || arrays > 1 {
                return Ok(None);
            }
            let values: Vec<i64> = array.call_method0("tolist")?.extract()?;
            let mut at = values.clone();
            for v in at.iter_mut() {
                *v = if *v < 0 { *v + n } else { *v };
            }
            if at.iter().any(|v| !(0..n).contains(v)) {
                return Ok(None);
            }
            let (lo, hi) = match (at.iter().min(), at.iter().max()) {
                (Some(&lo), Some(&hi)) => (lo, hi + 1),
                _ => (0, 0),
            };
            spans.push((lo, hi));
            let taken: Vec<i64> = at.iter().map(|v| v - lo).collect();
            rest.push(numpy(py)?.getattr("asarray")?.call1((taken, "int64"))?);
            key.push(rest[rest.len() - 1].clone());
        }
        while spans.len() < shape.len() {
            spans.push((0, shape[spans.len()]));
            rest.push(whole.clone());
        }
        Ok(Some((spans, rest, key)))
    }

    /// The samples a key takes of the box `spans` of the array, `rest` of
    /// each axis: read in blocks along the joined axis where it takes
    /// slices alone, each strided into an output of its size; else the box
    /// read whole and indexed by `key`.
    fn read_boxed<'py>(
        &self,
        py: Python<'py>,
        (spans, rest, key): Boxed<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let boxed = self.recipe.slice(&spans);
        let mut steps = vec![];
        for (r, &n) in rest.iter().zip(&boxed.shape()) {
            match r.cast::<PySlice>() {
                Ok(s) => steps.push(s.indices(n as isize)?),
                _ => {
                    let whole = LazyArray::of(boxed);
                    return whole.data(py)?.get_item(PyTuple::new(py, key)?);
                }
            }
        }
        let shape = boxed.shape();
        let axis = boxed.joined_axis().unwrap_or(0);
        let np = numpy(py)?;
        let counts: Vec<i64> = steps.iter().map(|s| s.slicelength as i64).collect();
        let out = np
            .getattr("empty")?
            .call1((counts.clone(), dtype_out(py, boxed.dtype())?))?;
        let (start, step) = (steps[axis].start as i64, steps[axis].step as i64);
        // the output's samples a block gives, by the bytes of the rows it reads
        let row = boxed.dtype().dtype.itemsize() as i64
            * shape
                .iter()
                .enumerate()
                .filter(|(a, _)| *a != axis)
                .map(|(_, n)| n)
                .product::<i64>();
        let per = BLOCK_BYTES / (row * step.abs()).max(1);
        let slice = python!(py, "builtins", "slice")?;
        for b in stride::blocks(start, step, counts[axis], per) {
            let mut window: Vec<(i64, i64)> = shape.iter().map(|&n| (0, n)).collect();
            window[axis] = b.rows;
            let block = LazyArray::of(boxed.slice(&window));
            let mut each = rest.clone();
            each[axis] = taken(py, b.first, step, b.rows.1 - b.rows.0)?;
            let mut placed: Vec<Bound<'py, PyAny>> = (0..counts.len())
                .map(|_| slice.call1((py.None(),)))
                .collect::<PyResult<_>>()?;
            placed[axis] = slice.call1(b.out)?;
            let values = block.data(py)?.get_item(PyTuple::new(py, each)?)?;
            out.set_item(PyTuple::new(py, placed)?, values)?;
        }
        Ok(out)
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
        if let Some(spans) = self.spans(key)? {
            return Ok(Py::new(py, LazyArray::of(self.recipe.slice(&spans)))?.into_any());
        }
        match self.boxed(key)? {
            Some(boxed) => Ok(self.read_boxed(py, boxed)?.unbind()),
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

    /// The array dascore's `Recipe.from_columns` describes: one member per
    /// row of the columns, laid end to end along `axis`, nothing made per
    /// member. See <https://dascore.org/api/dascore/lazy/recipe/Recipe.html>.
    #[staticmethod]
    #[pyo3(signature = (path, shape, **kwargs))]
    fn from_columns(
        path: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<LazyArray> {
        let kwargs = match kwargs {
            Some(given) => given.clone(),
            None => PyDict::new(path.py()),
        };
        from_columns(path, shape, &kwargs).map(LazyArray::of)
    }

    /// The array cut at `bounds` along `axis`, as dascore's
    /// `Recipe.rechunk` cuts it: a sequence of `len(bounds) - 1` arrays,
    /// each made when it is asked for.
    #[pyo3(signature = (bounds, axis=0))]
    fn rechunk(
        &self,
        py: Python<'_>,
        bounds: &Bound<'_, PyAny>,
        axis: i64,
    ) -> PyResult<LazyPieces> {
        let shape = self.recipe.shape();
        let ndim = shape.len() as i64;
        let at = if axis < 0 { axis + ndim } else { axis };
        if !(0..ndim).contains(&at) {
            let msg = format!("Axis {axis} is outside an array of {ndim} dimensions.");
            return Err(to_py(py, daso3_core::error::Error::parameter(msg), None));
        }
        let slabs = py.detach(|| self.recipe.slabs_along(at as usize));
        if !slabs.map_err(|e| to_py(py, e, None))? {
            let msg = format!(
                "Rechunking axis {at} needs members which are full width slabs stacked along it."
            );
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(msg));
        }
        let given = numpy(py)?.getattr("asarray")?.call1((bounds, "int64"))?;
        let cuts = positions_in(&given)?;
        let fail = |msg: String| Err(to_py(py, daso3_core::error::Error::parameter(msg), None));
        if cuts.len() < 2 {
            return fail("Rechunking takes at least two bounds, which are the ends.".into());
        }
        if cuts.windows(2).any(|w| w[1] <= w[0]) {
            let msg = "Rechunking into overlapping or empty pieces is not supported.";
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(msg));
        }
        if cuts[0] < 0 || cuts[cuts.len() - 1] > shape[at as usize] {
            let shown = given.call_method1("reshape", (-1,))?.str()?;
            return fail(format!("Bounds {shown} fall outside the array."));
        }
        Ok(LazyPieces {
            array: LazyArray::of(self.recipe.slice(&[])),
            held: self.cache.get(py).map(|x| x.clone_ref(py)),
            axis: at as usize,
            cuts,
        })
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

/// The pieces a lazy array is cut into along one axis, each made as a lazy
/// array of its window when it is asked for: dascore's `RecipeTable` of a
/// rechunk, as a sequence.
#[pyclass(frozen, module = "daso3.lazy", name = "LazyPieces", sequence)]
pub struct LazyPieces {
    array: LazyArray,
    /// The array read, where it had been when cut.
    held: Option<Py<PyAny>>,
    axis: usize,
    cuts: Vec<i64>,
}

impl LazyPieces {
    /// Piece `row`, which is in range.
    fn piece(&self, py: Python<'_>, row: usize) -> PyResult<Py<PyAny>> {
        let span = (self.cuts[row], self.cuts[row + 1]);
        if let Some(held) = &self.held {
            let whole = python!(py, "builtins", "slice")?.call1((py.None(),))?;
            let mut key: Vec<Bound<'_, PyAny>> = vec![whole; self.axis];
            key.push(python!(py, "builtins", "slice")?.call1(span)?);
            return Ok(held.bind(py).get_item(PyTuple::new(py, key)?)?.unbind());
        }
        let recipe = &self.array.recipe;
        let mut spans = Vec::with_capacity(self.axis + 1);
        spans.extend((0..self.axis).map(|a| (0, recipe.length_of(a))));
        spans.push(span);
        LazyArray::lazy(py, recipe.slice(&spans))
    }
}

#[pymethods]
impl LazyPieces {
    fn __len__(&self) -> usize {
        self.cuts.len() - 1
    }

    /// Piece `index`, an integer as `int` makes one.
    fn __getitem__(&self, py: Python<'_>, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let index = match index.is_exact_instance_of::<PyInt>() {
            true => index.clone(),
            false => python!(py, "builtins", "int")?.call1((index,))?,
        };
        let count = self.cuts.len() as i64 - 1;
        let row = index
            .extract::<i64>()
            .ok()
            .map(|i| if i < 0 { i + count } else { i });
        let Some(row) = row.filter(|r| (0..count).contains(r)) else {
            let msg = format!("Row {index} is outside a table of {count} arrays.");
            return Err(pyo3::exceptions::PyIndexError::new_err(msg));
        };
        self.piece(py, row as usize)
    }

    /// The pieces in order, each made as it is reached.
    fn __iter__(slf: Bound<'_, Self>) -> PiecesIter {
        PiecesIter {
            pieces: slf.unbind(),
            next: AtomicUsize::new(0),
        }
    }

    fn __repr__(&self) -> String {
        format!("LazyPieces({} arrays)", self.cuts.len() - 1)
    }
}

/// An iterator over a rechunk's pieces.
#[pyclass(frozen, module = "daso3.lazy")]
pub struct PiecesIter {
    pieces: Py<LazyPieces>,
    next: AtomicUsize,
}

#[pymethods]
impl PiecesIter {
    fn __iter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let pieces = self.pieces.get();
        let row = self.next.fetch_add(1, Ordering::Relaxed);
        match row + 1 < pieces.cuts.len() {
            true => pieces.piece(py, row).map(Some),
            false => Ok(None),
        }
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
    let first = recipes.first().map(|r| r.dtype());
    // numpy's promotion of one native dtype is that dtype
    let alike = first.is_some_and(|d| {
        !d.big_endian
            && !matches!(d.dtype, DType::Opaque(_))
            && recipes.iter().all(|r| r.dtype() == d)
    });
    let promoted = match (first, alike) {
        (None, _) => None,
        (Some(d), true) => Some(d.clone()),
        (Some(_), false) => {
            let dtypes = recipes
                .iter()
                .map(|r| dtype_out(py, r.dtype()))
                .collect::<PyResult<Vec<_>>>()?;
            let result = numpy(py)?.getattr("result_type")?;
            Some(sample_dtype(&result.call1(PyTuple::new(py, dtypes)?)?)?)
        }
    };
    daso3_core::lazy::join::concat(&recipes, axis, promoted)
        .map(LazyArray::of)
        .map_err(|e| to_py(py, e, None))
}

/// The bytes a lazy array's members hold in memory, beside the array.
#[pyfunction]
pub fn lazy_held(array: &Bound<'_, LazyArray>) -> usize {
    array.get().recipe.heap_bytes()
}

/// How many stored members fills have read so far.
#[pyfunction]
pub fn lazy_reads() -> usize {
    fill::reads()
}
