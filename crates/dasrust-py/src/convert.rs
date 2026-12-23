//! Values across the boundary: Python and numpy scalars to and from engine
//! numbers, numpy arrays to and from stores and columns, dtypes.

use std::any::Any;
use std::sync::Arc;

use dasrust_core::coords::build::Step;
use dasrust_core::error::Error;
use dasrust_core::values::column::owned_buffer;
use dasrust_core::values::store::Held;
use dasrust_core::values::{Column, CoordDType, DType, Erased, Frac, Num, Opaque, Store};
use numpy::npyffi::{NpyTypes, PY_ARRAY_API, get_type_object};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyFloat, PyInt, PySlice, PyTuple};

use crate::buffer::{layout, view};
use crate::errors::to_py;
use crate::py::{call_kw, obj};

static NUMPY: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

pub fn numpy(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    NUMPY
        .get_or_try_init(py, || py.import("numpy").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// Read-only numpy bytes a store borrows, which nothing writes: a copy
/// only the holder holds, a view of the engine's own bytes, or objects,
/// whose bytes the engine never reads (`store_borrow`). The array stays
/// alive with it.
pub struct Holder {
    pub array: Py<PyAny>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: `ptr` only names read-only memory the array keeps alive, which
// any thread may read.
unsafe impl Send for Holder {}
unsafe impl Sync for Holder {}

// SAFETY: the array is C-contiguous and read-only, its bytes written by
// nothing (see `Holder`), and `array` keeps it alive at its address.
unsafe impl Held for Holder {
    fn bytes(&self) -> &[u8] {
        // The array is C-contiguous, read-only and kept alive by `array`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn taken(&self, flat: &[usize], shape: &[usize]) -> Option<Result<Store, Erased>> {
        let taken = Python::attach(|py| -> PyResult<Store> {
            let items = (self.array.bind(py))
                .call_method0("ravel")?
                .get_item(flat.to_vec())?;
            let mut out = items.call_method1("reshape", (PyTuple::new(py, shape)?,))?;
            // one object alone is read as numpy reads it, as dascore reads
            // the label `values[i]` gives, where numpy reads it as one; a
            // copy, as an array among the objects is another's
            if shape.is_empty() {
                let read = numpy(py)?.getattr("array")?.call1((items.get_item(0)?,))?;
                if read.getattr("ndim")?.extract::<usize>()? == 0 {
                    out = read;
                }
            }
            out.getattr("flags")?.setattr("writeable", false)?;
            store_of(&out, None)
        });
        // an object's own failure (its __array__ raising) is raised
        Some(taken.map_err(|e| -> Erased { Arc::new(e) }))
    }
}

impl Holder {
    /// Hold a C-contiguous, read-only array.
    fn new(array: &Bound<'_, PyAny>) -> PyResult<Holder> {
        let (ptr, shape, _, _) = layout(array)?;
        let descr = array.cast::<PyUntypedArray>()?.dtype();
        let len = match descr.has_object() {
            true => 0,
            false => shape.iter().product::<usize>() * descr.itemsize(),
        };
        Ok(Holder {
            array: array.clone().unbind(),
            ptr: ptr as *const u8,
            len,
        })
    }
}

/// The dtype a numpy dtype object names, with its byte order.
pub fn dtype_in(dtype: &Bound<'_, PyAny>) -> PyResult<CoordDType> {
    let descr: String = dtype.getattr("str")?.extract()?;
    if let Some((dtype, big_endian)) = DType::parse(&descr) {
        return Ok(CoordDType { dtype, big_endian });
    }
    if !dtype.getattr("names")?.is_none() {
        let msg = "dasrust coordinates do not hold record arrays.";
        return Err(PyTypeError::new_err(msg));
    }
    let opaque = Opaque {
        descr: descr.into(),
        name: dtype.str()?.to_string().into(),
        itemsize: dtype.getattr("itemsize")?.extract()?,
        kind: dtype.getattr("kind")?.extract()?,
    };
    Ok(CoordDType::native(DType::Opaque(opaque)))
}

/// The numpy dtype object of a coordinate dtype.
pub fn dtype_out<'py>(py: Python<'py>, dtype: &CoordDType) -> PyResult<Bound<'py, PyAny>> {
    Ok(descr_out(py, dtype)?.into_any())
}

fn descr_out<'py>(py: Python<'py>, dtype: &CoordDType) -> PyResult<Bound<'py, PyArrayDescr>> {
    let descr = match &dtype.dtype {
        DType::Opaque(o) => o.descr.to_string(),
        other => other.descr(dtype.big_endian),
    };
    PyArrayDescr::new(py, descr.as_str())
}

/// The dtype a store holds its labels in.
pub fn store_dtype(store: &Store) -> CoordDType {
    CoordDType {
        dtype: store.dtype.clone(),
        big_endian: store.big_endian,
    }
}

/// A store of a copy of this array, as dascore's `_store` copies.
pub fn store_copy(array: &Bound<'_, PyAny>) -> PyResult<Arc<Store>> {
    let py = array.py();
    let kwargs = [("copy", obj(py, true)?), ("order", obj(py, "C")?)];
    let copy = call_kw(&numpy(py)?.getattr("array")?, (array,), &kwargs)?;
    copy.getattr("flags")?.setattr("writeable", false)?;
    store_held(&copy, None)
}

/// A store borrowing an array whose bytes nothing can write, under an id
/// taken on trust: C-contiguous labels the engine owns, or objects, whose
/// bytes the engine never reads. Any other is copied, as a store's cached
/// order, extremes and id rest on its labels.
pub fn store_borrow(array: &Bound<'_, PyAny>, id: &str) -> PyResult<Arc<Store>> {
    let (_, _, _, writeable) = layout(array)?;
    let held = array.cast::<PyUntypedArray>()?;
    let owned = held.dtype().has_object() || crate::buffer::of_engine(array)?;
    if held.is_c_contiguous() && !writeable && owned {
        return store_held(array, Some(id));
    }
    // ndarray.copy is C-ordered and, unlike ascontiguousarray, keeps a 0-d shape
    let copy = array.call_method0("copy")?;
    copy.getattr("flags")?.setattr("writeable", false)?;
    store_held(&copy, Some(id))
}

fn store_held(array: &Bound<'_, PyAny>, id: Option<&str>) -> PyResult<Arc<Store>> {
    store_of(array, id).map(Arc::new)
}

fn store_of(array: &Bound<'_, PyAny>, id: Option<&str>) -> PyResult<Store> {
    let dtype = dtype_in(&array.getattr("dtype")?)?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let holder: Arc<dyn Held> = Arc::new(Holder::new(array)?);
    let id = match (id, dtype.dtype.kind()) {
        (Some(id), _) => Some(id.to_string()),
        // an object array has no hash, so it is named by identity
        (None, 'O') => Some(
            python!(array.py(), "uuid", "uuid4")?
                .call0()?
                .getattr("hex")?
                .extract()?,
        ),
        (None, _) => None,
    };
    let (d, big) = (dtype.dtype, dtype.big_endian);
    Ok(match id {
        Some(id) => Store::with_id(id.into(), d, big, shape, holder),
        None => Store::hashed(d, big, shape, holder),
    })
}

/// The array a store holds, as numpy has it: a read-only view of the
/// store's bytes, so no Python object can make them writable or move them;
/// an object array, which the engine never reads, is the array it holds.
pub fn store_array<'py>(py: Python<'py>, store: &Store) -> PyResult<Bound<'py, PyAny>> {
    if let Some(holder) = store.buffer().as_any().downcast_ref::<Holder>()
        && store.dtype.kind() == 'O'
    {
        return Ok(holder.array.bind(py).clone());
    }
    let descr = descr_out(py, &store_dtype(store))?;
    let strides = c_strides(&store.shape, descr.itemsize() as isize);
    view(py, store.buffer(), descr, 0, &store.shape, &strides)
}

/// The byte strides of a C-ordered array of this shape whose last axis
/// steps `last` bytes.
fn c_strides(shape: &[usize], last: isize) -> Vec<isize> {
    let mut out = vec![last; shape.len()];
    for k in (1..shape.len()).rev() {
        out[k - 1] = out[k] * shape[k] as isize;
    }
    out
}

/// A read-only numpy array of a column, in a coordinate's dtype and order:
/// a view of the column's buffer, copied only into a big-endian order.
pub fn column_out<'py>(
    py: Python<'py>,
    column: &Column,
    dtype: &CoordDType,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let descr = descr_out(py, &CoordDType::native(column.dtype()))?;
    let (buffer, start, stride) = column.layout();
    let item = descr.itemsize();
    let strides = c_strides(shape, item as isize * stride);
    let mut array = view(py, buffer, descr, start * item, shape, &strides)?;
    if dtype.big_endian && column.dtype() == dtype.dtype && item > 1 {
        array = array.call_method1("astype", (dtype_out(py, dtype)?,))?;
        array.getattr("flags")?.setattr("writeable", false)?;
    }
    Ok(array)
}

/// A 1-D array of a column in its own dtype.
pub fn flat_out<'py>(py: Python<'py>, column: &Column) -> PyResult<Bound<'py, PyAny>> {
    column_out(
        py,
        column,
        &CoordDType::native(column.dtype()),
        &[column.len()],
    )
}

/// A 1-D int64 array of positions.
pub fn ints_out(py: Python<'_>, positions: Vec<i64>) -> PyResult<Bound<'_, PyAny>> {
    flat_out(py, &Column::i64s(positions))
}

/// `values[offset:stop:stride]`, a view of a stored array.
pub fn window_view<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    offset: i64,
    count: i64,
    stride: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let stop = Some(offset + count * stride).filter(|s| *s >= 0);
    array.get_item(py.get_type::<PySlice>().call1((offset, stop, stride))?)
}

/// Numbers, as a column of their own dtype (at least 1-D). No values of
/// another kind are no numbers.
pub fn column_in(values: &Bound<'_, PyAny>) -> PyResult<Column> {
    let values = numpy(values.py())?
        .getattr("atleast_1d")?
        .call1((values,))?;
    let store = store_copy(&values)?;
    let none = || {
        values
            .len()
            .is_ok_and(|n| n == 0)
            .then(|| Column::f64s(vec![]))
    };
    let column = store.column().cloned().or_else(none);
    column.ok_or_else(|| PyTypeError::new_err("the values to query by are numbers"))
}

/// Integer positions, flattened, as int64.
pub fn positions_in(positions: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let as_ints = positions.getattr("astype")?;
    let copy = PyBool::new(positions.py(), false).to_owned().into_any();
    let ints = call_kw(&as_ints, ("int64",), &[("copy", copy)])?.call_method0("ravel")?;
    match column_in(&ints)? {
        Column::I64(v) => Ok(v.to_vec()),
        _ => Err(PyValueError::new_err("an int64 array reads as int64")),
    }
}

/// A shape: a sequence of non-negative lengths, each one an index holds.
pub fn shape_in(shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let items: Vec<Bound<'_, PyAny>> = shape.try_iter()?.collect::<PyResult<_>>()?;
    let mut out = vec![];
    for item in &items {
        let bad = item.is_instance_of::<PyBool>();
        match item.extract::<i128>() {
            Ok(value) if !bad && value >= 0 => match usize::try_from(value) {
                Ok(n) => out.push(n),
                Err(_) => {
                    let msg = "cannot fit 'int' into an index-sized integer";
                    return Err(PyOverflowError::new_err(msg));
                }
            },
            _ => {
                let shown = PyTuple::new(shape.py(), &items)?.repr()?;
                let msg = format!("A shape holds non-negative integers, not {shown}.");
                return Err(to_py(shape.py(), Error::coord(msg), None));
            }
        }
    }
    Ok(out)
}

/// The elements a shape holds, as Python counts them, past any machine size.
pub fn size_out<'py>(py: Python<'py>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    match dasrust_core::values::store::elements(shape) {
        usize::MAX => python!(py, "math", "prod")?.call1((PyTuple::new(py, shape)?,)),
        n => n.into_bound_py_any(py),
    }
}

/// A Python or numpy number; a one-element array is its one value, as
/// `_maybe_unpack` reads it.
pub fn num_in(value: &Bound<'_, PyAny>) -> PyResult<Num> {
    scalar_in(&unboxed(value)?)
}

/// A one-element array's one value; anything else as it is.
fn unboxed<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    match value.cast::<PyUntypedArray>() {
        Ok(array) if array.len() == 1 => value.getattr("flat")?.get_item(0),
        _ => Ok(value.clone()),
    }
}

fn scalar_in(value: &Bound<'_, PyAny>) -> PyResult<Num> {
    let py = value.py();
    // SAFETY: numpy's scalar base type, read while attached.
    let generic = unsafe { get_type_object(py, NpyTypes::PyGenericArrType_Type) };
    if unsafe { ffi::PyObject_TypeCheck(value.as_ptr(), generic) } != 0 {
        // SAFETY: a numpy scalar states its descriptor.
        let descr = unsafe { PY_ARRAY_API.PyArray_DescrFromScalar(py, value.as_ptr()) };
        let descr = unsafe { Bound::from_owned_ptr_or_err(py, descr.cast()) }?;
        let dtype = dtype_in(&descr)?.dtype;
        if dtype.num_ty().is_none() {
            let msg = format!("dasrust cannot compute with {dtype} scalars");
            return Err(PyTypeError::new_err(msg));
        }
        let mut bytes = vec![0u8; dtype.itemsize()];
        // SAFETY: the bytes hold one item of the scalar's numeric type.
        unsafe {
            PY_ARRAY_API.PyArray_ScalarAsCtype(py, value.as_ptr(), bytes.as_mut_ptr().cast())
        };
        let column = Column::from_bytes(&dtype, false, &owned_buffer(bytes));
        return Ok(column.expect("a numeric dtype").get(0));
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Num::Bool(value.is_truthy()?));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Num::PyInt(value.extract()?));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Num::PyFloat(value.extract()?));
    }
    let kind = value.get_type().name()?;
    Err(PyTypeError::new_err(format!(
        "dasrust cannot read a {kind} as a number"
    )))
}

/// A number, or None for None.
pub fn opt_num(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Num>> {
    match value {
        Some(v) if !v.is_none() => num_in(v).map(Some),
        _ => Ok(None),
    }
}

/// A step: a Fraction or a `(numerator, denominator)` tuple is exact.
pub fn step_in(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Step>> {
    let Some(value) = value.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let value = &unboxed(value)?;
    let fraction = python!(value.py(), "fractions", "Fraction")?;
    let value = match value.cast::<PyTuple>() {
        // Fraction(*pair) refuses what is no fraction, as dascore's does
        Ok(pair) => {
            let reduced = fraction.call1(pair)?;
            if let (Ok(a), Ok(b)) = (pair.get_item(0)?.extract(), pair.get_item(1)?.extract()) {
                return Ok(Some(Step::Pair(a, b)));
            }
            // fractions, or integers past an i128: the fraction they make
            reduced
        }
        Err(_) => value.clone(),
    };
    let value = &value;
    if value.is_instance(fraction)? {
        let (num, den) = (value.getattr("numerator")?, value.getattr("denominator")?);
        return Ok(Some(Step::Frac(Frac::new(num.extract()?, den.extract()?))));
    }
    num_in(value).map(|n| Some(Step::Num(n)))
}

/// A Python `Fraction`.
pub fn frac_out(py: Python<'_>, value: Frac) -> PyResult<Bound<'_, PyAny>> {
    python!(py, "fractions", "Fraction")?.call1((value.num, value.den))
}

/// A number as the numpy scalar, or Python number, it is.
pub fn num_out(py: Python<'_>, value: Num) -> PyResult<Bound<'_, PyAny>> {
    match (value, value.array_bytes()) {
        (Num::PyInt(v), _) => obj(py, v),
        (Num::PyFloat(x), _) => obj(py, x),
        (_, Some((descr, mut bytes))) => {
            let descr = PyArrayDescr::new(py, descr.as_str())?;
            // SAFETY: the bytes are one item of the descriptor, which numpy copies.
            unsafe {
                let scalar = PY_ARRAY_API.PyArray_Scalar(
                    py,
                    bytes.as_mut_ptr().cast(),
                    descr.as_dtype_ptr(),
                    std::ptr::null_mut(),
                );
                Bound::from_owned_ptr_or_err(py, scalar)
            }
        }
        (_, None) => Err(PyTypeError::new_err("a numpy number has bytes")),
    }
}

/// A number, or None.
pub fn opt_num_out(py: Python<'_>, value: Option<Num>) -> PyResult<Bound<'_, PyAny>> {
    value.map_or_else(|| Ok(crate::py::none(py)), |v| num_out(py, v))
}

/// A step back to Python: a number, a Fraction or the tuple given.
pub fn step_out(py: Python<'_>, step: Step) -> PyResult<Bound<'_, PyAny>> {
    match step {
        Step::Num(n) => num_out(py, n),
        Step::Frac(f) => frac_out(py, f),
        Step::Pair(a, b) => obj(py, (a, b)),
    }
}
