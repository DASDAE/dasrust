//! `dasrust.Array`: patch data under the dasrust backend, its bytes in one
//! Arrow buffer. numpy reads it in place through the buffer protocol, Arrow
//! through the PyCapsule interface, and dascore's processing through its
//! `__array_namespace__`, which forwards to numpy over views of it and
//! wraps what numpy makes. It is read-only, as dascore's patch data are.
//! Its values may be pending: stored windows and engine steps chained on
//! them, made in one engine call when they are first read (`pending`).

mod arrow;
mod bridge;
mod kernels;
mod namespace;
mod pending;

pub use bridge::{kernel_counts, register_kernels};
pub use namespace::{Forward, Namespace};
pub use pending::{Origin, Pending};

use std::ffi::{CStr, c_int, c_void};
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow_buffer::Buffer;
use dasrust_core::kernels::dense::Dense;
use dasrust_core::layout::reach;
use numpy::npyffi::{NpyTypes, PY_ARRAY_API, get_type_object};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::PyTraverseError;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::buffer::layout;
use crate::convert::numpy;

/// An array whose bytes lie in an Arrow buffer, with numpy's dtype.
#[pyclass(frozen, module = "dasrust", name = "Array")]
pub struct Array {
    /// The values, once made.
    laid: PyOnceLock<Laid>,
    /// What makes them, for an array whose values were pending.
    pending: Option<Pending>,
    descr: Py<PyArrayDescr>,
    /// The buffer protocol's format, None for a dtype it cannot spell.
    format: Option<&'static CStr>,
    dims: Vec<usize>,
}

/// Values made: their bytes and layout, with the shape and strides as the
/// buffer protocol hands them out.
pub struct Laid {
    dense: Dense,
    shape: Vec<isize>,
    strides: Vec<isize>,
}

impl Laid {
    fn of(dense: Dense) -> Laid {
        Laid {
            shape: dense.shape().iter().map(|&n| n as isize).collect(),
            strides: dense.strides().to_vec(),
            dense,
        }
    }
}

/// The struct format of a numpy dtype, as numpy spells it for a buffer.
fn format_of(descr: &Bound<'_, PyArrayDescr>) -> Option<&'static CStr> {
    let swapped = descr.byteorder() == b'>';
    let code = match (descr.kind(), descr.itemsize(), swapped) {
        (b'b', 1, _) => c"?",
        (b'i', 1, _) => c"b",
        (b'u', 1, _) => c"B",
        (b'i', 2, false) => c"h",
        (b'i', 2, true) => c">h",
        (b'u', 2, false) => c"H",
        (b'u', 2, true) => c">H",
        (b'i', 4, false) => c"i",
        (b'i', 4, true) => c">i",
        (b'u', 4, false) => c"I",
        (b'u', 4, true) => c">I",
        (b'i', 8, false) => c"q",
        (b'i', 8, true) => c">q",
        (b'u', 8, false) => c"Q",
        (b'u', 8, true) => c">Q",
        (b'f', 2, false) => c"e",
        (b'f', 2, true) => c">e",
        (b'f', 4, false) => c"f",
        (b'f', 4, true) => c">f",
        (b'f', 8, false) => c"d",
        (b'f', 8, true) => c">d",
        (b'c', 8, false) => c"Zf",
        (b'c', 8, true) => c">Zf",
        (b'c', 16, false) => c"Zd",
        (b'c', 16, true) => c">Zd",
        _ => return None,
    };
    Some(code)
}

impl Array {
    fn new(dense: Dense, descr: Bound<'_, PyArrayDescr>) -> Array {
        let laid = PyOnceLock::new();
        let dims = dense.shape().to_vec();
        let _ = laid.set(descr.py(), Laid::of(dense));
        Array {
            laid,
            pending: None,
            format: format_of(&descr),
            descr: descr.unbind(),
            dims,
        }
    }

    /// An array of pending values, of `dims` and `descr`.
    pub fn of_pending(pending: Pending, dims: Vec<usize>, descr: Bound<'_, PyArrayDescr>) -> Array {
        Array {
            laid: PyOnceLock::new(),
            pending: Some(pending),
            format: format_of(&descr),
            descr: descr.unbind(),
            dims,
        }
    }

    /// The values, made now where they were pending.
    pub fn laid(&self, py: Python<'_>) -> PyResult<&Laid> {
        self.laid.get_or_try_init(py, || {
            let pending = self.pending.as_ref().expect("values made or pending");
            let dense = pending.run(py, self.descr.bind(py))?;
            dasrust_core::kernels::count::MATERIALIZED.add(1);
            Ok(Laid::of(dense))
        })
    }

    /// What makes the values, while they are pending.
    pub fn pending(&self, py: Python<'_>) -> Option<&Pending> {
        self.pending
            .as_ref()
            .filter(|_| self.laid.get(py).is_none())
    }

    /// What the values are made from, made yet or not; None for values
    /// that were given.
    pub fn origin(&self) -> Option<&Origin> {
        self.pending.as_ref().map(|p| &p.origin)
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The array a numpy array's bytes make, shared, not copied; the numpy
    /// array is kept alive with them and made read-only.
    pub fn of_numpy(array: &Bound<'_, PyAny>) -> PyResult<Array> {
        let descr = array.cast::<PyUntypedArray>()?.dtype();
        if descr.has_object() {
            return Err(PyTypeError::new_err("dasrust arrays do not hold objects."));
        }
        // held by the caller alone: a fresh result, which nothing else
        // (a view, an exported buffer) can write through
        // SAFETY: the count of an object the caller keeps alive
        let alone = unsafe { pyo3::ffi::Py_REFCNT(array.as_ptr()) } <= 1;
        let (ptr, shape, strides, writeable) = layout(array)?;
        if writeable {
            array.getattr("flags")?.setattr("writeable", false)?;
        }
        // bytes another array can still write are copied: the engine reads
        // them with the interpreter released
        if written_elsewhere(array, alone)? {
            let copied = numpy(array.py())?.getattr("array")?.call1((array,))?;
            return Array::of_numpy(&copied);
        }
        let itemsize = descr.itemsize();
        let (low, high) =
            reach(itemsize, &shape, &strides).expect("numpy's elements span an isize");
        let first = (ptr as isize + low) as *mut u8;
        let (buffer, offset) = match NonNull::new(first).filter(|_| high > low) {
            None => (Buffer::from(arrow_buffer::MutableBuffer::new(0)), 0),
            Some(start) => {
                let owner = Arc::new(AssertUnwindSafe(array.clone().unbind()));
                // SAFETY: numpy's elements lie in these bytes, which the
                // array kept as the owner holds alive, unwritten: read-only,
                // with no writer found (`written_elsewhere`, whose contract
                // leaves any other reference's writes to the caller).
                let held =
                    unsafe { Buffer::from_custom_allocation(start, (high - low) as usize, owner) };
                (held, (-low) as usize)
            }
        };
        let dense = Dense::viewing(buffer, offset, shape, strides, itemsize)
            .expect("numpy's elements lie in the bytes they span");
        Ok(Array::new(dense, descr))
    }

    /// The array of an engine buffer, of numpy's dtype `descr`.
    pub fn of_dense(dense: Dense, descr: Bound<'_, PyArrayDescr>) -> Array {
        Array::new(dense, descr)
    }

    pub fn dense(&self, py: Python<'_>) -> PyResult<&Dense> {
        Ok(&self.laid(py)?.dense)
    }

    pub fn descr<'py>(&self, py: Python<'py>) -> &Bound<'py, PyArrayDescr> {
        self.descr.bind(py)
    }

    /// A read-only numpy array viewing the bytes, the array as its base.
    pub fn view<'py>(slf: &Bound<'py, Array>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let me = slf.get();
        let laid = me.laid(py)?;
        let descr = me.descr.bind(py).clone();
        let mut dims = laid.shape.clone();
        let mut steps = laid.strides.clone();
        // SAFETY: the elements lie inside the buffer (`Dense::viewing`),
        // which the base keeps alive and nothing writes; flags of 0 make
        // the view read-only. NewFromDescr takes the descriptor's
        // reference and SetBaseObject the base's.
        unsafe {
            let subtype = get_type_object(py, NpyTypes::PyArray_Type);
            let array = PY_ARRAY_API.PyArray_NewFromDescr(
                py,
                subtype,
                descr.into_dtype_ptr(),
                dims.len() as c_int,
                dims.as_mut_ptr(),
                steps.as_mut_ptr(),
                laid.dense.ptr() as *mut c_void,
                0,
                std::ptr::null_mut(),
            );
            let array = Bound::from_owned_ptr_or_err(py, array)?;
            let base = slf.clone().into_ptr();
            if PY_ARRAY_API.PyArray_SetBaseObject(py, array.as_ptr().cast(), base) < 0 {
                return Err(PyErr::fetch(py));
            }
            Ok(array)
        }
    }
}

/// Whether an array's bytes belong to an array or buffer that can still be
/// written through: a writable numpy array among its bases, or at the end
/// of them a writable buffer or an object that cannot say (followed to its
/// own `base` where it has one, as numpy's `DummyArray` does). Where the
/// array is held by its caller alone (`alone`, a kernel's fresh result), a
/// writable base only it holds (what the kernel sliced its result from) is
/// made read-only instead, as nothing else can write it.
///
/// A writer found nowhere is taken at its word: data handed to dasrust must
/// not be written through another reference while dasrust reads them, as
/// with numpy's own loops that release the interpreter. A view made
/// writable before the array was frozen, or a flag set back, is the
/// caller's (`docs/design/kernels.md` §1).
fn written_elsewhere(array: &Bound<'_, PyAny>, alone: bool) -> PyResult<bool> {
    let ndarray = numpy(array.py())?.getattr("ndarray")?;
    let mut base = array.getattr("base")?;
    while !base.is_none() {
        if crate::buffer::engine_owned(&base) {
            return Ok(false);
        }
        if !base.is_instance(&ndarray)? {
            let view = python!(array.py(), "builtins", "memoryview")?.call1((&base,));
            if let Ok(view) = view {
                return Ok(!view.getattr("readonly")?.is_truthy()?);
            }
            match base.getattr("base") {
                Ok(inner) if !inner.is_none() => {
                    base = inner;
                    continue;
                }
                _ => return Ok(true),
            }
        }
        if base.getattr("flags")?.getattr("writeable")?.is_truthy()? {
            // held by the array below it and by `base` alone; SAFETY: the
            // count of an object `base` keeps alive
            if !alone || unsafe { pyo3::ffi::Py_REFCNT(base.as_ptr()) } > 2 {
                return Ok(true);
            }
            base.getattr("flags")?.setattr("writeable", false)?;
        }
        base = base.getattr("base")?;
    }
    Ok(false)
}

/// What numpy reads in place of a value: a view of an array, the items
/// of a tuple or list each so; anything else as it is.
pub fn unwrapped<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(array) = value.cast::<Array>() {
        return Array::view(array);
    }
    if let Ok(tuple) = value.cast::<PyTuple>()
        && tuple.iter().any(|x| x.is_instance_of::<Array>())
    {
        let items = tuple
            .iter()
            .map(|x| unwrapped(&x))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(value.py(), items)?.into_any());
    }
    if let Ok(list) = value.cast::<PyList>()
        && list.iter().any(|x| x.is_instance_of::<Array>())
    {
        let items = list
            .iter()
            .map(|x| unwrapped(&x))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyList::new(value.py(), items)?.into_any());
    }
    Ok(value.clone())
}

/// What numpy made, as dasrust hands it on: an array of numbers as a dasrust
/// array over its bytes, the items of a tuple or list each so, anything
/// else as it is.
pub fn wrapped<'py>(value: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if let Ok(array) = value.cast::<PyUntypedArray>() {
        if array.dtype().has_object() {
            return Ok(value);
        }
        return Ok(Bound::new(py, Array::of_numpy(&value)?)?.into_any());
    }
    if let Ok(tuple) = value.cast::<PyTuple>() {
        let items = tuple.iter().map(wrapped).collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, items)?.into_any());
    }
    if let Ok(list) = value.cast::<PyList>() {
        let items = list.iter().map(wrapped).collect::<PyResult<Vec<_>>>()?;
        return Ok(PyList::new(py, items)?.into_any());
    }
    Ok(value)
}

/// A dasrust array whose values nothing has read or chained on as dasrust's
/// lazy array of their recipe, which prints them read as the array does, so
/// a join composes it, reading nothing; anything else as it is.
pub fn as_lazy<'py>(value: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    let recipe = value.cast::<Array>().ok().and_then(|a| {
        a.get()
            .pending(py)
            .and_then(|p| p.unread())
            .map(|r| r.slice(&[]))
    });
    match recipe {
        Some(recipe) => Ok(crate::lazy::LazyArray::lazy(py, recipe, true)?.into_bound(py)),
        None => Ok(value),
    }
}

/// The array any value makes: a dasrust array as it is, anything else read
/// by numpy (`dascore.utils.array_api.to_numpy`) and held.
#[pyfunction]
pub fn as_array<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if value.is_instance_of::<Array>() {
        return Ok(value.clone());
    }
    let read = python!(value.py(), "dasrust._borrowed", "to_numpy")?.call1((value,))?;
    Ok(Bound::new(value.py(), Array::of_numpy(&read)?)?.into_any())
}

/// `numpy.<op>(a, b)` of views, wrapped.
fn binary<'py>(
    op: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    wrapped(op.call1((unwrapped(a)?, unwrapped(b)?))?)
}

#[pymethods]
impl Array {
    /// What a pending array holds of Python's, each step's processor, plan
    /// and bridge (its own references), to the collector: a processor
    /// holding its output ties them back to the array.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for c in self.pending.iter().flat_map(|p| &p.steps) {
            visit.call(&c.processor)?;
            visit.call(&c.plan)?;
            visit.call(&c.bridge)?;
        }
        Ok(())
    }

    #[new]
    fn py_new(data: &Bound<'_, PyAny>) -> PyResult<Array> {
        let py = data.py();
        if let Ok(array) = data.cast::<Array>() {
            let me = array.get();
            return Ok(Array::new(me.dense(py)?.clone(), me.descr.bind(py).clone()));
        }
        Array::of_numpy(&numpy(py)?.getattr("asarray")?.call1((data,))?)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.dims)
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        self.descr.bind(py).clone()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.dims.len()
    }

    #[getter]
    fn size(&self) -> usize {
        self.dims.iter().product()
    }

    #[getter]
    fn nbytes(&self, py: Python<'_>) -> usize {
        self.size() * self.itemsize(py)
    }

    #[getter]
    fn itemsize(&self, py: Python<'_>) -> usize {
        self.descr.bind(py).itemsize()
    }

    /// The device the bytes are on: the host's.
    #[getter]
    fn device(&self) -> &'static str {
        "cpu"
    }

    /// The array on a device; only the host's is one.
    #[pyo3(signature = (device, /, *, stream=None))]
    fn to_device<'py>(
        slf: &Bound<'py, Self>,
        device: &Bound<'py, PyAny>,
        stream: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let _ = stream;
        match device.extract::<String>().is_ok_and(|d| d == "cpu") {
            true => Ok(slf.clone()),
            false => Err(PyValueError::new_err(format!(
                "dasrust arrays are on the host ('cpu'), not {device}."
            ))),
        }
    }

    /// The namespace dascore's processing calls through: numpy's functions
    /// over views, their arrays wrapped.
    #[pyo3(signature = (*, api_version=None))]
    fn __array_namespace__<'py>(
        &self,
        py: Python<'py>,
        api_version: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Namespace>> {
        let _ = api_version;
        Namespace::top(py)
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        slf: &Bound<'py, Self>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let view = Array::view(slf)?;
        if dtype.is_none() && copy != Some(true) {
            return Ok(view);
        }
        let kwargs = PyDict::new(slf.py());
        kwargs.set_item("dtype", dtype)?;
        kwargs.set_item("copy", copy)?;
        numpy(slf.py())?
            .getattr("array")?
            .call((view,), Some(&kwargs))
    }

    /// The array as an Arrow array, through the PyCapsule interface: a
    /// primitive array for one axis, a fixed-shape tensor array (one tensor
    /// per sample of the first axis) for more.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        slf: &Bound<'py, Self>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = requested_schema;
        arrow::export(slf)
    }

    /// The bytes, read-only, through the buffer protocol.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        use pyo3::ffi::{
            PyBUF_ANY_CONTIGUOUS, PyBUF_C_CONTIGUOUS, PyBUF_F_CONTIGUOUS, PyBUF_FORMAT, PyBUF_ND,
            PyBUF_STRIDES, PyBUF_WRITABLE,
        };
        let me = slf.get();
        let laid = me.laid(slf.py())?;
        if flags & PyBUF_WRITABLE != 0 {
            return Err(PyBufferError::new_err("dasrust arrays are read-only."));
        }
        if flags & PyBUF_FORMAT != 0 && me.format.is_none() {
            let dtype = me.descr.bind(slf.py()).str()?;
            let msg = format!("A buffer cannot hold {dtype}; read it with numpy.asarray.");
            return Err(PyBufferError::new_err(msg));
        }
        let (c, f) = (laid.dense.is_c_contiguous(), laid.dense.is_f_contiguous());
        let asks = |kind: c_int| flags & kind == kind;
        let refused = (!c && (flags & PyBUF_STRIDES != PyBUF_STRIDES || asks(PyBUF_C_CONTIGUOUS)))
            || (asks(PyBUF_F_CONTIGUOUS) && !f)
            || (asks(PyBUF_ANY_CONTIGUOUS) && !(c || f));
        if refused {
            return Err(PyBufferError::new_err(
                "The array is not laid out as asked.",
            ));
        }
        let ndim = laid.dense.ndim() as c_int;
        // SAFETY: the protocol's struct, which the interpreter hands over
        // to be filled; the shape and strides live as long as the array,
        // which the view holds.
        unsafe {
            (*view).buf = laid.dense.ptr() as *mut c_void;
            (*view).obj = slf.clone().into_any().into_ptr();
            (*view).len = (laid.dense.size() * laid.dense.itemsize()) as isize;
            (*view).itemsize = laid.dense.itemsize() as isize;
            (*view).readonly = 1;
            (*view).ndim = ndim;
            (*view).format = match flags & PyBUF_FORMAT != 0 {
                true => me
                    .format
                    .map_or(std::ptr::null_mut(), |f| f.as_ptr() as *mut _),
                false => std::ptr::null_mut(),
            };
            let shaped = flags & PyBUF_ND != 0 && ndim > 0;
            (*view).shape = match shaped {
                true => laid.shape.as_ptr() as *mut isize,
                false => std::ptr::null_mut(),
            };
            (*view).strides = match shaped && flags & PyBUF_STRIDES == PyBUF_STRIDES {
                true => laid.strides.as_ptr() as *mut isize,
                false => std::ptr::null_mut(),
            };
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {}

    fn __len__(&self) -> PyResult<usize> {
        match self.dims.first() {
            Some(&n) => Ok(n),
            None => Err(PyTypeError::new_err("len() of unsized object")),
        }
    }

    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        wrapped(Array::view(slf)?.get_item(unwrapped(key)?)?)
    }

    fn __setitem__(&self, _key: &Bound<'_, PyAny>, _value: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(PyValueError::new_err("assignment destination is read-only"))
    }

    fn __richcmp__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        let view = Array::view(slf)?;
        wrapped(view.rich_compare(unwrapped(other)?, op)?)
    }

    fn __add__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "add")?, slf.as_any(), other)
    }

    fn __radd__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "add")?, other, slf.as_any())
    }

    fn __sub__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "sub")?, slf.as_any(), other)
    }

    fn __rsub__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "sub")?, other, slf.as_any())
    }

    fn __mul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "mul")?, slf.as_any(), other)
    }

    fn __rmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "mul")?, other, slf.as_any())
    }

    fn __matmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "matmul")?,
            slf.as_any(),
            other,
        )
    }

    fn __rmatmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "matmul")?,
            other,
            slf.as_any(),
        )
    }

    fn __truediv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "truediv")?,
            slf.as_any(),
            other,
        )
    }

    fn __rtruediv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "truediv")?,
            other,
            slf.as_any(),
        )
    }

    fn __floordiv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "floordiv")?,
            slf.as_any(),
            other,
        )
    }

    fn __rfloordiv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "floordiv")?,
            other,
            slf.as_any(),
        )
    }

    fn __mod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "mod")?, slf.as_any(), other)
    }

    fn __rmod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "mod")?, other, slf.as_any())
    }

    fn __lshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "lshift")?,
            slf.as_any(),
            other,
        )
    }

    fn __rlshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "lshift")?,
            other,
            slf.as_any(),
        )
    }

    fn __rshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "rshift")?,
            slf.as_any(),
            other,
        )
    }

    fn __rrshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(
            python!(slf.py(), "operator", "rshift")?,
            other,
            slf.as_any(),
        )
    }

    fn __and__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "and_")?, slf.as_any(), other)
    }

    fn __rand__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "and_")?, other, slf.as_any())
    }

    fn __or__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "or_")?, slf.as_any(), other)
    }

    fn __ror__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "or_")?, other, slf.as_any())
    }

    fn __xor__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "xor")?, slf.as_any(), other)
    }

    fn __rxor__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        binary(python!(slf.py(), "operator", "xor")?, other, slf.as_any())
    }

    fn __pow__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = modulo;
        binary(python!(slf.py(), "operator", "pow")?, slf.as_any(), other)
    }

    fn __rpow__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = modulo;
        binary(python!(slf.py(), "operator", "pow")?, other, slf.as_any())
    }

    fn __neg__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        wrapped(Array::view(slf)?.neg()?)
    }

    fn __pos__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        wrapped(Array::view(slf)?.pos()?)
    }

    fn __abs__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        wrapped(Array::view(slf)?.abs()?)
    }

    fn __invert__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        wrapped(Array::view(slf)?.bitnot()?)
    }

    fn __bool__(slf: &Bound<'_, Self>) -> PyResult<bool> {
        Array::view(slf)?.is_truthy()
    }

    fn __float__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        python!(slf.py(), "builtins", "float")?.call1((Array::view(slf)?,))
    }

    fn __int__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        python!(slf.py(), "builtins", "int")?.call1((Array::view(slf)?,))
    }

    fn __complex__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        python!(slf.py(), "builtins", "complex")?.call1((Array::view(slf)?,))
    }

    fn __index__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        python!(slf.py(), "operator", "index")?.call1((Array::view(slf)?,))
    }

    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Array::view(slf)?.try_iter()?.into_any())
    }

    fn __hash__(&self) -> PyResult<isize> {
        Err(PyTypeError::new_err("unhashable type: 'dasrust.Array'"))
    }

    /// numpy's array attributes and methods, on a view, their arrays wrapped.
    fn __getattr__<'py>(slf: &Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        // a probe of pending values (dascore's `_make_immutable`) reads none
        let probe = name == "flags" && slf.get().pending(slf.py()).is_some();
        if probe || name.starts_with("__") {
            let msg = format!("'dasrust.Array' object has no attribute '{name}'");
            return Err(pyo3::exceptions::PyAttributeError::new_err(msg));
        }
        let found = Array::view(slf)?.getattr(name)?;
        match found.is_callable() {
            true => Ok(Bound::new(slf.py(), Forward::of(found))?.into_any()),
            false => wrapped(found),
        }
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let shown = Array::view(slf)?.repr()?.to_string();
        Ok(format!("dasrust.{}", shown.replacen("array", "Array", 1)))
    }

    fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(Array::view(slf)?.str()?.to_string())
    }

    /// An array pickles as a numpy copy of its values.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let rebuild = py.import("dasrust._engine")?.getattr("as_array")?;
        let values = numpy(py)?.getattr("array")?.call1((Array::view(slf)?,))?;
        PyTuple::new(py, [rebuild, PyTuple::new(py, [values])?.into_any()])
    }
}
