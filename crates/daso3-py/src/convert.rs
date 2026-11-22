//! Values across the boundary: Python and numpy scalars to and from engine
//! numbers, numpy arrays to and from stores and columns, dtypes.

use std::any::Any;
use std::sync::Arc;

use daso3_core::coords::build::Step;
use daso3_core::coords::numeric::CoordDType;
use daso3_core::error::Error;
use daso3_core::values::store::Held;
use daso3_core::values::{Column, DType, FloatTy, Frac, IntTy, NAT, Num, Opaque, Store, TimeTy};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyFloat, PyInt, PySlice, PyTuple};

use crate::errors::to_py;
use crate::py::{call_kw, obj};

static NUMPY: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

pub fn numpy(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    NUMPY
        .get_or_try_init(py, || py.import("numpy").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// Read-only numpy bytes a store borrows; the array stays alive with it.
pub struct Holder {
    pub array: Py<PyAny>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: `ptr` only names read-only memory the array keeps alive, which
// any thread may read.
unsafe impl Send for Holder {}
unsafe impl Sync for Holder {}

// SAFETY: the array is C-contiguous and read-only, and `array` keeps it
// alive at its address.
unsafe impl Held for Holder {
    fn bytes(&self) -> &[u8] {
        // The array is C-contiguous, read-only and kept alive by `array`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Holder {
    /// Hold a C-contiguous, read-only array.
    fn new(array: &Bound<'_, PyAny>) -> PyResult<Holder> {
        let object: bool = array.getattr("dtype")?.getattr("hasobject")?.extract()?;
        let len = if object {
            0
        } else {
            array.getattr("nbytes")?.extract()?
        };
        let interface = array.getattr("__array_interface__")?;
        let ptr: usize = interface.get_item("data")?.get_item(0)?.extract()?;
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
        let msg = "daso3 coordinates do not hold record arrays.";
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
    let descr = match &dtype.dtype {
        DType::Opaque(o) => o.descr.to_string(),
        other => other.descr(dtype.big_endian),
    };
    numpy(py)?.getattr("dtype")?.call1((descr,))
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

/// A store borrowing a read-only array, under an id taken on trust, or
/// copying it where it is not C-contiguous.
pub fn store_borrow(array: &Bound<'_, PyAny>, id: &str) -> PyResult<Arc<Store>> {
    let flags = array.getattr("flags")?;
    let c: bool = flags.getattr("c_contiguous")?.extract()?;
    let writeable: bool = flags.getattr("writeable")?.extract()?;
    if c && !writeable {
        return store_held(array, Some(id));
    }
    let mut copy = numpy(array.py())?
        .getattr("ascontiguousarray")?
        .call1((array,))?;
    if copy.is(array) {
        copy = copy.call_method0("copy")?;
    }
    copy.getattr("flags")?.setattr("writeable", false)?;
    store_held(&copy, Some(id))
}

fn store_held(array: &Bound<'_, PyAny>, id: Option<&str>) -> PyResult<Arc<Store>> {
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
    Ok(Arc::new(match id {
        Some(id) => Store::with_id(id.into(), d, big, shape, holder),
        None => Store::hashed(d, big, shape, holder),
    }))
}

/// The array a store holds, as numpy has it: a read-only view of the
/// store's bytes through the engine's exporter, so no Python object can
/// make them writable or move them; an object array, which the engine
/// never reads, is the array it holds.
pub fn store_array<'py>(py: Python<'py>, store: &Store) -> PyResult<Bound<'py, PyAny>> {
    if let Some(holder) = store.buffer().as_any().downcast_ref::<Holder>() {
        if store.dtype.kind() == 'O' {
            return Ok(holder.array.bind(py).clone());
        }
    }
    let array = buffer_array(py, store.buffer(), &store_dtype(store))?;
    array.call_method1("reshape", (PyTuple::new(py, &store.shape)?,))
}

/// The whole of an engine buffer as a read-only array of `dtype`, its base
/// the object exporting the buffer.
fn buffer_array<'py>(
    py: Python<'py>,
    buffer: &daso3_core::values::store::Buffer,
    dtype: &CoordDType,
) -> PyResult<Bound<'py, PyAny>> {
    let bytes = Py::new(py, crate::buffer::Bytes::new(buffer.clone()))?;
    numpy(py)?
        .getattr("frombuffer")?
        .call1((bytes, dtype_out(py, dtype)?))
}

/// A read-only numpy array of a column, in a coordinate's dtype and order:
/// a view of the column's buffer, copied only into a big-endian order.
pub fn column_out<'py>(
    py: Python<'py>,
    column: &Column,
    dtype: &CoordDType,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let own = CoordDType::native(column.dtype());
    let (buffer, start, stride) = column.layout();
    let whole = buffer_array(py, buffer, &own)?;
    let mut array = window_view(py, &whole, start as i64, column.len() as i64, stride as i64)?;
    if dtype.big_endian && column.dtype() == dtype.dtype && own.dtype.itemsize() > 1 {
        array = array.call_method1("astype", (dtype_out(py, dtype)?,))?;
        array.getattr("flags")?.setattr("writeable", false)?;
    }
    array.call_method1("reshape", (PyTuple::new(py, shape)?,))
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

/// Numbers, as a column of their own dtype (at least 1-D).
pub fn column_in(values: &Bound<'_, PyAny>) -> PyResult<Column> {
    let values = numpy(values.py())?
        .getattr("atleast_1d")?
        .call1((values,))?;
    let store = store_copy(&values)?;
    let column = store.column().cloned();
    column.ok_or_else(|| PyTypeError::new_err("the values to query by are numbers"))
}

/// Integer positions, flattened, as int64.
pub fn positions_in(positions: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let ints = positions
        .call_method1("astype", ("int64",))?
        .call_method0("ravel")?;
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
    match daso3_core::values::store::elements(shape) {
        usize::MAX => python!(py, "math", "prod")?.call1((PyTuple::new(py, shape)?,)),
        n => n.into_bound_py_any(py),
    }
}

/// A Python or numpy number (`_maybe_unpack` reads a 0-d array as its value).
pub fn num_in(value: &Bound<'_, PyAny>) -> PyResult<Num> {
    let np = numpy(value.py())?;
    if value.is_instance(&np.getattr("generic")?)? {
        let item = || value.call_method0("item");
        return Ok(match dtype_in(&value.getattr("dtype")?)?.dtype {
            DType::Bool => Num::Bool(value.is_truthy()?),
            DType::Int(t) => Num::Int(item()?.extract()?, t),
            DType::Float(t) => Num::Float(value.call_method0("__float__")?.extract()?, t),
            DType::Time(t) => {
                let ticks = value
                    .call_method1("astype", ("int64",))?
                    .call_method0("item")?;
                Num::Time(ticks.extract()?, t)
            }
            other => {
                let msg = format!("daso3 cannot compute with {other} scalars");
                return Err(PyTypeError::new_err(msg));
            }
        });
    }
    if value.is_instance(&np.getattr("ndarray")?)?
        && value.getattr("size")?.extract::<usize>()? == 1
    {
        let item = value.get_item(PyTuple::empty(value.py()))?;
        if !item.is(value) {
            return num_in(&item);
        }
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
        "daso3 cannot read a {kind} as a number"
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
    let fraction = python!(value.py(), "fractions", "Fraction")?;
    if let Ok(pair) = value.cast::<PyTuple>() {
        // Fraction(*pair) refuses what is no fraction, as dascore's does
        fraction.call1(pair)?;
        if let (Ok(a), Ok(b)) = (pair.get_item(0)?.extract(), pair.get_item(1)?.extract()) {
            return Ok(Some(Step::Pair(a, b)));
        }
    }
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
    let np = numpy(py)?;
    match value {
        Num::Bool(b) => np.getattr("bool_")?.call1((b,)),
        Num::Int(v, t) => np.getattr(int_name(t))?.call1((v,)),
        Num::Float(x, FloatTy::F32) => np.getattr("float32")?.call1((x,)),
        Num::Float(x, FloatTy::F64) => np.getattr("float64")?.call1((x,)),
        Num::Time(v, t) => {
            let kind = np.getattr(if t.delta { "timedelta64" } else { "datetime64" })?;
            let unit = time_unit(t);
            if v == NAT {
                kind.call1(("NaT", unit))
            } else {
                kind.call1((v, unit))
            }
        }
        Num::PyInt(v) => obj(py, v),
        Num::PyFloat(x) => obj(py, x),
    }
}

/// A number, or None.
pub fn opt_num_out(py: Python<'_>, value: Option<Num>) -> PyResult<Bound<'_, PyAny>> {
    value.map_or_else(|| Ok(crate::py::none(py)), |v| num_out(py, v))
}

fn time_unit(t: TimeTy) -> String {
    let code = t.unit.code();
    if t.mult == 1 {
        code.to_string()
    } else {
        format!("{}{code}", t.mult)
    }
}

fn int_name(t: IntTy) -> String {
    format!("{}int{}", if t.signed { "" } else { "u" }, t.bits)
}

/// A step back to Python: a number, a Fraction or the tuple given.
pub fn step_out(py: Python<'_>, step: Step) -> PyResult<Bound<'_, PyAny>> {
    match step {
        Step::Num(n) => num_out(py, n),
        Step::Frac(f) => frac_out(py, f),
        Step::Pair(a, b) => obj(py, (a, b)),
    }
}
