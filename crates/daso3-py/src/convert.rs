//! Values across the boundary: Python and numpy scalars to and from engine
//! numbers, numpy arrays to and from stores and columns, dtypes.

use std::any::Any;
use std::sync::Arc;

use daso3_core::coords::build::Step;
use daso3_core::coords::numeric::CoordDType;
use daso3_core::values::store::Held;
use daso3_core::values::{Column, DType, FloatTy, Frac, IntTy, NAT, Num, Opaque, Store, TimeTy};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PySlice, PyTuple};

static NUMPY: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

pub fn numpy(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    NUMPY
        .get_or_try_init(py, || py.import("numpy").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// Read-only numpy bytes a store borrows; the array stays alive with it.
pub struct Holder {
    pub array: Py<PyAny>,
    ptr: usize,
    len: usize,
}

// SAFETY: the array is C-contiguous and read-only, and `array` keeps it
// alive at its address.
unsafe impl Held for Holder {
    fn bytes(&self) -> &[u8] {
        // The array is C-contiguous, read-only and kept alive by `array`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Holder {
    /// Hold a C-contiguous, read-only array.
    fn new(array: &Bound<'_, PyAny>) -> PyResult<Holder> {
        let object = array
            .getattr("dtype")?
            .getattr("hasobject")?
            .extract::<bool>()?;
        let len = if object {
            0
        } else {
            array.getattr("nbytes")?.extract::<usize>()?
        };
        let interface = array.getattr("__array_interface__")?;
        let ptr = interface
            .get_item("data")?
            .get_item(0)?
            .extract::<usize>()?;
        Ok(Holder {
            array: array.clone().unbind(),
            ptr,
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
        return Err(PyTypeError::new_err(
            "daso3 coordinates do not hold record arrays.",
        ));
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

/// A store of a copy of this array, as dascore's `_store` copies.
pub fn store_copy(array: &Bound<'_, PyAny>) -> PyResult<Arc<Store>> {
    let np = numpy(array.py())?;
    let kwargs = PyDict::new(array.py());
    kwargs.set_item("copy", true)?;
    kwargs.set_item("order", "C")?;
    let copy = np.getattr("array")?.call((array,), Some(&kwargs))?;
    copy.getattr("flags")?.setattr("writeable", false)?;
    store_held(&copy, None)
}

/// A store borrowing a read-only array, under an id taken on trust, or
/// copying it where it is not C-contiguous.
pub fn store_borrow(array: &Bound<'_, PyAny>, id: &str) -> PyResult<Arc<Store>> {
    let flags = array.getattr("flags")?;
    let c = flags.getattr("c_contiguous")?.extract::<bool>()?;
    let readonly = !flags.getattr("writeable")?.extract::<bool>()?;
    if c && readonly {
        return store_held(array, Some(id));
    }
    let np = numpy(array.py())?;
    let copy = np.getattr("ascontiguousarray")?.call1((array,))?;
    let copy = if copy.is(array) {
        copy.call_method0("copy")?
    } else {
        copy
    };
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
            array
                .py()
                .import("uuid")?
                .getattr("uuid4")?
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
    let dtype = CoordDType {
        dtype: store.dtype.clone(),
        big_endian: store.big_endian,
    };
    let array = buffer_array(py, store.buffer(), &dtype)?;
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

/// `values[offset:stop:stride]`, a view of a stored array.
pub fn window_view<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    offset: i64,
    count: i64,
    stride: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let stop = offset + count * stride;
    let stop = if stop >= 0 { Some(stop) } else { None };
    let start = offset.into_pyobject(py)?.into_any();
    let stop = stop.into_pyobject(py)?;
    let slice = py.get_type::<PySlice>().call1((start, stop, stride))?;
    array.get_item(slice)
}

/// A Python or numpy number (`_maybe_unpack` reads a 0-d array as its value).
pub fn num_in(value: &Bound<'_, PyAny>) -> PyResult<Num> {
    let np = numpy(value.py())?;
    if value.is_instance(&np.getattr("generic")?)? {
        let dtype = dtype_in(&value.getattr("dtype")?)?.dtype;
        return Ok(match dtype {
            DType::Bool => Num::Bool(value.is_truthy()?),
            DType::Int(t) => Num::Int(value.call_method0("item")?.extract()?, t),
            DType::Float(t) => Num::Float(value.call_method0("__float__")?.extract()?, t),
            DType::Time(t) => Num::Time(
                value
                    .call_method1("astype", ("int64",))?
                    .call_method0("item")?
                    .extract()?,
                t,
            ),
            other => {
                return Err(PyTypeError::new_err(format!(
                    "daso3 cannot compute with {other} scalars"
                )));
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
    let fractions = value.py().import("fractions")?.getattr("Fraction")?;
    if value.is_instance_of::<PyTuple>() {
        let f = fractions.call1(value.cast::<PyTuple>()?)?;
        if let (Ok(a), Ok(b)) = (
            value.get_item(0)?.extract::<i128>(),
            value.get_item(1)?.extract::<i128>(),
        ) {
            let _ = f;
            return Ok(Some(Step::Pair(a, b)));
        }
    }
    let fraction = if value.is_instance(&fractions)? {
        Some(value.clone())
    } else {
        None
    };
    match fraction {
        Some(f) => {
            let (num, den) = (
                f.getattr("numerator")?.extract()?,
                f.getattr("denominator")?.extract()?,
            );
            Ok(Some(Step::Frac(Frac::new(num, den))))
        }
        None => num_in(value).map(|n| Some(Step::Num(n))),
    }
}

/// A Python `Fraction`.
pub fn frac_out(py: Python<'_>, value: Frac) -> PyResult<Py<PyAny>> {
    let fraction = py.import("fractions")?.getattr("Fraction")?;
    Ok(fraction.call1((value.num, value.den))?.unbind())
}

fn time_unit(t: TimeTy) -> String {
    let code = t.unit.code();
    if t.mult == 1 {
        code.to_string()
    } else {
        format!("{}{code}", t.mult)
    }
}

/// A number as the numpy scalar, or Python number, it is.
pub fn num_out(py: Python<'_>, value: Num) -> PyResult<Py<PyAny>> {
    let np = numpy(py)?;
    let out = match value {
        Num::Bool(b) => np.getattr("bool_")?.call1((b,))?,
        Num::Int(v, t) => np.getattr(int_name(t))?.call1((v,))?,
        Num::Float(x, FloatTy::F32) => np.getattr("float32")?.call1((x,))?,
        Num::Float(x, FloatTy::F64) => np.getattr("float64")?.call1((x,))?,
        Num::Time(v, t) => {
            let kind = if t.delta { "timedelta64" } else { "datetime64" };
            let unit = time_unit(t);
            if v == NAT {
                np.getattr(kind)?.call1(("NaT", unit))?
            } else {
                np.getattr(kind)?.call1((v, unit))?
            }
        }
        Num::PyInt(v) => v.into_pyobject(py)?.into_any(),
        Num::PyFloat(x) => x.into_pyobject(py)?.into_any(),
    };
    Ok(out.unbind())
}

fn int_name(t: IntTy) -> String {
    format!("{}int{}", if t.signed { "" } else { "u" }, t.bits)
}

/// A unit string from Python: None or the canonical text.
pub fn units_in(value: Option<String>) -> Option<Arc<str>> {
    value.map(Arc::from)
}

/// A step back to Python: a number, a Fraction or the tuple given.
pub fn step_out(py: Python<'_>, step: Step) -> PyResult<Py<PyAny>> {
    match step {
        Step::Num(n) => num_out(py, n),
        Step::Frac(f) => frac_out(py, f),
        Step::Pair(a, b) => Ok((a, b).into_pyobject(py)?.into_any().unbind()),
    }
}
