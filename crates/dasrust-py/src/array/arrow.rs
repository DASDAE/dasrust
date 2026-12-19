//! A dasrust array as an Arrow array, through the PyCapsule interface.
//!
//! One axis is a primitive array; more are a fixed-shape tensor array
//! (`arrow.fixed_shape_tensor`), a tensor of the other axes per sample of
//! the first, whose values are the same C-ordered buffer, shared. Values
//! not native and C-ordered are copied once so they are; booleans are
//! packed into Arrow's bits. Arrow has no complex or record type, so those
//! are refused.

use std::collections::HashMap;

use arrow_buffer::BooleanBuffer;
use arrow_data::ArrayData;
use arrow_data::ffi::FFI_ArrowArray;
use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
use arrow_schema::ffi::FFI_ArrowSchema;
use arrow_schema::{ArrowError, DataType, Field, TimeUnit};
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyTuple};

use super::Array;
use crate::convert::numpy;

fn arrow_error(error: ArrowError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// The Arrow type of a numpy dtype's values, if Arrow has one.
fn value_type(descr: &Bound<'_, PyArrayDescr>) -> PyResult<Option<DataType>> {
    let unit = |descr: &Bound<'_, PyArrayDescr>| -> PyResult<Option<TimeUnit>> {
        let (unit, count): (String, i64) = python!(descr.py(), "numpy", "datetime_data")?
            .call1((descr,))?
            .extract()?;
        Ok(match (unit.as_str(), count) {
            ("s", 1) => Some(TimeUnit::Second),
            ("ms", 1) => Some(TimeUnit::Millisecond),
            ("us", 1) => Some(TimeUnit::Microsecond),
            ("ns", 1) => Some(TimeUnit::Nanosecond),
            _ => None,
        })
    };
    Ok(match (descr.kind(), descr.itemsize()) {
        (b'b', 1) => Some(DataType::Boolean),
        (b'i', 1) => Some(DataType::Int8),
        (b'i', 2) => Some(DataType::Int16),
        (b'i', 4) => Some(DataType::Int32),
        (b'i', 8) => Some(DataType::Int64),
        (b'u', 1) => Some(DataType::UInt8),
        (b'u', 2) => Some(DataType::UInt16),
        (b'u', 4) => Some(DataType::UInt32),
        (b'u', 8) => Some(DataType::UInt64),
        (b'f', 2) => Some(DataType::Float16),
        (b'f', 4) => Some(DataType::Float32),
        (b'f', 8) => Some(DataType::Float64),
        (b'M', 8) => unit(descr)?.map(|u| DataType::Timestamp(u, None)),
        (b'm', 8) => unit(descr)?.map(DataType::Duration),
        _ => None,
    })
}

/// The array's values, native and C-ordered: its own where they are.
fn laid_out<'py>(slf: &Bound<'py, Array>) -> PyResult<Bound<'py, Array>> {
    let py = slf.py();
    let me = slf.get();
    let native = me.descr(py).byteorder() != b'>';
    let dense = me.dense(py)?;
    let aligned = (dense.ptr() as usize).is_multiple_of(dense.itemsize().max(1));
    if native && aligned && dense.is_c_contiguous() {
        return Ok(slf.clone());
    }
    let kwargs = PyDict::new(py);
    let order = me.descr(py).call_method1("newbyteorder", ("=",))?;
    kwargs.set_item("dtype", order)?;
    kwargs.set_item("order", "C")?;
    // a new array, aligned: ascontiguousarray keeps contiguous bytes as they lie
    let copied = numpy(py)?
        .getattr("array")?
        .call((Array::view(slf)?,), Some(&kwargs))?;
    Bound::new(py, Array::of_numpy(&copied)?)
}

/// The schema and array capsules of the array.
pub fn export<'py>(slf: &Bound<'py, Array>) -> PyResult<Bound<'py, PyTuple>> {
    let py = slf.py();
    let Some(kind) = value_type(slf.get().descr(py))? else {
        let dtype = slf.get().descr(py).str()?;
        let msg = format!("Arrow has no type for {dtype} values; read the array with numpy.");
        return Err(PyTypeError::new_err(msg));
    };
    let held = laid_out(slf)?;
    let dense = held.get().dense(py)?;
    let n = dense.size();
    let bytes = dense
        .buffer()
        .slice_with_length(dense.offset(), n * dense.itemsize());
    // NaT, numpy's missing time, is Arrow's null
    let times = matches!(kind, DataType::Timestamp(..) | DataType::Duration(_));
    let nulls = times
        .then(|| bytes.typed_data::<i64>())
        .filter(|ticks| ticks.contains(&i64::MIN))
        .map(|ticks| BooleanBuffer::from_iter(ticks.iter().map(|&t| t != i64::MIN)));
    let nullable = nulls.is_some();
    let values = match kind {
        DataType::Boolean => {
            let bits = BooleanBuffer::from_iter(bytes.as_slice().iter().map(|&b| b != 0));
            ArrayData::builder(kind.clone())
                .len(n)
                .add_buffer(bits.into_inner())
        }
        _ => ArrayData::builder(kind.clone()).len(n).add_buffer(bytes),
    };
    let values = values
        .null_bit_buffer(nulls.map(BooleanBuffer::into_inner))
        .build()
        .map_err(arrow_error)?;
    let shape = &dense.shape();
    let (field, data) = match shape.len() {
        0 | 1 => (Field::new("", kind, nullable), values),
        _ => {
            let each: Vec<usize> = shape[1..].to_vec();
            let size = i32::try_from(each.iter().product::<usize>())
                .map_err(|_| PyValueError::new_err("A tensor too large for Arrow."))?;
            let list = DataType::new_fixed_size_list(kind.clone(), size, nullable);
            let data = ArrayData::builder(list.clone())
                .len(shape[0])
                .add_child_data(values)
                .build()
                .map_err(arrow_error)?;
            // spelled here: the crate's extension type writes null names,
            // which readers refuse where the key is absent in the spec
            let shown: Vec<String> = each.iter().map(usize::to_string).collect();
            let metadata = HashMap::from([
                (
                    EXTENSION_TYPE_NAME_KEY.into(),
                    "arrow.fixed_shape_tensor".into(),
                ),
                (
                    EXTENSION_TYPE_METADATA_KEY.into(),
                    format!("{{\"shape\":[{}]}}", shown.join(",")),
                ),
            ]);
            (Field::new("", list, false).with_metadata(metadata), data)
        }
    };
    let schema = FFI_ArrowSchema::try_from(&field).map_err(arrow_error)?;
    let array = FFI_ArrowArray::new(&data);
    let schema = PyCapsule::new_with_value(py, schema, c"arrow_schema")?;
    let array = PyCapsule::new_with_value(py, array, c"arrow_array")?;
    PyTuple::new(py, [schema.into_any(), array.into_any()])
}
