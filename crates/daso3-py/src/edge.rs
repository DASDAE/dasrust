//! Python values as a coordinate reads them: units, dtypes, labels and
//! query values, converted with dascore's own helpers.

use std::sync::Arc;

use daso3_core::coords::request::Made;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::convert::numpy;
use crate::coord::Coord;
use crate::py::{obj, time_like};
use crate::string::StringCoord;

/// The unit string a units argument names, spelled as dascore spells it.
pub fn units(value: &Bound<'_, PyAny>) -> PyResult<Option<Arc<str>>> {
    let py = value.py();
    let quantity = python!(py, "dascore.units", "get_quantity")?.call1((value,))?;
    let text: Option<String> = python!(py, "dascore.units", "get_quantity_str")?
        .call1((quantity,))?
        .extract()?;
    Ok(text.map(Arc::from))
}

/// The quantity of a unit string, or None.
pub fn quantity<'py>(py: Python<'py>, unit_str: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
    python!(py, "dascore.units", "get_quantity")?.call1((unit_str,))
}

/// dascore's `units_match`, as Python's truth of its answer.
pub fn units_match(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    python!(a.py(), "dascore.units", "units_match")?
        .call1((a, b))?
        .is_truthy()
}

/// A numpy dtype, or None where none is stated (None or "").
pub fn dtype<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let empty = value.extract::<String>().is_ok_and(|s| s.is_empty());
    if value.is_none() || empty {
        return Ok(None);
    }
    numpy(value.py())?
        .getattr("dtype")?
        .call1((value,))
        .map(Some)
}

/// The engine coordinate of a daso3 or dascore coordinate, else None.
pub fn coordinate(value: &Bound<'_, PyAny>) -> PyResult<Option<Made>> {
    if let Some(made) = crate::request::made_in(value) {
        return Ok(Some(made));
    }
    let base = python!(value.py(), "dascore.core.coords", "BaseCoord")?;
    if value.is_instance(base)? {
        return Ok(crate::request::made_in(&crate::view::from_dascore(value)?));
    }
    Ok(None)
}

/// The public daso3 coordinate of a daso3 or dascore coordinate, else None.
pub fn public<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    if value.cast::<Coord>().is_ok() || value.cast::<StringCoord>().is_ok() {
        return Ok(Some(value.clone()));
    }
    let base = python!(value.py(), "dascore.core.coords", "BaseCoord")?;
    if value.is_instance(base)? {
        return crate::view::from_dascore(value).map(Some);
    }
    Ok(None)
}

/// Text labels as dascore normalizes them, unicode.
pub fn text<'py>(values: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = values.py();
    let coerce = python!(py, "dascore.utils.array", "_coerce_text_array")?;
    coerce.call1((values,)).map_err(|e| {
        if e.is_instance_of::<pyo3::exceptions::PyValueError>(py) {
            let class = python!(py, "dascore.exceptions", "CoordError");
            match class.and_then(|c| c.call1((e.value(py).str()?,))) {
                Ok(exc) => PyErr::from_value(exc),
                Err(other) => other,
            }
        } else {
            e
        }
    })
}

/// Labels as get_coord reads them: tz-aware times in UTC, at least 1-D (but
/// a 0-d array read exactly where snap is False), text as unicode.
pub fn labels<'py>(
    data: &Bound<'py, PyAny>,
    snap: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = data.py();
    let np = numpy(py)?;
    let mut data = data.clone();
    let tz = python!(py, "pandas", "DatetimeTZDtype")?;
    if let Ok(dtype) = data.getattr("dtype") {
        if dtype.is_instance(tz)? {
            let index = python!(py, "pandas", "DatetimeIndex")?.call1((&data,))?;
            data = python!(py, "dascore.utils.time", "to_datetime64")?.call1((index,))?;
        }
    }
    let array = data.is_instance(np.getattr("ndarray")?.as_any())?;
    let unsnapped = snap.is_some_and(|s| s.is(pyo3::types::PyBool::new(py, false)));
    let zero_d = array && data.getattr("ndim")?.extract::<usize>()? == 0;
    if !array || (unsnapped && zero_d) {
        data = np.getattr("atleast_1d")?.call1((&data,))?;
    }
    let coercible = python!(py, "dascore.utils.array", "_is_text_coercible_array")?;
    if coercible.call1((&data,))?.is_truthy()? {
        return text(&data);
    }
    Ok(data)
}

/// A value in the coordinate's kind (`get_compatible_values`), or None.
pub fn compatible<'py>(
    coord: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if value.is_none() {
        return Ok(value.clone());
    }
    python!(value.py(), "dascore.core.coords", "get_compatible_values")?
        .call1((value, coord.getattr("dtype")?))
}

/// A step for a time coordinate as a timedelta, unless exact or absent.
pub fn time_step<'py>(
    coord: &Bound<'py, PyAny>,
    step: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = step.py();
    let exact = step.is_instance_of::<PyTuple>()
        || step.is_instance(python!(py, "fractions", "Fraction")?)?;
    if step.is_none() || exact || !time_like(&coord.getattr("dtype")?)? {
        return Ok(step.clone());
    }
    python!(py, "dascore.utils.time", "to_timedelta64")?.call1((step,))
}

/// The arguments of update that differ from what the coordinate states
/// (`all_close`).
pub fn changed<'py>(
    coord: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = coord.py();
    let close = python!(py, "dascore.utils.misc", "all_close")?;
    let out = PyDict::new(py);
    for (key, value) in kwargs.iter() {
        let name: String = key.extract()?;
        let stated = match name.as_str() {
            "units" => coord.getattr("unit_str")?,
            "step" => coord.getattr("step")?,
            "shape" => coord.getattr("shape")?,
            _ => py.None().into_bound(py),
        };
        if !close.call1((&value, stated))?.is_truthy()? {
            out.set_item(key, value)?;
        }
    }
    Ok(out)
}

/// A query value in the coordinate's units and kind: None for open, or
/// `("%", magnitude)` for a percent of its range, which the engine resolves.
pub fn bound<'py>(
    coord: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
    relative: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    let np = numpy(py)?;
    let mut value = value.clone();
    if value.hasattr("units")? {
        let (magnitude, unit) = (value.getattr("magnitude")?, value.getattr("units")?);
        if unit.eq(python!(py, "dascore.units", "percent")?)? {
            return Ok(PyTuple::new(py, [obj(py, "%")?, magnitude])?.into_any());
        }
        let convert = python!(py, "dascore.units", "convert_units")?;
        value = convert.call1((magnitude, coord.getattr("units")?, unit))?;
    }
    let array = value.is_instance(np.getattr("ndarray")?.as_any())?;
    let null = !array
        && (value.is(py.Ellipsis())
            || python!(py, "pandas", "isnull")?
                .call1((&value,))?
                .is_truthy()?);
    if null {
        return Ok(py.None().into_bound(py));
    }
    if relative {
        if time_like(&coord.getattr("dtype")?)? {
            return python!(py, "dascore.utils.time", "to_timedelta64")?.call1((value,));
        }
        return Ok(value);
    }
    python!(py, "dascore.core.coords", "get_compatible_values")?
        .call1((value, coord.getattr("dtype")?))
}

/// A select argument as the engine reads it: an array (values in the
/// coordinate's kind), a slice of samples, or two bounds. A blank queried
/// by value is left for the engine to refuse.
pub fn selection<'py>(
    coord: &Bound<'py, PyAny>,
    args: &Bound<'py, PyAny>,
    relative: bool,
    samples: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = args.py();
    let np = numpy(py)?;
    let blank = coord.getattr("_partial")?.is_truthy()? && (relative || !samples);
    if args.is_instance(np.getattr("ndarray")?.as_any())? {
        let boolean = args.getattr("dtype")?.eq(np.getattr("bool_")?)?;
        if blank || samples || boolean {
            return Ok(args.clone());
        }
        return bound(coord, args, relative);
    }
    if samples && !blank {
        python!(py, "dascore.utils.misc", "_validate_sample_values")?.call1((args,))?;
        return python!(py, "dascore.utils.misc", "_to_slice")?.call1((args,));
    }
    let pair = python!(py, "dascore.utils.misc", "sanitize_range_param")?.call1((args,))?;
    let read = relative && !blank;
    let ends = [
        bound(coord, &pair.get_item(0)?, read)?,
        bound(coord, &pair.get_item(1)?, read)?,
    ];
    Ok(PyTuple::new(py, ends)?.into_any())
}

/// An order argument as the engine reads it: values in the coordinate's kind.
pub fn order_values<'py>(
    coord: &Bound<'py, PyAny>,
    array: &Bound<'py, PyAny>,
    relative: bool,
    samples: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let at_least = numpy(array.py())?.getattr("atleast_1d")?;
    let array = at_least.call1((array,))?;
    if samples || coord.getattr("_partial")?.is_truthy()? {
        return Ok(array);
    }
    at_least.call1((bound(coord, &array, relative)?,))
}

/// A get_next_index argument as the engine reads it (see `bound`).
pub fn next_values<'py>(
    coord: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
    samples: bool,
    relative: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let array = numpy(value.py())?.getattr("atleast_1d")?.call1((value,))?;
    if samples || !coord.getattr("sorted")?.is_truthy()? {
        return Ok(array);
    }
    bound(coord, &array, relative)
}

/// The labels an aggregation (a name in `_AGG_FUNCS`, or a callable)
/// reduces to, at least 1-D; None for "empty" and "squeeze".
pub fn reduced<'py>(
    coord: &Bound<'py, PyAny>,
    dim_reduce: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = coord.py();
    let named = dim_reduce.extract::<String>().ok();
    if named
        .as_deref()
        .is_some_and(|n| n == "empty" || n == "squeeze")
    {
        return Ok(None);
    }
    let func = if dim_reduce.is_callable() {
        Some(dim_reduce.clone())
    } else {
        python!(py, "dascore.constants", "_AGG_FUNCS")?
            .call_method1("get", (dim_reduce,))
            .ok()
            .filter(|f| !f.is_none())
    };
    let Some(func) = func else {
        let msg = "dim_reduce must be 'empty', 'squeeze' or valid aggregator.";
        let class = python!(py, "dascore.exceptions", "ParameterError")?;
        return Err(PyErr::from_value(class.call1((msg,))?));
    };
    let values = coord.getattr("values")?;
    let out = if time_like(&values)? {
        python!(py, "dascore.core.coords", "_reduce_time_like")?.call1((func, values))?
    } else {
        func.call1((values,))?
    };
    numpy(py)?.getattr("atleast_1d")?.call1((out,)).map(Some)
}

/// One run's values converted as `_converted_run` converts them: a grid's
/// first label, and its step as a difference, so an affine offset cancels.
pub fn converted<'py>(
    piece: &Bound<'py, PyAny>,
    to: &Bound<'py, PyAny>,
    given: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = piece.py();
    let convert = python!(py, "dascore.units", "convert_units")?;
    let tag = piece.get_item(0)?;
    let mut out = vec![tag.clone()];
    if tag.extract::<String>()? == "grid" {
        out.push(convert.call1((piece.get_item(1)?, to, given))?);
        out.push(converted_step(&piece.get_item(2)?, to, given)?);
    } else {
        for value in piece.try_iter()?.skip(1) {
            let value = value?;
            out.push(if value.is_none() {
                value
            } else {
                convert.call1((value, to, given))?
            });
        }
    }
    Ok(PyTuple::new(py, out)?.into_any())
}

/// A step converted as a difference, so an affine offset cancels.
pub fn converted_step<'py>(
    step: &Bound<'py, PyAny>,
    to: &Bound<'py, PyAny>,
    given: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let convert = python!(step.py(), "dascore.units", "convert_units")?;
    let zero = step.call_method1("__mul__", (0,))?;
    convert
        .call1((step, to, given))?
        .call_method1("__sub__", (convert.call1((zero, to, given))?,))
}

/// The shape `empty(axes)` gives: all, or those axes, zeroed in an array
/// of the shape, as dascore zeroes them.
pub fn emptied(coord: &Bound<'_, PyAny>, axes: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let shape = coord.getattr("shape")?;
    if axes.is_none() {
        return Ok(vec![0; shape.len()?]);
    }
    let np = numpy(coord.py())?;
    let last = coord.len()? as i64 - 1;
    if !np.getattr("max")?.call1((axes,))?.le(last)? {
        return Err(pyo3::exceptions::PyAssertionError::new_err(()));
    }
    let out = np.getattr("array")?.call1((shape,))?;
    for axis in crate::managed::iterate(axes)? {
        out.set_item(axis, 0)?;
    }
    out.call_method0("tolist")?.extract()
}
