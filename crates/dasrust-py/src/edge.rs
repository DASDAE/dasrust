//! Python values as a coordinate reads them: units, dtypes, labels and
//! query values, converted with dascore's own helpers.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

use crate::convert::numpy;
use crate::errors::dascore;
use crate::py::{none, obj, time_like};

/// The unit string a units argument names, spelled as dascore spells it.
pub fn units(value: &Bound<'_, PyAny>) -> PyResult<Option<Arc<str>>> {
    let py = value.py();
    if let Some(found) = crate::units::given(value).and_then(|t| crate::units::spelled(py, t)) {
        return Ok(found);
    }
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

/// A unit string spelled as dascore spells it.
pub fn units_text(py: Python<'_>, text: &str) -> PyResult<Option<Arc<str>>> {
    match crate::units::spelled(py, Some(text)) {
        Some(found) => Ok(found),
        None => units(&PyString::new(py, text)),
    }
}

/// dascore's `units_match`, as Python's truth of its answer.
pub fn units_match(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    let given = (crate::units::given(a), crate::units::given(b));
    if let (Some(x), Some(y)) = given
        && let Some(matched) = crate::units::matched(a.py(), x, y)
    {
        return Ok(matched);
    }
    python!(a.py(), "dascore.units", "units_match")?
        .call1((a, b))?
        .is_truthy()
}

/// `units_match` of a coordinate's units, its unit string, and a units
/// argument; `quantity` makes its units' quantity, where dascore compares.
pub fn own_units_match<'py>(
    own: Option<&str>,
    quantity: impl FnOnce() -> PyResult<Bound<'py, PyAny>>,
    units: &Bound<'py, PyAny>,
) -> PyResult<bool> {
    if let Some(text) = crate::units::given(units)
        && let Some(matched) = crate::units::matched(units.py(), own, text)
    {
        return Ok(matched);
    }
    units_match(&quantity()?, units)
}

/// dascore's `conversion_factors` from a coordinate's units (its unit
/// string, and its quantity for dascore) to a units argument: `(mult1,
/// add, mult2)`, or None where there is nothing to convert.
pub fn factors<'py>(
    own: Option<&str>,
    quantity: impl FnOnce() -> PyResult<Bound<'py, PyAny>>,
    to: &Bound<'py, PyAny>,
) -> PyResult<Option<[Bound<'py, PyAny>; 3]>> {
    let py = to.py();
    if let Some(text) = crate::units::given(to)
        && let Some(found) = crate::units::factors(py, own, text)?
    {
        return Ok(found);
    }
    let found = python!(py, "dascore.units", "conversion_factors")?.call1((quantity()?, to))?;
    if found.is_none() {
        return Ok(None);
    }
    let (a, b, c) = found.extract()?;
    Ok(Some([a, b, c]))
}

/// Values converted as dascore's `convert_units` converts them, `(x *
/// mult1 + add) * mult2`; as they are where there are no factors.
pub fn converted<'py>(
    x: Bound<'py, PyAny>,
    factors: &Option<[Bound<'py, PyAny>; 3]>,
) -> PyResult<Bound<'py, PyAny>> {
    match factors {
        None => Ok(x),
        Some([mult1, add, mult2]) => x.mul(mult1)?.add(add)?.mul(mult2),
    }
}

/// `get_factor_and_unit(units, simplify=True)`'s unit, of a coordinate's
/// unit string; `quantity` makes its quantity, where dascore answers.
pub fn simplest<'py>(
    py: Python<'py>,
    own: Option<&str>,
    quantity: impl FnOnce() -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(found) = crate::units::simplest(py, own) {
        return Ok(found.map_or_else(|| none(py), |s| PyString::new(py, &s).into_any()));
    }
    let factored = python!(py, "dascore.units", "get_factor_and_unit")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("simplify", true)?;
    factored.call((quantity()?,), Some(&kwargs))?.get_item(1)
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

/// Text labels as dascore normalizes them, unicode.
pub fn text<'py>(values: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = values.py();
    let coerce = python!(py, "dasrust._borrowed", "_coerce_text_array")?;
    coerce
        .call1((values,))
        .map_err(|e| match e.is_instance_of::<PyValueError>(py) {
            true => e
                .value(py)
                .str()
                .map_or_else(|f| f, |m| dascore(py, "CoordError", m)),
            false => e,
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
    if let Ok(dtype) = data.getattr("dtype")
        && dtype.is_instance(tz)?
    {
        let index = python!(py, "pandas", "DatetimeIndex")?.call1((&data,))?;
        data = python!(py, "dascore.utils.time", "to_datetime64")?.call1((index,))?;
    }
    let array = data.is_instance(np.getattr("ndarray")?.as_any())?;
    let unsnapped = snap.is_some_and(|s| s.is(pyo3::types::PyBool::new(py, false)));
    let zero_d = array && data.getattr("ndim")?.extract::<usize>()? == 0;
    if !array || (unsnapped && zero_d) {
        data = np.getattr("atleast_1d")?.call1((&data,))?;
    }
    let coercible = python!(py, "dasrust._borrowed", "_is_text_coercible_array")?;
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
    python!(value.py(), "dasrust._borrowed", "get_compatible_values")?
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
    let out = PyDict::new(py);
    for (key, value) in kwargs.iter() {
        let name: String = key.extract()?;
        let stated = match name.as_str() {
            "units" => coord.getattr("unit_str")?,
            "step" => coord.getattr("step")?,
            "shape" => coord.getattr("shape")?,
            _ => none(py),
        };
        if !crate::helpers::all_close(&value, &stated)?.is_truthy()? {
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
        if unit.eq(python!(py, "dascore", "get_quantity")?.call1(("percent",))?)? {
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
        return Ok(none(py));
    }
    if relative {
        // a numpy duration meets labels in years or months as it is
        let dtype = coord.getattr("dtype")?;
        let kept = python!(py, "dasrust._borrowed", "_calendar_time")?
            .call1((&value, &dtype, "m"))?
            .is_truthy()?;
        if time_like(&dtype)? && !kept {
            return python!(py, "dascore.utils.time", "to_timedelta64")?.call1((value,));
        }
        return Ok(value);
    }
    python!(py, "dasrust._borrowed", "get_compatible_values")?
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
        let values = bound(coord, args, relative)?;
        let kind: String = values.getattr("dtype")?.getattr("kind")?.extract()?;
        if kind != "O" {
            return Ok(values);
        }
        // objects select the labels they equal, as `np.isin` compares them
        return np
            .getattr("isin")?
            .call1((coord.getattr("values")?, values));
    }
    if samples && !blank {
        python!(py, "dasrust._borrowed", "_validate_sample_values")?.call1((args,))?;
        return crate::helpers::to_slice(args);
    }
    let pair = python!(py, "dasrust._borrowed", "sanitize_range_param")?.call1((args,))?;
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
        python!(py, "dasrust._borrowed", "_AGG_FUNCS")?
            .call_method1("get", (dim_reduce,))
            .ok()
            .filter(|f| !f.is_none())
    };
    let Some(func) = func else {
        let msg = "dim_reduce must be 'empty', 'squeeze' or valid aggregator.";
        return Err(dascore(py, "ParameterError", msg));
    };
    let values = coord.getattr("values")?;
    let out = if time_like(&values)? {
        python!(py, "dasrust._borrowed", "_reduce_time_like")?.call1((func, values))?
    } else {
        func.call1((values,))?
    };
    numpy(py)?.getattr("atleast_1d")?.call1((out,)).map(Some)
}

/// A step converted as a difference, so an affine offset cancels.
pub fn converted_step<'py>(
    step: &Bound<'py, PyAny>,
    factors: &Option<[Bound<'py, PyAny>; 3]>,
) -> PyResult<Bound<'py, PyAny>> {
    let zero = step.mul(0)?;
    converted(step.clone(), factors)?.sub(converted(zero, factors)?)
}

/// The axes `empty(axes)` is given, as numbers; None for every axis.
pub fn empty_axes(axes: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<i64>>> {
    let Some(axes) = axes.filter(|a| !a.is_none()) else {
        return Ok(None);
    };
    let flat = numpy(axes.py())?.getattr("atleast_1d")?.call1((axes,))?;
    flat.call_method0("tolist")?.extract().map(Some)
}
