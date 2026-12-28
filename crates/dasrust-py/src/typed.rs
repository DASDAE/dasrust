//! Python values typed as the index types them, and query values coerced to
//! the kinds of the columns they meet. A value's kind, its units and a bad
//! query's refusal are dascore's (`dascore.io._index`), which
//! `tests/test_typed.py` checks over a table.

use dasrust_core::index::records::Value;
use dasrust_core::relation::Kind;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyAttributeError, PyException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple,
};

use crate::errors::dascore;
use crate::helpers::is_array;
use crate::spool::report::convert;

/// A value as the index types it; a quantity's number carries its units.
#[derive(Clone, Debug, PartialEq)]
pub struct Typed {
    pub kind: Kind,
    pub value: Value,
    pub units: Option<String>,
}

impl Typed {
    pub fn text(text: &str) -> Typed {
        Typed::plain(Kind::Str, Value::Str(text.to_string()))
    }

    fn plain(kind: Kind, value: Value) -> Typed {
        Typed {
            kind,
            value,
            units: None,
        }
    }
}

/// A value as the index types it, None where it holds none: a quantity in
/// base SI units, an instant or a span in nanoseconds; missing values and
/// containers are left out.
pub fn typed_value(value: &Bound<'_, PyAny>) -> PyResult<Option<Typed>> {
    let py = value.py();
    if value.is_exact_instance_of::<PyString>() {
        let text = value.cast::<PyString>()?.to_str()?;
        return Ok((!text.is_empty()).then(|| Typed::text(text)));
    }
    if value.is_none() {
        return Ok(None);
    }
    if value.is_exact_instance_of::<PyBool>() {
        return Ok(Some(Typed::plain(
            Kind::Bool,
            Value::Bool(value.is_truthy()?),
        )));
    }
    if value.is_exact_instance_of::<PyFloat>() || value.is_exact_instance_of::<PyInt>() {
        let x: f64 = value.extract()?;
        return Ok((!x.is_nan()).then(|| Typed::plain(Kind::Num, Value::Num(x))));
    }
    if python!(py, "dasrust._borrowed", "_is_missing")?
        .call1((value,))?
        .is_truthy()?
    {
        return Ok(None);
    }
    let container = value.is_instance_of::<PyList>()
        || value.is_instance_of::<PyTuple>()
        || value.is_instance_of::<PySet>()
        || value.is_instance_of::<PyFrozenSet>()
        || value.is_instance_of::<PyDict>()
        || value.is_instance_of::<PyBytes>();
    if container || is_array(value)? {
        return Ok(None);
    }
    if value.is_instance_of::<PyBool>() || value.is_instance(python!(py, "numpy", "bool_")?)? {
        return Ok(Some(Typed::plain(
            Kind::Bool,
            Value::Bool(value.is_truthy()?),
        )));
    }
    if value.is_instance(python!(py, "numpy", "datetime64")?)? {
        let time = python!(py, "dascore", "to_datetime64")?.call1((value,))?;
        return Ok(Some(Typed::plain(Kind::Time, Value::Ticks(ticks(&time)?))));
    }
    if value.is_instance(python!(py, "numpy", "timedelta64")?)?
        || value.is_instance(python!(py, "pandas", "Timedelta")?)?
    {
        let span = python!(py, "dascore", "to_timedelta64")?.call1((value,))?;
        return Ok(Some(Typed::plain(Kind::Dur, Value::Ticks(ticks(&span)?))));
    }
    if value.hasattr("units")? {
        match value.getattr("magnitude") {
            Ok(m) if is_array(&m)? => return Ok(None),
            Err(e) if !e.is_instance_of::<PyAttributeError>(py) => return Err(e),
            _ => {}
        }
        let base = python!(py, "dascore", "get_quantity")?
            .call1((value,))?
            .call_method0("to_base_units")?;
        return Ok(Some(Typed {
            kind: Kind::Num,
            value: Value::Num(float(&base.getattr("magnitude")?)?),
            units: Some(base.getattr("units")?.str()?.to_string()),
        }));
    }
    let number = value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyFloat>()
        || value.is_instance(python!(py, "numpy", "integer")?)?
        || value.is_instance(python!(py, "numpy", "floating")?)?;
    if number {
        return Ok(Some(Typed::plain(Kind::Num, Value::Num(float(value)?))));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Some(Typed::text(&value.extract::<String>()?)));
    }
    // anything else dascore reads as an instant, datetimes among them
    let instant = || -> PyResult<Option<i64>> {
        let time = python!(py, "dascore", "to_datetime64")?.call1((value,))?;
        match time.is_instance(python!(py, "numpy", "datetime64")?)? {
            true => ticks(&time).map(Some),
            false => Ok(None),
        }
    };
    match instant() {
        Ok(t) => Ok(t.map(|t| Typed::plain(Kind::Time, Value::Ticks(t)))),
        Err(e) if e.is_instance_of::<PyException>(py) => Ok(None),
        Err(e) => Err(e),
    }
}

/// A number as `float()` reads it: a float subclass's `__float__` may state
/// other than the value it holds.
fn float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    if value.is_instance_of::<PyFloat>() && !value.is_exact_instance_of::<PyFloat>() {
        return python!(value.py(), "builtins", "float")?
            .call1((value,))?
            .extract();
    }
    value.extract()
}

/// A numpy instant or span in its nanoseconds.
fn ticks(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    value.call_method1("view", ("int64",))?.extract()
}

/// A query value as the kind it compares as: text reads as an instant where
/// it meets a time column, and a value the index cannot type is refused.
pub fn coerce_scalar(value: &Bound<'_, PyAny>, kinds: &[Kind]) -> PyResult<Typed> {
    let py = value.py();
    if kinds.contains(&Kind::Str) && value.is_instance_of::<PyString>() && value.len()? == 0 {
        return Ok(Typed::text(""));
    }
    let typed = match value.cast::<PyString>() {
        // meeting no text column, text compares by its kind alone, so text
        // UTF-8 cannot encode is no refusal
        Ok(text) if !kinds.contains(&Kind::Str) && text.len()? > 0 => {
            Some(Typed::text(&text.to_string_lossy()))
        }
        _ => typed_value(value)?,
    };
    let Some(typed) = typed else {
        let msg = format!("Cannot use {} as a spool query value.", value.repr()?);
        return Err(dascore(py, "InvalidSpoolQueryError", msg));
    };
    if typed.kind != Kind::Str || !kinds.contains(&Kind::Time) {
        return Ok(typed);
    }
    let instant = || -> PyResult<Option<Typed>> {
        let stamp = python!(py, "pandas", "Timestamp")?.call1((value,))?;
        typed_value(&stamp.call_method0("to_datetime64")?)
    };
    let overflow = python!(py, "dascore.exceptions", "TimeOverflowError")?;
    match instant() {
        Ok(Some(time)) => Ok(time),
        // text pandas reads as NaT leaves dascore asking None for its kind
        Ok(None) => Err(PyAttributeError::new_err(
            "'NoneType' object has no attribute 'kind'",
        )),
        Err(e) if e.is_instance(py, overflow) => Err(e),
        Err(e) if e.is_instance_of::<PyValueError>(py) || e.is_instance_of::<PyTypeError>(py) => {
            Ok(typed)
        }
        Err(e) => Err(e),
    }
}

/// A query number in the units its column stores, refused where the column
/// states none; any other value as it is.
pub fn to_target_unit(
    py: Python<'_>,
    typed: &Typed,
    target: Option<&str>,
    name: &str,
) -> PyResult<Value> {
    let (Value::Num(x), Some(units)) = (&typed.value, &typed.units) else {
        return Ok(typed.value.clone());
    };
    let Some(target) = target else {
        let (name, units) = (
            PyString::new(py, name).repr()?,
            PyString::new(py, units).repr()?,
        );
        let msg = format!("Cannot query unitless {name} with units {units}.");
        return Err(dascore(py, "UnitError", msg));
    };
    let converted = convert(py, &PyFloat::new(py, *x).into_any(), target, units)?;
    Ok(Value::Num(converted.extract()?))
}

/// Where a range's bounds compare: in the one unit of the named attr's
/// column (None where it states none), or each in its own, as a
/// coordinate's do until its stored units are known.
#[derive(Clone, Copy)]
pub enum Target<'a> {
    Column(Option<&'a str>, &'a str),
    Own,
}

/// A range's one kind, its bounds coerced (None for an open end), and the
/// bounds it states as typed.
pub struct Bounds {
    pub kind: Kind,
    pub lo: Option<Value>,
    pub hi: Option<Value>,
    pub typed: Vec<Typed>,
}

/// A range's bounds typed against the kinds they meet: both of one kind, at
/// least one given, and in order where they compare.
pub fn range_bounds(
    value: &Bound<'_, PyAny>,
    kinds: &[Kind],
    target: Target<'_>,
) -> PyResult<Bounds> {
    let py = value.py();
    let refuse = |msg: String| dascore(py, "InvalidSpoolQueryError", msg);
    let (lo, hi): (Bound<'_, PyAny>, Bound<'_, PyAny>) = value.extract()?;
    let mut sides: Vec<(bool, Typed)> = vec![];
    for (is_lo, raw) in [(true, lo), (false, hi)] {
        if raw.is_none() || raw.is(py.Ellipsis()) {
            continue;
        }
        let typed = coerce_scalar(&raw, kinds)?;
        // a coordinate's text bounds are read whatever its kinds
        if matches!(target, Target::Own) && typed.kind == Kind::Str {
            raw.cast::<PyString>()?.to_str()?;
        }
        if let Some((_, first)) = sides.first()
            && first.kind != typed.kind
        {
            let (a, b) = (first.kind.name(), typed.kind.name());
            let shown = value.repr()?;
            return Err(refuse(format!(
                "Range bounds {shown} have mixed kinds ({a}, {b})."
            )));
        }
        sides.push((is_lo, typed));
    }
    let Some(kind) = sides.first().map(|(_, t)| t.kind) else {
        return Err(refuse(format!(
            "Range {} has no usable bounds.",
            value.repr()?
        )));
    };
    let met = kinds.contains(&kind);
    let (mut lo, mut hi) = (None, None);
    for (is_lo, typed) in &sides {
        let v = match target {
            Target::Column(units, name) if met => to_target_unit(py, typed, units, name)?,
            _ => typed.value.clone(),
        };
        *(if *is_lo { &mut lo } else { &mut hi }) = Some(v);
    }
    // a bare bound and a quantity on a coordinate compare per stored unit
    let comparable = matches!(target, Target::Column(..))
        || sides
            .iter()
            .all(|(_, t)| t.units.is_some() == sides[0].1.units.is_some());
    if met
        && comparable
        && let (Some(a), Some(b)) = (&lo, &hi)
        && after(a, b)
    {
        return Err(refuse(format!(
            "Range {} has lo > hi after coercion.",
            value.repr()?
        )));
    }
    let typed = sides.into_iter().map(|(_, t)| t).collect();
    Ok(Bounds {
        kind,
        lo,
        hi,
        typed,
    })
}

/// Whether `a` comes after `b`, both of one kind.
fn after(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Num(a), Value::Num(b)) => a > b,
        (Value::Str(a), Value::Str(b)) => a > b,
        (Value::Bool(a), Value::Bool(b)) => a > b,
        (Value::Ticks(a), Value::Ticks(b)) => a > b,
        _ => false,
    }
}

/// The units of a range's bounds that constrain its coordinate's: a
/// dimensionless bound, a percentage among them, constrains none.
#[pyfunction]
pub fn dimensional_bounds(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let py = value.py();
    let mut out = vec![];
    if !value.is_truthy()? {
        return Ok(out);
    }
    for raw in value.try_iter()? {
        let units = match raw?.getattr("units") {
            Ok(units) if !units.is_none() => units,
            Err(e) if !e.is_instance_of::<PyAttributeError>(py) => return Err(e),
            _ => continue,
        };
        let quantity = python!(py, "dascore", "get_quantity")?.call1((&units,))?;
        if !quantity.is_none() && !quantity.getattr("dimensionless")?.is_truthy()? {
            out.push(units.str()?.to_string());
        }
    }
    Ok(out)
}

/// A range on durations: text, and numbers beside it, read in seconds, and
/// time quantities as spans; numbers alone stay numbers.
#[pyfunction]
pub fn as_durations<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    let bounds: Vec<Bound<'py, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    let mut numbers = true;
    for bound in &bounds {
        if !(bound.is_none() || is_number(bound)?) {
            numbers = false;
            break;
        }
    }
    if numbers {
        return Ok(value.clone());
    }
    let span = python!(py, "dascore", "to_timedelta64")?;
    let mut out = vec![];
    for bound in bounds {
        out.push(if bound.hasattr("units")? {
            match bound.call_method1("check", ("[time]",))?.is_truthy()? {
                true => span.call1((python!(py, "dascore", "to_float")?.call1((&bound,))?,))?,
                false => bound,
            }
        } else if bound.is_instance_of::<PyString>() || numeric(&bound)? {
            span.call1((&bound,))?
        } else {
            bound
        });
    }
    Ok(PyTuple::new(py, out)?.into_any())
}

/// A bare number: no quantity, and an int past 64 bits among them.
fn is_number(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(!value.hasattr("units")? && (value.is_instance_of::<PyInt>() || numeric(value)?))
}

/// Whether numpy holds a value as integers or floats.
fn numeric(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let array = python!(value.py(), "numpy", "asarray")?.call1((value,))?;
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    Ok("iuf".contains(kind.as_str()))
}

/// Whether a hive path segment changes what an attr states, read as the
/// attr's kind: `10` restates `10.0`, and a segment the kind cannot read
/// changes it.
pub fn states_something_else(
    py: Python<'_>,
    kind: Kind,
    value: &Value,
    path_value: &str,
) -> PyResult<bool> {
    let unread = |e: &PyErr| e.is_instance_of::<PyValueError>(py);
    Ok(match value {
        Value::Num(x) => match python!(py, "builtins", "float")?.call1((path_value,)) {
            Ok(stated) => stated.extract::<f64>()? != *x,
            Err(e) if unread(&e) => true,
            Err(e) => return Err(e),
        },
        Value::Bool(b) => {
            let stated = PyString::new(py, path_value).call_method0("strip")?;
            stated
                .call_method0("lower")?
                .ne(if *b { "true" } else { "false" })?
        }
        Value::Ticks(t) => {
            let read = match kind {
                Kind::Time => python!(py, "dascore", "to_datetime64")?,
                _ => python!(py, "dascore", "to_timedelta64")?,
            };
            match read.call1((path_value,)).and_then(|v| typed_value(&v)) {
                Ok(stated) => stated.is_none_or(|s| s.value != Value::Ticks(*t)),
                Err(e) if unread(&e) || e.is_instance_of::<PyTypeError>(py) => true,
                Err(e) => return Err(e),
            }
        }
        Value::Str(s) => s != path_value,
    })
}

// The parity table's view of the functions above: kinds by name, typed
// values as `(kind, value, units)`.

fn kinds(names: Vec<String>) -> Vec<Kind> {
    names.iter().filter_map(|k| Kind::parse(k)).collect()
}

fn value_of<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Value::Num(x) => x.into_bound_py_any(py),
        Value::Str(s) => s.into_bound_py_any(py),
        Value::Bool(b) => b.into_bound_py_any(py),
        Value::Ticks(t) => t.into_bound_py_any(py),
    }
}

fn shown<'py>(py: Python<'py>, t: &Typed) -> PyResult<Bound<'py, PyAny>> {
    (t.kind.name(), value_of(py, &t.value)?, t.units.as_deref()).into_bound_py_any(py)
}

fn read((kind, value, units): (String, Bound<'_, PyAny>, Option<String>)) -> PyResult<Typed> {
    let kind = Kind::parse(&kind).ok_or_else(|| PyValueError::new_err(kind))?;
    let value = match kind {
        Kind::Num => Value::Num(value.extract()?),
        Kind::Str => Value::Str(value.extract()?),
        Kind::Bool => Value::Bool(value.extract()?),
        Kind::Time | Kind::Dur => Value::Ticks(value.extract()?),
    };
    Ok(Typed { kind, value, units })
}

#[pyfunction]
#[pyo3(name = "typed_value")]
fn typed_value_py<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    typed_value(value)?
        .map(|t| shown(value.py(), &t))
        .transpose()
}

#[pyfunction]
#[pyo3(name = "coerce_scalar")]
fn coerce_scalar_py<'py>(
    value: &Bound<'py, PyAny>,
    names: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    shown(value.py(), &coerce_scalar(value, &kinds(names))?)
}

#[pyfunction]
#[pyo3(name = "to_target_unit")]
fn to_target_unit_py<'py>(
    py: Python<'py>,
    typed: (String, Bound<'py, PyAny>, Option<String>),
    target: Option<&str>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    value_of(py, &to_target_unit(py, &read(typed)?, target, name)?)
}

#[pyfunction]
#[pyo3(name = "range_bounds", signature = (value, names, *column))]
fn range_bounds_py<'py>(
    value: &Bound<'py, PyAny>,
    names: Vec<String>,
    column: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    let given: Option<(Option<String>, String)> =
        (!column.is_empty()).then(|| column.extract()).transpose()?;
    let target = match &given {
        Some((units, name)) => Target::Column(units.as_deref(), name),
        None => Target::Own,
    };
    let bounds = range_bounds(value, &kinds(names), target)?;
    let end = |v: &Option<Value>| v.as_ref().map(|v| value_of(py, v)).transpose();
    let typed: Vec<_> = bounds
        .typed
        .iter()
        .map(|t| shown(py, t))
        .collect::<PyResult<_>>()?;
    (
        bounds.kind.name(),
        end(&bounds.lo)?,
        end(&bounds.hi)?,
        typed,
    )
        .into_bound_py_any(py)
}

#[pyfunction]
#[pyo3(name = "states_something_else")]
fn states_something_else_py(
    py: Python<'_>,
    typed: (String, Bound<'_, PyAny>, Option<String>),
    path_value: &str,
) -> PyResult<bool> {
    let typed = read(typed)?;
    states_something_else(py, typed.kind, &typed.value, path_value)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(typed_value_py, m)?)?;
    m.add_function(wrap_pyfunction!(coerce_scalar_py, m)?)?;
    m.add_function(wrap_pyfunction!(to_target_unit_py, m)?)?;
    m.add_function(wrap_pyfunction!(range_bounds_py, m)?)?;
    m.add_function(wrap_pyfunction!(dimensional_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(as_durations, m)?)?;
    m.add_function(wrap_pyfunction!(states_something_else_py, m)?)?;
    Ok(())
}
