//! Normalization of Python boundary values used by several bindings.

use pyo3::exceptions::{PyAssertionError, PyOSError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFrozenSet, PyList, PySet, PySlice, PyString, PyTuple};

use crate::py::{call_kw, is_int, none, obj, within};

#[pyfunction]
pub fn is_range(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(value.is_instance_of::<PyTuple>() && value.len()? == 2)
}

#[pyfunction]
pub fn is_array(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value.is_instance(python!(value.py(), "numpy", "ndarray")?)
}

#[pyfunction]
pub fn is_collection(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let listed = value.is_instance_of::<PyList>()
        || value.is_instance_of::<PyTuple>()
        || value.is_instance_of::<PySet>()
        || value.is_instance_of::<PyFrozenSet>();
    Ok(listed || is_array(value)?)
}

#[pyfunction]
pub fn iterate<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if value.is_none() {
        return Ok(PyTuple::empty(py).into_any());
    }
    if !value.is_instance_of::<PyString>()
        && value.is_instance(python!(py, "collections.abc", "Iterable")?)?
    {
        return Ok(value.clone());
    }
    Ok(PyTuple::new(py, [value])?.into_any())
}

#[pyfunction]
pub fn unbyte<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if value.is_instance_of::<PyBytes>()
        || value.is_instance(python!(value.py(), "numpy", "bytes_")?)?
    {
        return value.call_method1("decode", ("utf8",));
    }
    Ok(value.clone())
}

#[pyfunction]
pub fn to_slice<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    let slice = py.get_type::<PySlice>();
    if value.is_instance_of::<PySlice>() {
        return Ok(value.clone());
    }
    if is_int(value)? {
        let start = python!(py, "builtins", "int")?.call1((value,))?;
        let stop = match start.eq(-1)? {
            true => none(py),
            false => start.add(1)?,
        };
        return slice.call1((start, stop));
    }
    if value.is_none() || value.is(py.Ellipsis()) {
        return slice.call1((py.None(),));
    }
    if !value.is_instance(python!(py, "collections.abc", "Sized")?)? || value.len()? != 2 {
        return Err(PyAssertionError::new_err(()));
    }
    let pair = python!(py, "builtins", "tuple")?.call1((value,))?;
    let open = |index| -> PyResult<Bound<'py, PyAny>> {
        let end = pair.get_item(index)?;
        Ok(if end.is(py.Ellipsis()) { none(py) } else { end })
    };
    slice.call1((open(0)?, open(1)?))
}

#[pyfunction]
pub fn all_close<'py>(
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = left.py();
    let array = python!(py, "numpy", "asarray")?;
    let (a, b) = (array.call1((left,))?, array.call1((right,))?);
    if a.getattr("shape")?.ne(b.getattr("shape")?)? {
        return obj(py, false);
    }
    let null = python!(py, "pandas", "isnull")?;
    let (a_null, b_null) = (null.call1((&a,))?, null.call1((&b,))?);
    let all = python!(py, "numpy", "all")?;
    let compare = || {
        let close = python!(py, "numpy", "isclose")?.call1((&a, &b))?;
        all.call1((close.bitor(a_null)?.bitor(b_null)?,))
    };
    match compare() {
        Err(error) if error.is_instance_of::<PyTypeError>(py) => {
            all.call1((a.call_method1("__eq__", (b,))?,))
        }
        result => result,
    }
}

/// Compile the shared prefix/suffix alternatives once for a set of keys.
pub fn prefix_suffix_pattern<'py>(
    suffixes: &Bound<'py, PyAny>,
    prefixes: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = suffixes.py();
    // These arguments are cache keys in the contract this replaces.
    suffixes.hash()?;
    if let Some(prefixes) = prefixes {
        prefixes.hash()?;
    }
    let alternatives = |parts: &Bound<'_, PyAny>| -> PyResult<String> {
        PyString::new(py, "|")
            .call_method1("join", (iterate(parts)?,))?
            .extract()
    };
    let suffix = alternatives(suffixes)?;
    let prefix = match prefixes.filter(|x| !x.is_none()) {
        Some(parts) => format!("({})", alternatives(parts)?),
        None => String::new(),
    };
    python!(py, "re", "compile")?.call1((format!("{prefix}.*_({suffix})"),))
}

#[pyfunction]
#[pyo3(signature = (value, suffixes, prefixes=None))]
pub fn matches_prefix_suffix<'py>(
    value: &Bound<'py, PyAny>,
    suffixes: &Bound<'py, PyAny>,
    prefixes: Option<&Bound<'py, PyAny>>,
) -> PyResult<bool> {
    prefix_suffix_pattern(suffixes, prefixes)?
        .call_method1("match", (value,))?
        .is_truthy()
}

#[pyfunction]
pub fn as_numpy_dtype<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let dtype = python!(value.py(), "numpy", "dtype")?;
    if value.is_instance(dtype)? {
        return Ok(value.clone());
    }
    let text = value.str()?;
    let text = text.to_str()?;
    dtype.call1((text.rsplit('.').next().expect("a string has a final part"),))
}

#[pyfunction]
pub fn is_dascores(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value
        .getattr("__module__")?
        .call_method1("split", (".", 1))?
        .get_item(0)?
        .eq("dascore")
}

#[pyfunction]
pub fn subclasses<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(value.py());
    fn walk(value: &Bound<'_, PyAny>, out: &Bound<'_, PyList>) -> PyResult<()> {
        for child in value.call_method0("__subclasses__")?.try_iter()? {
            let child = child?;
            out.append(&child)?;
            walk(&child, out)?;
        }
        Ok(())
    }
    walk(value, &out)?;
    Ok(out)
}

#[pyfunction]
pub fn coerce_to_upath<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let path = python!(value.py(), "upath", "UPath")?;
    match value.is_instance(path)? {
        true => Ok(value.clone()),
        false => path.call1((value,)),
    }
}

#[pyfunction]
pub fn coerce_to_local_path<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let path = python!(value.py(), "pathlib", "Path")?;
    if value.is_instance(path)? {
        return Ok(value.clone());
    }
    if value.is_instance_of::<PyString>() && !value.contains("://")? {
        return path.call1((value,));
    }
    path.call1((coerce_to_upath(value)?.getattr("path")?,))
}

#[pyfunction]
pub fn is_local_path(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = value.py();
    if value.is_instance(python!(py, "pathlib", "Path")?)? {
        return Ok(true);
    }
    let upath = value.is_instance(python!(py, "upath", "UPath")?)?;
    if !upath && !value.is_instance_of::<PyString>() {
        return Ok(false);
    }
    if !upath && !value.contains("://")? {
        return Ok(true);
    }
    let path = coerce_to_upath(value)?;
    let protocol = python!(py, "builtins", "getattr")?.call1((&path, "protocol", "file"))?;
    Ok(!protocol.is_truthy()? || protocol.eq("file")? || protocol.eq("local")?)
}

#[pyfunction]
pub fn directory_writable(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = value.py();
    let path = python!(py, "pathlib", "Path")?.call1((value,))?;
    let probe = || -> PyResult<()> {
        call_kw(
            &path.getattr("mkdir")?,
            (),
            &[("parents", obj(py, true)?), ("exist_ok", obj(py, true)?)],
        )?;
        let file = call_kw(
            python!(py, "tempfile", "NamedTemporaryFile")?,
            (),
            &[
                ("dir", path.clone()),
                ("prefix", obj(py, "._dasrust_write_test_")?),
            ],
        )?;
        within(&file, |_| Ok(()))
    };
    match probe() {
        Ok(()) => Ok(true),
        Err(error) if error.is_instance_of::<PyOSError>(py) => Ok(false),
        Err(error) => Err(error),
    }
}

#[pyfunction]
#[pyo3(signature = (value, name="behavior"))]
pub fn validate_warn_level<'py>(
    value: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if !PyTuple::new(py, ["warn", "raise", "ignore"])?.contains(value)? {
        return Err(crate::errors::dascore(
            py,
            "ParameterError",
            format!(
                "{name} must be one of ('warn', 'raise', 'ignore'), got {}.",
                value.repr()?
            ),
        ));
    }
    Ok(value.clone())
}

#[pyfunction]
pub fn validate_on_missing_dim(value: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = value.py();
    if !PyTuple::new(py, ["raise", "drop"])?.contains(value)? {
        return Err(crate::errors::dascore(
            py,
            "ParameterError",
            format!(
                "on_missing_dim must be 'raise' or 'drop', got {}",
                value.repr()?
            ),
        ));
    }
    Ok(())
}

/// The Rust caller suppresses one warning category while snapping metadata.
pub fn suppress_warnings<'py>(category: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = category.py();
    call_kw(
        python!(py, "warnings", "catch_warnings")?,
        (),
        &[
            ("action", obj(py, "ignore")?),
            ("category", category.clone()),
        ],
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(is_range, m)?)?;
    m.add_function(wrap_pyfunction!(is_array, m)?)?;
    m.add_function(wrap_pyfunction!(is_collection, m)?)?;
    m.add_function(wrap_pyfunction!(iterate, m)?)?;
    m.add_function(wrap_pyfunction!(unbyte, m)?)?;
    m.add_function(wrap_pyfunction!(to_slice, m)?)?;
    m.add_function(wrap_pyfunction!(all_close, m)?)?;
    m.add_function(wrap_pyfunction!(matches_prefix_suffix, m)?)?;
    m.add_function(wrap_pyfunction!(as_numpy_dtype, m)?)?;
    m.add_function(wrap_pyfunction!(is_dascores, m)?)?;
    m.add_function(wrap_pyfunction!(subclasses, m)?)?;
    m.add_function(wrap_pyfunction!(coerce_to_upath, m)?)?;
    m.add_function(wrap_pyfunction!(coerce_to_local_path, m)?)?;
    m.add_function(wrap_pyfunction!(is_local_path, m)?)?;
    m.add_function(wrap_pyfunction!(directory_writable, m)?)?;
    m.add_function(wrap_pyfunction!(validate_warn_level, m)?)?;
    m.add_function(wrap_pyfunction!(validate_on_missing_dim, m)?)?;
    Ok(())
}
