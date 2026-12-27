//! The selections a spool's loads apply (`catalog::residual`) and the
//! options its plans merge with (`assemble::Merge`), read from the Python
//! values a verb is given, and given back as dascore takes them. The core
//! holds each value erased; the Python forms are made once per holder.

use std::sync::Arc;

use dasrust_core::assemble::Merge;
use dasrust_core::catalog::replay::{Sel, Selection};
use dasrust_core::catalog::residual::{Given, Residuals};
use dasrust_core::plan::output::Conflict;
use dasrust_core::values::Erased;
use pyo3::PyTraverseError;
use pyo3::exceptions::PyAttributeError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyString, PyTuple};

use super::select::{bare, sample_sel};

/// A Python value, as the core carries it.
pub fn erased(value: &Bound<'_, PyAny>) -> Erased {
    Arc::new(value.clone().unbind())
}

/// A value the bindings erased.
pub fn held<'py>(py: Python<'py>, value: &Erased) -> Bound<'py, PyAny> {
    value
        .downcast_ref::<Py<PyAny>>()
        .expect("a value the bindings erase is a Python object")
        .bind(py)
        .clone()
}

/// One selection as dascore holds it, `(coords, samples, relative)`: each
/// coordinate's sample range (where `samples`) or labels, whether a reader
/// may be told it (`_is_reader_hintable`), and whether it is one plain value
/// range (a `(start, stop)` tuple, `is_range`, of bounds without units).
pub fn residual(
    py: Python<'_>,
    coords: &Bound<'_, PyDict>,
    samples: bool,
    relative: bool,
) -> PyResult<(Selection, Vec<Given>)> {
    let mut sel = Selection {
        coords: vec![],
        samples,
        relative,
        bare: vec![],
    };
    let mut given = vec![];
    for (k, v) in coords.iter() {
        let name = Arc::from(k.extract::<String>()?.as_str());
        let samples = match samples {
            true => sample_sel(py, &v)?,
            false if super::labels::names_labels(&v)? => Sel::Labels,
            false => Sel::Opaque,
        };
        sel.coords.push((name, samples));
        let (hintable, plain) = selector_flags(&v)?;
        sel.bare.push(hintable);
        given.push(Given {
            plain,
            all: keeps_all(&v)?,
            value: erased(&v),
        });
    }
    Ok((sel, given))
}

/// Whether a selector is `(0, None)`, by which a sample or relative
/// selection keeps every label.
fn keeps_all(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok((low, high)) = value.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>() else {
        return Ok(false);
    };
    let number = low.is_exact_instance_of::<PyInt>() || low.is_exact_instance_of::<PyFloat>();
    Ok(high.is_none() && number && !low.is_truthy()?)
}

/// The values the core holds for the bindings, shown to the collector: a
/// holder passes those it alone holds (`sole_values`), so no reference is
/// counted twice. A value that is no Python object is skipped.
pub fn visit(visit: &PyVisit<'_>, values: Vec<&Erased>) -> Result<(), PyTraverseError> {
    for v in values {
        if let Some(obj) = v.downcast_ref::<Py<PyAny>>() {
            visit.call(obj)?;
        }
    }
    Ok(())
}

/// What a selection's rules read of one coordinate's selector: whether a
/// reader may be told it (`_is_reader_hintable`: a tuple whose bounds bear
/// no units), and whether it is one plain value range besides
/// (`_value_residuals_on`: two of them, stating no `magnitudes`). Exported
/// so tests compare it with dascore's own.
#[pyfunction]
pub fn selector_flags(value: &Bound<'_, PyAny>) -> PyResult<(bool, bool)> {
    let hintable = bare(value)?;
    let pair = value.is_instance_of::<PyTuple>() && value.len()? == 2;
    let magnitudes = match value.getattr("magnitudes") {
        Ok(m) => !m.is_none(),
        Err(e) if e.is_instance_of::<PyAttributeError>(value.py()) => false,
        Err(e) => return Err(e),
    };
    Ok((hintable, pair && hintable && !magnitudes))
}

/// Selections from dascore's tuple of them.
pub fn residuals_of(py: Python<'_>, given: &Bound<'_, PyTuple>) -> PyResult<Residuals> {
    let mut items = vec![];
    for r in given.iter() {
        let coords = r.get_item(0)?.cast_into::<PyDict>()?;
        let (samples, relative) = (r.get_item(1)?.is_truthy()?, r.get_item(2)?.is_truthy()?);
        items.push(residual(py, &coords, samples, relative)?);
    }
    Ok(Residuals::new(items))
}

/// Selections as dascore holds them: a tuple of `(coords, samples,
/// relative)`, each coordinate's value as it was given.
pub fn as_tuple<'py>(py: Python<'py>, residuals: &Residuals) -> PyResult<Bound<'py, PyTuple>> {
    let mut out = vec![];
    for (sel, given) in residuals.iter() {
        let coords = PyDict::new(py);
        for ((name, _), g) in sel.coords.iter().zip(given) {
            coords.set_item(&**name, held(py, &g.value))?;
        }
        out.push(
            (coords, sel.samples, sel.relative)
                .into_pyobject(py)?
                .into_any(),
        );
    }
    PyTuple::new(py, out)
}

/// The options of dascore's merge kwargs; None for none at all, as a
/// concatenation's are.
pub fn merge_of(merge: &Bound<'_, PyDict>) -> PyResult<Option<Merge>> {
    if merge.is_empty() {
        return Ok(None);
    }
    let item = |k: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(merge.get_item(k)?.filter(|x| !x.is_none()))
    };
    let conflict = item("conflict")?.expect("a merge's conflict");
    Ok(Some(Merge {
        conflict: Conflict::named(&conflict.extract::<String>()?),
        tolerance: item("tolerance")?.as_ref().map(erased),
        max_shift: item("max_shift")?.expect("a merge's max_shift").extract()?,
        fill: merge.get_item("fill_value")?.as_ref().map(erased),
    }))
}

/// dascore's merge kwargs: the policy, the seam tolerance and shift, and a
/// fill's value; none for no options.
pub fn merge_dict<'py>(py: Python<'py>, merge: Option<&Merge>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let Some(m) = merge else {
        return Ok(out);
    };
    out.set_item("conflict", PyString::new(py, m.conflict.name()))?;
    out.set_item("tolerance", m.tolerance.as_ref().map(|t| held(py, t)))?;
    out.set_item("max_shift", m.max_shift)?;
    if let Some(fill) = &m.fill {
        out.set_item("fill_value", held(py, fill))?;
    }
    Ok(out)
}
