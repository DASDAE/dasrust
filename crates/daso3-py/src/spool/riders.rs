//! Riders of unknown range at the spool (`Spool.unresolved_coords`,
//! `Spool.load_coords`). A cut the index can't place on a rider's samples
//! states its range unknown; reading its labels states it exactly, in a
//! view of the rows restated as they load.

use std::collections::HashMap;
use std::sync::Arc;

use daso3_core::catalog::union::Origin;
use daso3_core::coords::Coord;
use daso3_core::plan::derived::identity;
use daso3_core::relation::{Def, Relation};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::chunk::Reads;
use super::select::Names;
use super::union::{of_parts, token, trimmed};
use super::{Source, state};
use crate::errors::{dascore, to_py};

/// The names of coordinates some row states unknown, sorted.
pub fn unresolved(rel: &Relation) -> Vec<Arc<str>> {
    let mut names: Vec<Arc<str>> = rel.coords.iter().map(|c| c.name.clone()).collect();
    names.sort();
    names.dedup();
    names.retain(|n| rel.unknown(n).contains(&true));
    names
}

/// The names of coordinates whose range is unknown in some row.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#unresolved_coords>.
#[pyfunction]
pub fn unresolved_coords<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let py = spool.py();
    let rel = state(spool)?.get().framed_rows(py)?;
    PyTuple::new(py, unresolved(&rel).iter().map(|n| &**n))
}

/// Return a view stating coordinates of unknown range exactly.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#load_coords>.
#[pyfunction]
#[pyo3(signature = (spool, *names))]
pub fn spool_load_coords<'py>(
    spool: &Bound<'py, PyAny>,
    names: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    let known = Names::of(py, s.get())?.coords;
    let mut missing: Vec<&String> = names.iter().filter(|n| !known.contains(n)).collect();
    if !missing.is_empty() {
        missing.sort();
        missing.dedup();
        let shown: Vec<String> = missing.iter().map(|n| format!("'{n}'")).collect();
        let msg = format!("Coordinates [{}] are not in this spool.", shown.join(", "));
        return Err(dascore(py, "CoordError", msg));
    }
    let rows = s.get().framed_rows(py)?;
    let names: Vec<Arc<str>> = match names.is_empty() {
        true => unresolved(&rows),
        false => names.iter().map(|n| Arc::from(n.as_str())).collect(),
    };
    let limit = crate::py::max_index_runs(py)?;
    let mut reads = Reads::default();
    let mut snapped: HashMap<(usize, Arc<str>), Def> = HashMap::new();
    for name in &names {
        let unknown = rows.unknown(name);
        for i in (0..rows.len()).filter(|&i| unknown[i]) {
            let def = match reads.coord(py, s.get(), &rows, i, name)? {
                Some(Coord::Numeric(c)) => {
                    Def::of_numeric(&c, limit).map_err(|e| to_py(py, e, None))?
                }
                Some(Coord::Text(t)) => Def::of_text(&t, &t.store.descr()),
                None => continue,
            };
            snapped.insert((i, name.clone()), def);
        }
    }
    if snapped.is_empty() {
        return Ok(spool.clone());
    }
    reads.warn(py)?;
    let dims = trimmed(py, s.get(), &rows)?;
    let cands = s.get().engine(py, |v| v.ordered())?;
    let rel = identity(&rows, &cands, &dims, &token(), &snapped);
    let origins = (0..rows.len()).map(|row| Origin { part: 0, row }).collect();
    let out = of_parts(
        &spool.get_type(),
        rel,
        vec![(s.unbind(), rows)],
        origins,
        None,
        true,
        PyDict::new(py),
    )?;
    super::backend::keep(spool, out)
}

/// The spool stating exactly the riders a selection bounds (`_resolving`):
/// a selection keeps patches by the labels of a rider it bounds, so those
/// some row states unknown are read first. Only a cut (a selection or a
/// plan) leaves one unknown. None where nothing needs reading.
pub fn resolving<'py>(
    spool: &Bound<'py, PyAny>,
    coords: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = spool.py();
    let s = state(spool)?;
    let cut = !s.get().residuals.bind(py).is_empty()
        || matches!(s.get().source, Source::Plan(_) | Source::Union(_));
    if !cut {
        return Ok(None);
    }
    let mut bounded = vec![];
    for (k, v) in coords.iter() {
        if !(v.is_none() || v.is(py.Ellipsis()) || fully_open(&v)?) {
            bounded.push(k.extract::<String>()?);
        }
    }
    if bounded.is_empty() {
        return Ok(None);
    }
    let rows = s.get().framed_rows(py)?;
    let unknown: Vec<Arc<str>> = unresolved(&rows)
        .into_iter()
        .filter(|n| bounded.iter().any(|b| **b == **n))
        .collect();
    if unknown.is_empty() {
        return Ok(None);
    }
    let names = PyTuple::new(py, unknown.iter().map(|n| &**n))?;
    spool.call_method1("load_coords", names).map(Some)
}

/// A (start, stop) range with no bound on either end (`_fully_open`).
fn fully_open(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok(pair) = value.cast::<PyTuple>() else {
        return Ok(false);
    };
    if pair.len() != 2 {
        return Ok(false);
    }
    for x in pair.iter() {
        if !(x.is_none() || x.is(value.py().Ellipsis())) {
            return Ok(false);
        }
    }
    Ok(true)
}
