//! Riders of unknown range at the spool (`Spool.unresolved_coords`,
//! `Spool.load_coords`). A cut the index can't place on a rider's samples
//! states its range unknown; reading its labels states it exactly, in a
//! view of the rows restated as they load.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use dasrust_core::assemble::frames::Sources;
use dasrust_core::catalog::replay::Selection;
use dasrust_core::catalog::replay::loaded::{dimensions, dims_of, wanted};
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::catalog::view::Spec;
use dasrust_core::coords::Coord;
use dasrust_core::index::union::Origin;
use dasrust_core::plan::derived::identity;
use dasrust_core::relation::{Def, Relation};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::chunk::Reads;
use super::labels::{names_labels, planned};
use super::select::Names;
use super::union::{of_parts, token};
use super::{Source, State, spool_of, state};
use crate::errors::{Raised, dascore};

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
    if let Some((first, later)) = beside(py, s.get(), &rows, &names)? {
        // what the others cut can wait until these are stated
        let out = loaded(&spool_of(spool, first)?, names)?;
        return apply(&out, later);
    }
    loaded(spool, names)
}

/// A state's selections, as its view replays them and as its loads take them.
type Taken = (Vec<Selection>, Residuals);

/// The state without the selections beside what stating `names` reads, and
/// those (`_selections_beside`): the rows restated state no gap a selection
/// leaves, so one on another dimension is made on them instead. None where
/// there is none.
fn beside(
    py: Python<'_>,
    s: &State,
    rows: &Relation,
    names: &[Arc<str>],
) -> PyResult<Option<(State, Taken)>> {
    let log = &s.view.spec.log;
    let read = dimensions(rows, names, log);
    if read.is_empty() {
        return Ok(None);
    }
    let first = |name: &str| !dims_of(rows, name).is_disjoint(&read);
    let later = |name: &str| !first(name);
    let part = |keep: &dyn Fn(&str) -> bool| -> Taken {
        // coordinates of one dimension selected in one call stay in one,
        // which refuses them where they count samples
        let kept = |s: &Selection| {
            let at: Vec<usize> = (0..s.coords.len())
                .filter(|&k| keep(&s.coords[k].0))
                .collect();
            (!at.is_empty()).then(|| s.only(&at))
        };
        (log.iter().filter_map(kept).collect(), s.given.only(keep))
    };
    let later = part(&later);
    if later.0.is_empty() {
        return Ok(None);
    }
    let (log, given) = part(&first);
    let spec = Spec {
        preds: s.view.spec.preds.clone(),
        log,
        order: None,
        ids: Some(Arc::new(rows.rows.patch_row.values().to_vec())),
    };
    Ok(Some((s.derive(py, spec, Some(given)), later)))
}

/// The spool with more selections made on the rows it presents.
fn apply<'py>(spool: &Bound<'py, PyAny>, (log, given): Taken) -> PyResult<Bound<'py, PyAny>> {
    let s = state(spool)?;
    let s = s.get();
    let mut spec = s.view.spec.clone();
    spec.log.extend(log);
    spool_of(spool, s.narrowed(spool.py(), spec, s.given.then(&given)))
}

/// `load_coords` of a spool whose selections all cut what it reads.
fn loaded<'py>(spool: &Bound<'py, PyAny>, names: Vec<Arc<str>>) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    let rows = s.get().framed_rows(py)?;
    let (wanted, mut cut) = wanted(&rows, &names, s.get().given.log());
    let limit = crate::py::max_index_runs(py)?;
    let mut reads = Reads::new(py, s.get());
    let mut snapped: HashMap<(usize, Arc<str>), Def> = HashMap::new();
    let mut kept = vec![true; rows.len()];
    for (name, lost) in &wanted {
        for &i in lost {
            if snapped.contains_key(&(i, name.clone())) {
                continue;
            }
            let read = reads.coords(&rows, i, name, true).raised(py)?;
            let def = match read.as_ref().and_then(|m| m.entry(name)).map(|e| &e.coord) {
                Some(Coord::Numeric(c)) => Def::of_numeric(c, limit).raised(py)?,
                Some(Coord::Text(t)) => Def::of_text(t),
                None => {
                    cut.remove(&**name);
                    continue;
                }
            };
            kept[i] &= def.len != Some(0);
            snapped.insert((i, name.clone()), def);
        }
    }
    if snapped.is_empty() {
        return Ok(spool.clone());
    }
    reads.warn()?;
    let dims = s.get().residuals(py)?.trimmed_by(&rows);
    let cands = s.get().engine(py, |v| v.ordered())?;
    let rel = identity(&rows, &cands, &dims, &token(), &snapped, &cut);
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
    let out = super::keep(spool, out)?;
    // a patch a selection left without samples goes
    match kept.contains(&false) {
        true => out.get_item(PyArray1::from_vec(py, kept)),
        false => Ok(out),
    }
}

/// The spool stating exactly the riders a selection bounds (`_resolving`):
/// a selection keeps patches by the labels of a rider it bounds, so those
/// some row states unknown are read first. Only a cut (a selection or a
/// plan) leaves one unknown. None where nothing needs reading.
pub fn resolving<'py>(
    spool: &Bound<'py, PyAny>,
    coords: Option<&Bound<'py, PyAny>>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = spool.py();
    let s = state(spool)?;
    let s = s.get();
    if s.given.is_empty() && matches!(s.source, Source::Directory(_) | Source::Live(_)) {
        return Ok(None);
    }
    // a bare name is an attr's first, as the selection resolves it
    let tagged = python!(py, "dascore.extensions", "selector_spec_names")?.call1((coords,))?;
    let attrs = Names::of(py, s)?.attrs;
    let bounds = PyDict::new(py);
    for (k, v) in kwargs.iter() {
        if tagged.contains(&k)? || !attrs.contains(&k.extract::<String>()?) {
            bounds.set_item(k, v)?;
        }
    }
    if let Some(c) = coords.and_then(|c| c.cast::<PyDict>().ok()) {
        bounds.update(c.as_mapping())?;
    }
    let plans = planned(py, s)?;
    let mut bounded = HashSet::new();
    for name in python!(py, "dasrust.core._members", "bounded")?
        .call1((&bounds,))?
        .try_iter()?
    {
        let name = name?;
        let value = bounds.as_any().get_item(&name)?;
        // labels cut each patch as it loads, but a plan's
        if plans || !names_labels(&value)? {
            bounded.insert(name.extract::<String>()?);
        }
    }
    if bounded.is_empty() || (!plans && s.residuals(py)?.is_empty()) {
        return Ok(None);
    }
    let rows = s.framed_rows(py)?;
    let mut unknown = unresolved(&rows);
    unknown.retain(|n| bounded.contains(&**n));
    if unknown.is_empty() {
        return Ok(None);
    }
    let names = PyTuple::new(py, unknown.iter().map(|n| &**n))?;
    spool.call_method1("load_coords", names).map(Some)
}
