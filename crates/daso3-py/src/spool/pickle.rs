//! Pickling a spool. A root directory or file spool pickles as its path
//! and opens again; any other spool pickles its presented rows, with the
//! definitions and side rows they reference, and what loads them: the
//! directory they are files of, the live patches they name, or a union's
//! parts. A restored view's membership is fixed, as its rows are.

use std::sync::Arc;

use daso3_core::catalog::union::Origin;
use daso3_core::catalog::view::{Memory, Spec, View};
use daso3_core::relation::codec;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use super::chunk::Planned;
use super::memory::Live;
use super::union::Union;
use super::{Source, State, state};
use daso3_core::assemble;

/// What restores a pickled spool.
fn restorer(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    Ok(python!(py, "daso3._engine", "spool_restore")?.clone())
}

/// The rows of a state, as bytes.
fn rows<'py>(py: Python<'py>, s: &State) -> PyResult<Bound<'py, PyBytes>> {
    let rel = s.engine(py, |v| v.realized())?;
    Ok(PyBytes::new(py, &codec::encode(&rel)))
}

/// What loads a state's rows, as Python values.
fn source<'py>(py: Python<'py>, cls: &Bound<'py, PyAny>, s: &State) -> PyResult<Bound<'py, PyAny>> {
    let rel = s.engine(py, |v| v.realized())?;
    Ok(match &s.source {
        Source::Directory(dir) => {
            let file = dir.file.as_ref().map(|f| f.0.to_string_lossy().to_string());
            let index = dir.read_only().then(|| dir.path());
            let root = dir.root.to_string_lossy().to_string();
            let snap = super::host::snap_of(py, dir)?;
            ("directory", root, file, snap, index)
                .into_pyobject(py)?
                .into_any()
        }
        Source::Live(live) => {
            // a view of patches keeps those its frame presents
            if s.is_view() {
                s.framed_rows(py)?;
            }
            let held = PyDict::new(py);
            for i in 0..rel.len() {
                let path = rel.rows.source_path.value(i);
                if let Some(p) = live.patches.get(path) {
                    held.set_item(path, p.bind(py))?;
                }
            }
            ("live", held).into_pyobject(py)?.into_any()
        }
        Source::Plan(planned) => {
            // only the outputs presented, and the parent rows they draw on
            let wanted: std::collections::HashSet<usize> = (0..rel.len())
                .map(|i| (rel.rows.patch_row.value(i) - 1) as usize)
                .collect();
            let kept = planned.plan.kept(&wanted);
            let parent = spool_of_rows(py, cls, planned.parent.get(), &kept.rows)?;
            let plan = PyBytes::new(py, &kept.encode());
            let (merge, outer) = (planned.merge.bind(py), planned.outer.bind(py));
            ("plan", parent, plan, merge, outer)
                .into_pyobject(py)?
                .into_any()
        }
        Source::Union(u) => {
            // only the parts' rows the presented rows name
            let mut origins: Vec<(usize, usize)> =
                u.origins.iter().map(|o| (o.part, o.row)).collect();
            let mut named: Vec<usize> = (0..rel.len())
                .map(|i| (rel.rows.patch_row.value(i) - 1) as usize)
                .collect();
            named.sort_unstable();
            named.dedup();
            let parts = PyList::empty(py);
            for (p, (part, part_rows)) in u.parts.iter().enumerate() {
                let mut kept: Vec<usize> = named
                    .iter()
                    .map(|&k| u.origins[k])
                    .filter(|o| o.part == p)
                    .map(|o| o.row)
                    .collect();
                kept.sort_unstable();
                kept.dedup();
                for &k in &named {
                    if origins[k].0 == p {
                        origins[k].1 = kept.binary_search(&origins[k].1).expect("kept");
                    }
                }
                let held = part_rows.take(&kept);
                let spool = spool_of_rows(py, cls, part.get(), &held)?;
                parts.append((spool, PyBytes::new(py, &codec::encode(&held))))?;
            }
            match &u.snap {
                Some(snap) => ("union", parts, origins, snap)
                    .into_pyobject(py)?
                    .into_any(),
                None => ("union", parts, origins).into_pyobject(py)?.into_any(),
            }
        }
    })
}

/// A spool of a state holding just these of its rows, to pickle.
fn spool_of_rows<'py>(
    py: Python<'py>,
    cls: &Bound<'py, PyAny>,
    s: &State,
    rows: &daso3_core::relation::Relation,
) -> PyResult<Bound<'py, PyAny>> {
    let mut seen = std::collections::HashSet::new();
    let ids: Vec<i64> = rows
        .rows
        .patch_row
        .values()
        .iter()
        .copied()
        .filter(|x| seen.insert(*x))
        .collect();
    let spec = Spec {
        ids: Some(Arc::new(ids)),
        ..s.view.spec.clone()
    };
    let spool = python!(py, "builtins", "object")?.call_method1("__new__", (cls,))?;
    spool.setattr(
        pyo3::intern!(py, "_state"),
        Bound::new(py, s.derive(py, spec, None))?,
    )?;
    Ok(spool)
}

/// Pickle the spool.
#[pyfunction]
pub fn spool_reduce<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let py = spool.py();
    let s = state(spool)?;
    let s = s.get();
    s.check(py)?;
    let cls = spool.get_type().into_any();
    let root = s.view.spec.preds.is_empty()
        && s.view.spec.log.is_empty()
        && s.view.spec.order.is_none()
        && s.view.spec.ids.is_none();
    if let (true, Source::Directory(dir)) = (root, &s.source) {
        let snap = super::host::snap_of(py, dir)?;
        if dir.read_only() {
            let args = (cls, "index", dir.path(), &dir.root, snap);
            return reduced(spool, args.into_pyobject(py)?.into_any());
        }
        let path: String = match &dir.file {
            Some(f) => f.0.to_string_lossy().to_string(),
            None => dir.root.to_string_lossy().to_string(),
        };
        let args = (cls, "path", path, snap);
        return reduced(spool, args.into_pyobject(py)?.into_any());
    }
    let args = (
        &cls,
        "rows",
        rows(py, s)?,
        s.residuals.bind(py),
        source(py, &cls, s)?,
    );
    reduced(spool, args.into_pyobject(py)?.into_any())
}

/// The restorer and its arguments, and the backend the spool was set to,
/// which restoring puts back.
fn reduced<'py>(
    spool: &Bound<'py, PyAny>,
    args: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = spool.py();
    let Some(on) = super::backend::of(spool)? else {
        return PyTuple::new(py, [restorer(py)?, args]);
    };
    let kept = PyDict::new(py);
    kept.set_item("_backend", on)?;
    PyTuple::new(py, [restorer(py)?, args, kept.into_any()])
}

/// The refusal of a pickle that holds no spool.
fn malformed() -> PyErr {
    pyo3::exceptions::PyValueError::new_err("These bytes hold no pickled spool.")
}

/// A relation from pickled bytes.
fn relation(bytes: &Bound<'_, PyAny>) -> PyResult<daso3_core::relation::Relation> {
    let bytes = bytes.cast::<PyBytes>()?;
    codec::decode(bytes.as_bytes()).map_err(|_| malformed())
}

/// Whether what each row names by its id less one is something its source
/// holds.
fn named(rel: &daso3_core::relation::Relation, holds: impl Fn(usize) -> bool) -> bool {
    let row = |&id: &i64| {
        id.checked_sub(1)
            .and_then(|k| usize::try_from(k).ok())
            .is_some_and(&holds)
    };
    rel.rows.patch_row.values().iter().all(row)
}

/// A spool restored from its pickle.
#[pyfunction]
#[pyo3(signature = (cls, kind, *args))]
pub fn spool_restore<'py>(
    cls: &Bound<'py, PyAny>,
    kind: &str,
    args: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    if kind == "path" {
        let kwargs = PyDict::new(py);
        kwargs.set_item("snap", args.get_item(1)?)?;
        return python!(py, "daso3", "spool")?.call((args.get_item(0)?,), Some(&kwargs));
    }
    if kind == "index" {
        let (index, root, snap) = (args.get_item(0)?, args.get_item(1)?, args.get_item(2)?);
        return super::directory::read_only(cls, &index, Some(&root), &snap);
    }
    let rel = relation(&args.get_item(0)?)?;
    let residuals = args.get_item(1)?.cast_into::<PyTuple>()?;
    let given = args.get_item(2)?;
    let tag: String = given.get_item(0)?.extract()?;
    let source = match tag.as_str() {
        "directory" => {
            let root = given.get_item(1)?;
            let file: Option<String> = given.get_item(2)?.extract()?;
            let snap = given.get_item(3)?;
            let opened = match given.get_item(4)?.extract::<Option<Bound<'_, PyAny>>>()? {
                Some(index) => super::directory::read_only(cls, &index, Some(&root), &snap)?,
                None => {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("snap", &snap)?;
                    let path = match file {
                        Some(file) => file.into_pyobject(py)?.into_any(),
                        None => root,
                    };
                    python!(py, "daso3", "spool")?.call((path,), Some(&kwargs))?
                }
            };
            let s = state(&opened)?;
            s.get().source.clone()
        }
        "live" => {
            let held = given.get_item(1)?.cast_into::<PyDict>()?;
            let mut patches = super::memory::Patches::default();
            for (k, v) in held.iter() {
                patches.insert(k.extract::<String>()?.into(), v.unbind());
            }
            Source::Live(Arc::new(Live::held(patches)))
        }
        "plan" => restore_plan(&given, &rel)?,
        _ => {
            let mut parts = vec![];
            for item in given.get_item(1)?.try_iter()? {
                let item = item?;
                let s = state(&item.get_item(0)?)?;
                let rows = Arc::new(relation(&item.get_item(1)?)?);
                parts.push((s.unbind(), rows));
            }
            let origins: Vec<(usize, usize)> = given.get_item(2)?.extract()?;
            // the origins the rows name; a view's pickle keeps only those parts' rows
            let held = |k: usize| {
                origins.get(k).is_some_and(|&(part, row)| {
                    parts.get(part).is_some_and(|(_, rows)| row < rows.len())
                })
            };
            if !named(&rel, held) {
                return Err(malformed());
            }
            let origins = origins
                .into_iter()
                .map(|(part, row)| Origin { part, row })
                .collect();
            let snap = match given.len()? {
                4 => Some(given.get_item(3)?.cast_into::<PyTuple>()?.unbind()),
                _ => None,
            };
            Source::Union(Arc::new(Union {
                parts,
                origins,
                snap,
            }))
        }
    };
    // the rows are what they were: a membership, which a root never is
    let ids: Vec<i64> = rel.rows.patch_row.values().to_vec();
    let view = View::new(
        Arc::new(Memory::of(rel)),
        Spec {
            ids: Some(Arc::new(ids)),
            ..Spec::default()
        },
    );
    let state = State::new(view, source, residuals.unbind());
    let out = python!(py, "builtins", "object")?.call_method1("__new__", (cls,))?;
    out.setattr(pyo3::intern!(py, "_state"), Bound::new(py, state)?)?;
    Ok(out)
}

/// A plan's source from its pickle, each of the rows one of its outputs.
fn restore_plan(
    given: &Bound<'_, PyAny>,
    rel: &daso3_core::relation::Relation,
) -> PyResult<Source> {
    let bytes = given.get_item(2)?;
    let plan =
        assemble::Planned::decode(bytes.cast::<PyBytes>()?.as_bytes()).map_err(|_| malformed())?;
    if !named(rel, |k| k < plan.members.len()) {
        return Err(malformed());
    }
    Ok(Source::Plan(Arc::new(Planned {
        plan,
        parent: state(&given.get_item(1)?)?.unbind(),
        merge: given.get_item(3)?.cast_into::<PyDict>()?.unbind(),
        outer: given.get_item(4)?.cast_into::<PyTuple>()?.unbind(),
    })))
}
