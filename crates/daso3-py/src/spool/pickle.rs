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

use super::chunk::{Mode, Planned};
use super::memory::Live;
use super::union::Union;
use super::{Source, State, state};
use daso3_core::plan::chunk::{Member, Stretch};
use daso3_core::plan::grids::Exact;
use daso3_core::relation::defs::Bound as End;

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
            ("directory", dir.root.to_string_lossy().to_string(), file)
                .into_pyobject(py)?
                .into_any()
        }
        Source::Live(live) => {
            let held = PyDict::new(py);
            for i in 0..rel.len() {
                let path = rel.rows.source_path.value(i);
                if let Some(p) = live.patches.get(path) {
                    held.set_item(path, p.bind(py))?;
                }
            }
            ("live", held).into_pyobject(py)?.into_any()
        }
        Source::Plan(plan) => {
            // only the outputs presented, and the parent rows they draw on
            let wanted: std::collections::HashSet<usize> = (0..rel.len())
                .map(|i| (rel.rows.patch_row.value(i) - 1) as usize)
                .collect();
            let mut kept: Vec<usize> = plan
                .members
                .iter()
                .enumerate()
                .filter(|(o, _)| wanted.contains(o))
                .flat_map(|(_, held)| held.iter().map(|m| m.row))
                .collect();
            kept.sort_unstable();
            kept.dedup();
            let at: std::collections::HashMap<usize, usize> =
                kept.iter().enumerate().map(|(k, &i)| (i, k)).collect();
            let plan_rows = plan.rows.take(&kept);
            let parent = spool_of_rows(py, cls, plan.parent.get(), &plan_rows)?;
            let rows = PyBytes::new(py, &codec::encode(&plan_rows));
            let members = PyList::empty(py);
            for (o, held) in plan.members.iter().enumerate() {
                let out = PyList::empty(py);
                for m in held.iter().filter(|_| wanted.contains(&o)) {
                    out.append((
                        m.output,
                        at[&m.row],
                        end_out(py, &m.lo)?,
                        end_out(py, &m.hi)?,
                        m.step.as_ref().map(|x| end_out(py, x)).transpose()?,
                        m.modified,
                        m.units.as_deref(),
                    ))?;
                }
                members.append(out)?;
            }
            let stretches = PyList::empty(py);
            for x in &plan.stretches {
                stretches.append(stretch_out(py, x.as_ref())?)?;
            }
            let mode = match plan.mode {
                Mode::Chunk => "chunk",
                Mode::Concat => "concat",
            };
            (
                "plan",
                (parent, rows, &plan.dim, mode, plan.count),
                (
                    plan.conflict.bind(py),
                    plan.merge.bind(py),
                    members,
                    stretches,
                    plan.outer.bind(py),
                    (
                        plan.raw,
                        plan.ranged
                            .as_ref()
                            .map(|r| kept.iter().map(|&i| r[i]).collect::<Vec<_>>()),
                        kept.iter().map(|&i| plan.enveloped[i]).collect::<Vec<_>>(),
                        kept.iter().map(|&i| plan.restated[i]).collect::<Vec<_>>(),
                    ),
                ),
            )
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
            ("union", parts, origins).into_pyobject(py)?.into_any()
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
        let path: String = match &dir.file {
            Some(f) => f.0.to_string_lossy().to_string(),
            None => dir.root.to_string_lossy().to_string(),
        };
        let args = (cls, "path", path);
        return PyTuple::new(py, [restorer(py)?, args.into_pyobject(py)?.into_any()]);
    }
    let args = (
        &cls,
        "rows",
        rows(py, s)?,
        s.residuals.bind(py),
        source(py, &cls, s)?,
    );
    PyTuple::new(py, [restorer(py)?, args.into_pyobject(py)?.into_any()])
}

/// A relation from pickled bytes.
fn relation(bytes: &Bound<'_, PyAny>) -> PyResult<daso3_core::relation::Relation> {
    let bytes = bytes.cast::<PyBytes>()?;
    codec::decode(bytes.as_bytes())
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("These bytes hold no pickled spool."))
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
        return python!(py, "daso3", "spool")?.call1((args.get_item(0)?,));
    }
    let rel = relation(&args.get_item(0)?)?;
    let residuals = args.get_item(1)?.cast_into::<PyTuple>()?;
    let given = args.get_item(2)?;
    let tag: String = given.get_item(0)?.extract()?;
    let source = match tag.as_str() {
        "directory" => {
            let root: String = given.get_item(1)?.extract()?;
            let file: Option<String> = given.get_item(2)?.extract()?;
            let opened = python!(py, "daso3", "spool")?.call1((file.unwrap_or(root),))?;
            let s = state(&opened)?;
            s.get().source.clone()
        }
        "live" => {
            let held = given.get_item(1)?.cast_into::<PyDict>()?;
            let mut patches = std::collections::HashMap::new();
            for (k, v) in held.iter() {
                patches.insert(k.extract::<String>()?, v.unbind());
            }
            Source::Live(Arc::new(Live { patches }))
        }
        "plan" => restore_plan(&given)?,
        _ => {
            let mut parts = vec![];
            for item in given.get_item(1)?.try_iter()? {
                let item = item?;
                let s = state(&item.get_item(0)?)?;
                let rows = Arc::new(relation(&item.get_item(1)?)?);
                parts.push((s.unbind(), rows));
            }
            let origins: Vec<(usize, usize)> = given.get_item(2)?.extract()?;
            let origins = origins
                .into_iter()
                .map(|(part, row)| Origin { part, row })
                .collect();
            Source::Union(Arc::new(Union { parts, origins }))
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

/// A bound as Python values: its kind and number.
fn end_out<'py>(py: Python<'py>, b: &End) -> PyResult<Bound<'py, PyAny>> {
    Ok(match b {
        End::Num(x) => ("n", *x).into_pyobject(py)?.into_any(),
        End::Ticks(t) => ("t", *t).into_pyobject(py)?.into_any(),
        End::Str(s) => ("s", &**s).into_pyobject(py)?.into_any(),
    })
}

/// A bound from its Python values.
fn end_in(x: &Bound<'_, PyAny>) -> PyResult<End> {
    let kind: String = x.get_item(0)?.extract()?;
    Ok(match kind.as_str() {
        "n" => End::Num(x.get_item(1)?.extract()?),
        "t" => End::Ticks(x.get_item(1)?.extract()?),
        _ => End::Str(Arc::from(x.get_item(1)?.extract::<String>()?)),
    })
}

/// A stretch slice as Python values.
fn stretch_out<'py>(py: Python<'py>, s: Option<&Stretch>) -> PyResult<Bound<'py, PyAny>> {
    Ok(match s {
        None => py.None().into_bound(py),
        Some(Stretch::Labels) => "labels".into_pyobject(py)?.into_any(),
        Some(Stretch::Exact {
            grid,
            first,
            size,
            dtype,
        }) => (
            "exact",
            (grid.origin, grid.num, grid.den, grid.count, grid.phase),
            *first,
            *size,
            &**dtype,
        )
            .into_pyobject(py)?
            .into_any(),
        Some(Stretch::Float {
            origin,
            step,
            count,
            first,
            size,
            dtype,
        }) => ("float", (*origin, *step, *count), *first, *size, &**dtype)
            .into_pyobject(py)?
            .into_any(),
    })
}

/// A stretch slice from its Python values.
fn stretch_in(x: &Bound<'_, PyAny>) -> PyResult<Option<Stretch>> {
    if x.is_none() {
        return Ok(None);
    }
    if let Ok(s) = x.extract::<String>() {
        return Ok((s == "labels").then_some(Stretch::Labels));
    }
    let kind: String = x.get_item(0)?.extract()?;
    let first: i64 = x.get_item(2)?.extract()?;
    let size: i64 = x.get_item(3)?.extract()?;
    let dtype = Arc::from(x.get_item(4)?.extract::<String>()?);
    let terms = x.get_item(1)?;
    Ok(Some(if kind == "exact" {
        let (origin, num, den, count, phase): (i128, i128, i128, i64, i128) = terms.extract()?;
        Stretch::Exact {
            grid: Exact {
                origin,
                num,
                den,
                count,
                phase,
            },
            first,
            size,
            dtype,
        }
    } else {
        let (origin, step, count): (f64, f64, i64) = terms.extract()?;
        Stretch::Float {
            origin,
            step,
            count,
            first,
            size,
            dtype,
        }
    }))
}

/// A plan's source from its pickle.
fn restore_plan(given: &Bound<'_, PyAny>) -> PyResult<Source> {
    let head = given.get_item(1)?;
    let parent = state(&head.get_item(0)?)?;
    let rows = Arc::new(relation(&head.get_item(1)?)?);
    let dim: String = head.get_item(2)?.extract()?;
    let mode = if head.get_item(3)?.extract::<String>()? == "concat" {
        Mode::Concat
    } else {
        Mode::Chunk
    };
    let count: Option<usize> = head.get_item(4)?.extract()?;
    let tail = given.get_item(2)?;
    let mut members = vec![];
    for held in tail.get_item(2)?.try_iter()? {
        let mut out = vec![];
        for m in held?.try_iter()? {
            let m = m?;
            let step = m.get_item(4)?;
            out.push(Member {
                output: m.get_item(0)?.extract()?,
                row: m.get_item(1)?.extract()?,
                lo: end_in(&m.get_item(2)?)?,
                hi: end_in(&m.get_item(3)?)?,
                step: if step.is_none() {
                    None
                } else {
                    Some(end_in(&step)?)
                },
                modified: m.get_item(5)?.extract()?,
                units: m.get_item(6)?.extract::<Option<String>>()?.map(Arc::from),
            });
        }
        members.push(out);
    }
    let stretches = tail
        .get_item(3)?
        .try_iter()?
        .map(|x| stretch_in(&x?))
        .collect::<PyResult<_>>()?;
    Ok(Source::Plan(Arc::new(Planned {
        mode,
        count,
        parent: parent.unbind(),
        outer: tail.get_item(4)?.cast_into::<PyTuple>()?.unbind(),
        raw: tail.get_item(5)?.get_item(0)?.extract()?,
        ranged: tail.get_item(5)?.get_item(1)?.extract()?,
        enveloped: tail.get_item(5)?.get_item(2)?.extract()?,
        restated: tail.get_item(5)?.get_item(3)?.extract()?,
        rows,
        dim,
        conflict: tail.get_item(0)?.unbind(),
        merge: tail.get_item(1)?.cast_into::<PyDict>()?.unbind(),
        stretches,
        members,
    })))
}
