//! Pickling a spool. A root directory or file spool pickles as its path
//! and opens again; any other spool pickles the rows it presents, with the
//! definitions and side rows they reference, as they were before its
//! selections cut them, and those, and what loads the rows: the
//! directory they are files of, the live patches they name, or a union's
//! parts. A restored view's membership is fixed, as its rows are, and it
//! knows the names its base knew, of rows left out too. A plan's
//! parent and a union's parts carry their rows too, so their directory
//! reopens no index, as dascore's plans and unions carry theirs.

use std::sync::Arc;

use dasrust_core::catalog::replay::codec as selections;
use dasrust_core::catalog::view::{AttrMeta, CoordMeta, Memory, Meta, Spec, View};
use dasrust_core::index::base::Directory;
use dasrust_core::index::conn::Fresh;
use dasrust_core::index::union::Origin;
use dasrust_core::relation::codec;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use super::chunk::Planned;
use super::memory::Live;
use super::residuals::{as_tuple, merge_dict, merge_of, residuals_of};
use super::union::Union;
use super::{Source, State, state};
use crate::errors::Raised;
use dasrust_core::assemble;

/// The layout of a pickle of rows: raised with any change to what it holds
/// or how its relation and plan are encoded, so a pickle of another layout
/// is refused rather than misread.
const ROWS_FORMAT: u32 = 4;

/// What restores a pickled spool.
fn restorer(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    Ok(python!(py, "dasrust._engine", "spool_restore")?.clone())
}

/// The attrs and coordinates a pickled base knew, as Python values.
type Names = (
    Vec<(String, String, String, Option<String>)>,
    Vec<(String, String, Option<String>, Option<bool>, Option<String>)>,
);

/// The names the base of a state knows, by which a spool of any of its rows
/// is sorted and selected from.
fn names(py: Python<'_>, s: &State) -> PyResult<Names> {
    let meta = s.engine(py, |v| v.base.meta())?;
    let text = |x: &Arc<str>| x.to_string();
    let attrs = (meta.attrs.iter()).map(|a| {
        (
            text(&a.name),
            text(&a.kind),
            text(&a.column),
            a.units.as_ref().map(text),
        )
    });
    let coords = meta.coords.iter().map(|c| {
        let (units, dtype) = (c.units.as_ref().map(text), c.dtype.as_ref().map(text));
        (text(&c.name), text(&c.kind), units, c.relative, dtype)
    });
    Ok((attrs.collect(), coords.collect()))
}

/// The metadata `names` states.
fn meta_of((attrs, coords): Names) -> Meta {
    let attr = |(name, kind, column, units): (String, String, String, Option<String>)| AttrMeta {
        name: name.into(),
        kind: kind.into(),
        column: column.into(),
        units: units.map(Arc::from),
    };
    let coord = |(name, kind, units, relative, dtype): (
        String,
        String,
        Option<String>,
        _,
        Option<String>,
    )| CoordMeta {
        name: name.into(),
        kind: kind.into(),
        units: units.map(Arc::from),
        relative,
        dtype: dtype.map(Arc::from),
    };
    Meta {
        attrs: attrs.into_iter().map(attr).collect(),
        coords: coords.into_iter().map(coord).collect(),
    }
}

/// How a directory or file was opened, to open it again as it was: its
/// root, its file, the snap and `max_shift` its index records, and its index
/// where not the one the directory's own lookup finds, with whether it was
/// opened read-only.
fn opened_as<'py>(py: Python<'py>, s: &State, dir: &Directory) -> PyResult<Bound<'py, PyTuple>> {
    let file = match &dir.file {
        Some((file, ..)) => Some(super::directory::file_path(py, s, dir, file)?),
        None => None,
    };
    let kept = match dir.read_only() || dir.file.is_some() {
        true => dir.read_only().then(|| dir.path()),
        false => Some(dir.path())
            .filter(|p| *p != super::directory::index_path(py, &dir.root).unwrap_or_default()),
    };
    let snap = super::host::snap_of(py, dir)?;
    let root = dir.root.to_string_lossy().to_string();
    (root, file, snap, kept, dir.read_only(), dir.decode.1).into_pyobject(py)
}

/// A directory or file opened again as `opened_as` describes it, under the
/// `max_shift` it was opened with.
fn reopened<'py>(
    cls: &Bound<'py, PyAny>,
    given: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let root = given.get_item(0)?;
    let file = given.get_item(1)?.extract::<Option<Bound<'py, PyAny>>>()?;
    let snap = given.get_item(2)?;
    let kept = given.get_item(3)?.extract::<Option<Bound<'py, PyAny>>>()?;
    let (read_only, shift): (bool, f64) =
        (given.get_item(4)?.extract()?, given.get_item(5)?.extract()?);
    let kwargs = PyDict::new(py);
    kwargs.set_item("max_shift", shift)?;
    let context = python!(py, "dascore.config", "config_context")?.call((), Some(&kwargs))?;
    crate::py::within(&context, |_| {
        if let (true, Some(index)) = (read_only, &kept) {
            return super::directory::read_only(cls, index, Some(&root), &snap);
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("snap", &snap)?;
        kwargs.set_item("index", &kept)?;
        let path = file.unwrap_or_else(|| root.clone());
        python!(py, "dasrust", "spool")?.call((path,), Some(&kwargs))
    })
}

/// What loads a state's rows, as Python values; a directory `within`
/// another state's pickle is detached from its index.
fn source<'py>(
    py: Python<'py>,
    cls: &Bound<'py, PyAny>,
    s: &State,
    within: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let rel = s.engine(py, |v| v.realized())?;
    Ok(match &s.source {
        Source::Directory(dir) => {
            let opened = opened_as(py, s, dir)?;
            match within && dir.file.is_none() {
                true => {
                    // what merging the rows asks of the index; an index
                    // that cannot be read says yes, and members load as patches
                    let riders = dir.has_riders().unwrap_or(true);
                    ("detached", opened, riders).into_pyobject(py)?.into_any()
                }
                false => ("directory", opened).into_pyobject(py)?.into_any(),
            }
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
            let parent = nested(py, cls, planned.parent.get(), &kept.rows)?;
            let plan = PyBytes::new(py, &kept.encode());
            // the pickle's own tuple and dict, which nothing done to them
            // brings back to the plan
            let merge = merge_dict(py, planned.merge.as_ref())?;
            let outer = as_tuple(py, &planned.outer)?;
            let pending = s.pending.as_ref().map(|p| p.as_tuple(py)).transpose()?;
            let windows = planned.windows.clone();
            let stamps = planned.stamps.clone();
            ("plan", parent, plan, merge, outer, pending, windows, stamps)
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
                let part = nested(py, cls, part.get(), &held)?;
                parts.append((part, PyBytes::new(py, &codec::encode(&held))))?;
            }
            (
                "union",
                parts,
                origins,
                &u.snap,
                u.restated,
                &u.decodes,
                &u.presented,
            )
                .into_pyobject(py)?
                .into_any()
        }
    })
}

/// A state holding just these of its rows, pickled inside another's: what
/// `restored` takes.
fn nested<'py>(
    py: Python<'py>,
    cls: &Bound<'py, PyAny>,
    s: &State,
    kept: &dasrust_core::relation::Relation,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut seen = std::collections::HashSet::new();
    let ids: Vec<i64> = kept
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
    let held = s.derive(py, spec, None);
    held.check(py)?;
    PyTuple::new(py, fields(py, cls, &held, true)?)
}

/// What `restored` takes of a state: its rows before its selections cut
/// them, those as given, what loads the rows, the names its base knows, and
/// the selections as they are replayed.
fn fields<'py>(
    py: Python<'py>,
    cls: &Bound<'py, PyAny>,
    s: &State,
    within: bool,
) -> PyResult<[Bound<'py, PyAny>; 5]> {
    let rows = s.engine(py, |v| v.uncut())?;
    Ok([
        PyBytes::new(py, &codec::encode(&rows)).into_any(),
        as_tuple(py, &s.given)?.into_any(),
        source(py, cls, s, within)?,
        names(py, s)?.into_pyobject(py)?.into_any(),
        PyBytes::new(py, &selections::encode(&s.view.spec.log)).into_any(),
    ])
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
        let args = (cls, "opened", opened_as(py, s, dir)?);
        return reduced(spool, args.into_pyobject(py)?.into_any());
    }
    let [rows, given, source, names, log] = fields(py, &cls, s, false)?;
    let args = (cls, "rows", ROWS_FORMAT, rows, given, source, names, log);
    reduced(spool, args.into_pyobject(py)?.into_any())
}

/// The restorer and its arguments, and what every view of the spool
/// keeps (its backend, none included, and its inventory's slots), which
/// restoring puts back.
fn reduced<'py>(
    spool: &Bound<'py, PyAny>,
    args: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = spool.py();
    let kept = PyDict::new(py);
    for name in super::KEPT {
        kept.set_item(name, spool.getattr(name)?)?;
    }
    PyTuple::new(py, [restorer(py)?, args, kept.into_any()])
}

/// The refusal of a pickle that holds no spool.
fn malformed() -> PyErr {
    pyo3::exceptions::PyValueError::new_err("These bytes hold no pickled spool.")
}

/// A relation from pickled bytes.
fn relation(bytes: &Bound<'_, PyAny>) -> PyResult<dasrust_core::relation::Relation> {
    let bytes = bytes.cast::<PyBytes>()?;
    codec::decode(bytes.as_bytes()).map_err(|_| malformed())
}

/// Whether what each row names by its id less one is something its source
/// holds.
fn named(rel: &dasrust_core::relation::Relation, holds: impl Fn(usize) -> bool) -> bool {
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
    if kind == "opened" {
        return reopened(cls, &args.get_item(0)?.cast_into::<PyTuple>()?);
    }
    if args.get_item(0)?.extract::<u32>().ok() != Some(ROWS_FORMAT) {
        let msg =
            "This spool was pickled by another version of dasrust; pickle it again with this one.";
        return Err(pyo3::exceptions::PyValueError::new_err(msg));
    }
    let state = restored(cls, &args.get_slice(1, args.len()))?;
    let out = python!(py, "builtins", "object")?.call_method1("__new__", (cls,))?;
    out.setattr(pyo3::intern!(py, "_state"), Bound::new(py, state)?)?;
    Ok(out)
}

/// A state restored from its rows, its selections and what loads them.
fn restored<'py>(cls: &Bound<'py, PyAny>, args: &Bound<'py, PyTuple>) -> PyResult<State> {
    let py = cls.py();
    let rel = relation(&args.get_item(0)?)?;
    let residuals = residuals_of(py, &args.get_item(1)?.cast_into::<PyTuple>()?)?;
    let given = args.get_item(2)?;
    let meta = meta_of(args.get_item(3)?.extract()?);
    let log = args.get_item(4)?.cast_into::<PyBytes>()?;
    let log = selections::decode(log.as_bytes()).map_err(|_| malformed())?;
    let tag: String = given.get_item(0)?.extract()?;
    let (mut resolver, mut snap) = (None, None);
    let source = match tag.as_str() {
        "directory" => {
            let opened = reopened(cls, &given.get_item(1)?.cast_into::<PyTuple>()?)?;
            let s = state(&opened)?;
            // its resolver too, which holds a remote path's storage options
            resolver = Some(s.get().resolver.clone());
            s.get().source.clone_ref(py)
        }
        "detached" => {
            let opened = given.get_item(1)?.cast_into::<PyTuple>()?;
            snap = Some(opened.get_item(2)?);
            detached(py, &opened, given.get_item(2)?.extract()?)?
        }
        "live" => {
            let held = given.get_item(1)?.cast_into::<PyDict>()?;
            let mut patches = super::memory::Patches::default();
            for (k, v) in held.iter() {
                patches.insert(k.extract::<String>()?.into(), v.unbind());
            }
            Source::Live(super::Held::new(py, Live::held(patches))?)
        }
        "plan" => restore_plan(cls, &given, &rel)?,
        _ => {
            let mut parts = vec![];
            for item in given.get_item(1)?.try_iter()? {
                let item = item?;
                let s = restored(cls, &item.get_item(0)?.cast_into::<PyTuple>()?)?;
                let rows = Arc::new(relation(&item.get_item(1)?)?);
                parts.push((Bound::new(py, s)?.unbind(), rows));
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
            Source::Union(super::Held::new(
                py,
                Union {
                    parts,
                    origins,
                    // the snap a restated spool's rows load under
                    snap: given.get_item(3)?.extract()?,
                    restated: given.get_item(4)?.extract()?,
                    decodes: given.get_item(5)?.cast_into::<PyDict>()?.unbind(),
                    presented: given.get_item(6)?.extract()?,
                },
            )?)
        }
    };
    // the rows are what they were: a membership, which a root never is
    let ids: Vec<i64> = rel.rows.patch_row.values().to_vec();
    let view = View::new(
        Arc::new(Memory::of(rel).knowing(meta)),
        Spec {
            log,
            ids: Some(Arc::new(ids)),
            ..Spec::default()
        },
    );
    let mut state = State::new(view, source, residuals);
    if tag == "plan" {
        let pending = super::fill::Pending::of(&given.get_item(5)?)?;
        state.pending = pending.map(|p| super::Held::new(py, p)).transpose()?;
    }
    if let Some(r) = resolver {
        state.resolver = r;
    }
    if let (Some(snap), Source::Directory(dir)) = (snap, &state.source) {
        state.hold_resolver(py, dir, &snap, None)?;
    }
    Ok(state)
}

/// A directory whose rows a pickle carries, as `opened_as` describes it:
/// its files read under the snap and `max_shift` it was opened with, and
/// no index opened, so one gone or garbled since takes nothing away.
fn detached(py: Python<'_>, given: &Bound<'_, PyTuple>, riders: bool) -> PyResult<Source> {
    let read_only = given.get_item(4)?.extract()?;
    let root: std::path::PathBuf = given.get_item(0)?.extract()?;
    let snap = super::directory::snap_text(&given.get_item(2)?)?;
    let fresh = Fresh {
        snap: &snap,
        max_shift: given.get_item(5)?.extract()?,
    };
    let dir = Directory::detached(&root, &fresh, riders, read_only).raised(py)?;
    Ok(Source::Directory(Arc::new(dir)))
}

/// A plan's source from its pickle, each of the rows one of its outputs.
fn restore_plan<'py>(
    cls: &Bound<'py, PyAny>,
    given: &Bound<'py, PyAny>,
    rel: &dasrust_core::relation::Relation,
) -> PyResult<Source> {
    let bytes = given.get_item(2)?;
    let plan =
        assemble::Planned::decode(bytes.cast::<PyBytes>()?.as_bytes()).map_err(|_| malformed())?;
    if !named(rel, |k| k < plan.members.len()) {
        return Err(malformed());
    }
    let py = cls.py();
    Ok(Source::Plan(super::Held::new(
        py,
        Planned {
            plan,
            parent: Bound::new(cls.py(), restored(cls, &given.get_item(1)?.cast_into()?)?)?
                .unbind(),
            merge: merge_of(&given.get_item(3)?.cast_into::<PyDict>()?)?,
            outer: residuals_of(py, &given.get_item(4)?.cast_into::<PyTuple>()?)?,
            windows: given.get_item(6)?.extract()?,
            stamps: given.get_item(7)?.extract()?,
            held: Default::default(),
        },
    )?))
}
