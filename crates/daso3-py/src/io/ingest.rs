//! An index update's records: each unit a native kernel reads made into
//! its records natively (coordinates from the engine's own definitions, no
//! summary objects), every other unit scanned by dascore and made into
//! records by its `summaries_to_records`; then each source's path made
//! relative to the root and its hive attrs applied, as
//! `summaries_to_records` applies them, over all of them at once.

use std::collections::HashMap;
use std::path::Path;

use daso3_core::index::host::Scan;
use daso3_core::index::records::{
    Attr, Coord, Def, Patch, Run, Source as Record, Value as AttrValue,
};
use daso3_core::manager::Coord as Held;
use daso3_core::relation::Family;
use daso3_core::relation::defs::{Bound as End, Def as Defined};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use super::format::{Detected, detect, local_file, open};
use super::{kernel_io, meta};
use crate::manager::Manager;
use crate::spool::host::record;

/// The records of some units, in unit order, their paths relative to `root`.
pub fn records<'py>(
    py: Python<'py>,
    root: &Path,
    units: &[Scan],
    scan: &dyn Fn(&Bound<'py, PyList>) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<Record>> {
    let limit = crate::py::max_index_runs(py)?;
    let mut native: Vec<Option<Record>> = vec![];
    let mut others = vec![];
    let hint = PyDict::new(py);
    let enabled = super::switch::enabled(py)?;
    for unit in units {
        // a unit the engine cannot settle is dascore's to scan and report
        let made = if enabled {
            match native_unit(py, unit, &hint, limit) {
                Ok(made) => made,
                Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        if made.is_none() {
            others.push(unit);
        }
        native.push(made);
    }
    let text = python!(py, "builtins", "str")?;
    let mut scanned: HashMap<String, Record> = HashMap::new();
    if !others.is_empty() {
        let paths = PyList::new(py, others.iter().map(|u| u.abs.as_os_str()))?;
        let summaries = scan(&paths)?;
        let (mtimes, sizes) = (PyDict::new(py), PyDict::new(py));
        for (unit, path) in others.iter().zip(paths.iter()) {
            let key = text.call1((path,))?;
            mtimes.set_item(&key, unit.mtime_ns)?;
            sizes.set_item(&key, unit.size_bytes)?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("mtimes_ns", mtimes)?;
        kwargs.set_item("sizes_bytes", sizes)?;
        let found = python!(py, "dascore.io.index.ingest", "summaries_to_records")?
            .call((summaries,), Some(&kwargs))?;
        for r in found.try_iter()? {
            let r = record(&r?)?;
            scanned.insert(r.path.clone(), r);
        }
    }
    let mut out = vec![];
    for (unit, made) in units.iter().zip(native) {
        let found = made.or_else(|| scanned.remove(&posix(&unit.abs)));
        out.extend(found);
    }
    relative(py, root, &mut out)?;
    Ok(out)
}

fn posix(path: &Path) -> String {
    path.to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/")
}

/// A unit's record made natively, or None where it is dascore's to scan.
fn native_unit(
    py: Python<'_>,
    unit: &Scan,
    hint: &Bound<'_, PyDict>,
    limit: usize,
) -> PyResult<Option<Record>> {
    let path = unit.abs.as_os_str().into_pyobject(py)?;
    let Some(local) = local_file(&path)? else {
        return Ok(None);
    };
    let Some(file) = open(py, &local) else {
        return Ok(None);
    };
    let none = py.None().into_bound(py);
    let Detected::Format(format, version) = detect(py, &file, &local, &none, &none, hint)? else {
        return Ok(None);
    };
    let manager = python!(py, "dascore.io.core", "FiberIO")?.getattr("manager")?;
    let kw = PyDict::new(py);
    kw.set_item("format", &format)?;
    kw.set_item("version", &version)?;
    let io = manager.call_method("get_fiberio", (), Some(&kw))?;
    if !io.getattr("fallback")?.is_truthy()? {
        hint.set_item(io.getattr("input_type")?, &io)?;
    }
    if !kernel_io(&io)? {
        return Ok(None);
    }
    let shown = posix(&unit.abs);
    let Some(patches) = patches(py, path.as_any(), &file, &io, limit, &shown)? else {
        return Ok(None);
    };
    Ok(Some(Record {
        path: shown,
        format: io.getattr("name")?.extract()?,
        version: io.getattr("version")?.extract()?,
        mtime_ns: Some(unit.mtime_ns),
        size_bytes: Some(unit.size_bytes),
        path_attrs: None,
        patches,
    }))
}

/// The record of one file a kernel reads, as `dc.scan` with its format and
/// version given and `summaries_to_records` make it, or None where it is
/// dascore's to scan; its stat is the caller's to set.
pub fn file_record(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    local: &Path,
    format: &str,
    version: &str,
) -> PyResult<Option<Record>> {
    if !super::switch::enabled(py)? {
        return Ok(None);
    }
    let manager = python!(py, "dascore.io.core", "FiberIO")?.getattr("manager")?;
    let kw = PyDict::new(py);
    kw.set_item("format", format)?;
    kw.set_item("version", version)?;
    let io = manager.call_method("get_fiberio", (), Some(&kw))?;
    if !kernel_io(&io)? {
        return Ok(None);
    }
    let Some(file) = open(py, local) else {
        return Ok(None);
    };
    let reload = python!(py, "dascore.io.core", "_get_reloadable_source_path")?.call1((path,))?;
    let shown: String = python!(py, "builtins", "str")?
        .call1((reload,))?
        .extract()?;
    let limit = crate::py::max_index_runs(py)?;
    let Some(patches) = patches(py, path, &file, &io, limit, &shown)? else {
        return Ok(None);
    };
    Ok(Some(Record {
        path: shown.replace(std::path::MAIN_SEPARATOR, "/"),
        format: io.getattr("name")?.extract()?,
        version: io.getattr("version")?.extract()?,
        mtime_ns: None,
        size_bytes: None,
        path_attrs: None,
        patches,
    }))
}

/// The patch records of a file a kernel reads, its patches stamped as a
/// scan stamps them; None where the kernel declines it or it holds none.
fn patches(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    file: &std::sync::Arc<daso3_core::io::h5::File>,
    io: &Bound<'_, PyAny>,
    limit: usize,
    shown: &str,
) -> PyResult<Option<Vec<Patch>>> {
    let none = py.None().into_bound(py);
    let core = py.import("dascore.io.core")?;
    let identity = core.getattr("source_identity")?.call1((path,))?;
    let snap = core.getattr("_resolve_snap")?.call1((io, &none))?;
    let Some(members) = meta::metadata(py, io, file, None, &snap)? else {
        return Ok(None);
    };
    core.getattr("_check_snap_names")?
        .call1((PyList::new(py, &members)?, &snap, io))?;
    let kw = PyDict::new(py);
    kw.set_item("describe", true)?;
    kw.set_item("snap", &none)?;
    kw.set_item(
        "default_snap",
        core.getattr("_default_snap")?.call1((io.get_type(),))?,
    )?;
    kw.set_item("identity", identity)?;
    let stamped = core.getattr("_stamp_source_ids")?.call(
        (
            PyList::new(py, members)?,
            io.getattr("name")?,
            io.getattr("version")?,
            path,
        ),
        Some(&kw),
    )?;
    let stamped: Vec<Bound<'_, PyAny>> = stamped.try_iter()?.collect::<PyResult<_>>()?;
    let count = stamped.len();
    let mut patches = vec![];
    for (num, patch) in stamped.iter().enumerate() {
        let mut made = patch_record(py, patch, limit, shown)?;
        if count == 1 && !made.key.is_empty() && !made.key.starts_with('/') {
            made.key = String::new();
        } else if made.key.is_empty() && count > 1 {
            made.key = num.to_string();
        }
        patches.push(made);
    }
    Ok((!patches.is_empty()).then_some(patches))
}

/// One patch's record (`patch_record`), from its metadata.
fn patch_record(
    py: Python<'_>,
    patch: &Bound<'_, PyAny>,
    limit: usize,
    path: &str,
) -> PyResult<Patch> {
    let source = patch.getattr("_source")?;
    let key = python!(py, "dascore.core.summary", "normalize_source_patch_key")?
        .call1((source.getattr("key")?,))?
        .extract()?;
    let dims: Vec<String> = patch.getattr("dims")?.extract()?;
    let shape: Vec<i64> = patch.getattr("shape")?.extract()?;
    let dtype: String = python!(py, "builtins", "str")?
        .call1((patch.getattr("dtype")?,))?
        .extract()?;
    let manager = patch.getattr("coords")?;
    let manager = manager.cast::<Manager>()?;
    let mut coords = vec![];
    for entry in &manager.get().inner.entries {
        let def = match &entry.coord {
            Held::Numeric(c) => {
                Defined::of_numeric(c, limit).map_err(|e| crate::errors::to_py(py, e, None))?
            }
            Held::Text(t) => Defined::of_text(t, &t.store.descr()),
        };
        if def.run_count.unwrap_or(0) > 1 && def.runs.is_empty() {
            unstored(py, path, &entry.name, def.run_count.unwrap_or(0), limit)?;
        }
        coords.push(Coord {
            name: entry.name.clone(),
            dims: entry.dims.join(","),
            dtype: def.dtype.as_deref().unwrap_or("").to_string(),
            def: def_record(&def),
        });
    }
    let (attrs, complete, dtypes, defaults) = typed_attrs(py, patch)?;
    Ok(Patch {
        key,
        dims: dims.join(","),
        dtype,
        data_size: Some(shape.iter().product()),
        attrs,
        coords,
        attrs_complete: complete,
        attr_dtypes: dtypes,
        attr_defaults: defaults,
        data_offsets: None,
        data_chunk_rows: None,
    })
}

/// dascore's warning for a coordinate stored without its runs.
fn unstored(py: Python<'_>, path: &str, name: &str, count: i64, limit: usize) -> PyResult<()> {
    let msg = format!(
        "{path}: coordinate '{name}' holds {count} runs, more than \
         dascore.config.max_index_runs ({limit}). The index stores its envelope, so \
         reports and plans read the coordinate from the file each time they need its \
         runs. Raise max_index_runs (dc.set_config) or split the file at its holes \
         (Patch.split_gaps) to index every run."
    );
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 3)
}

/// A definition as the index records it.
fn def_record(d: &Defined) -> Def {
    let int = |b: &Option<End>| match b {
        Some(End::Ticks(t)) => Some(*t),
        _ => None,
    };
    let float = |b: &Option<End>| match b {
        Some(End::Num(x)) => Some(*x),
        _ => None,
    };
    let text = |b: &Option<End>| match b {
        Some(End::Str(s)) => Some(s.to_string()),
        _ => None,
    };
    let (kind, relative) = match d.family {
        Family::Time => ("time", Some(false)),
        Family::Dur => ("time", Some(true)),
        Family::Num => ("num", None),
        Family::Str => ("str", None),
    };
    let (n, den, o) = match d.terms {
        Some((n, den, o)) => (Some(n), Some(den), Some(o)),
        None => (None, None, None),
    };
    Def {
        key: d.key.to_string(),
        value_kind: kind.into(),
        dtype: d.dtype.as_deref().unwrap_or("").to_string(),
        length: d.len,
        units: d.units.as_deref().map(str::to_string),
        is_exact: d.exact,
        min_float: float(&d.min),
        max_float: float(&d.max),
        step_float: float(&d.step),
        min_int: int(&d.min),
        max_int: int(&d.max),
        step_int: int(&d.step),
        min_str: text(&d.min),
        max_str: text(&d.max),
        is_relative: relative,
        step_numerator: n,
        step_denominator: den,
        origin_offset: o,
        run_count: d.run_count,
        runs: d
            .runs
            .iter()
            .map(|r| Run {
                count: r.count,
                min_float: float(&r.min),
                max_float: float(&r.max),
                step_float: float(&r.step),
                min_int: int(&r.min),
                max_int: int(&r.max),
                step_int: int(&r.step),
            })
            .collect(),
    }
}

/// A patch's typed attrs, whether they are all it holds, and their dtypes
/// and defaults as JSON.
type Typed = (Vec<Attr>, bool, Option<String>, Option<String>);

/// A patch's typed attrs, as dascore's `_extract_attrs` types them.
fn typed_attrs(py: Python<'_>, patch: &Bound<'_, PyAny>) -> PyResult<Typed> {
    let out = python!(py, "dascore.io.index.ingest", "_extract_attrs")?.call1((patch,))?;
    let typed = out.get_item(0)?;
    let mut attrs = vec![];
    for (name, value) in typed.cast::<PyDict>()?.iter() {
        attrs.push(attr(name.extract()?, &value)?);
    }
    Ok((
        attrs,
        out.get_item(1)?.is_truthy()?,
        out.get_item(2)?.extract()?,
        out.get_item(3)?.extract()?,
    ))
}

/// A dascore `TypedValue` as the engine's attr.
fn attr(name: String, typed: &Bound<'_, PyAny>) -> PyResult<Attr> {
    let kind: String = typed.getattr("kind")?.extract()?;
    let kind = daso3_core::relation::Kind::parse(&kind)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("an attr kind: {kind}")))?;
    let v = typed.getattr("value")?;
    let value = match kind {
        daso3_core::relation::Kind::Num => AttrValue::Num(v.extract()?),
        daso3_core::relation::Kind::Str => AttrValue::Str(v.extract()?),
        daso3_core::relation::Kind::Bool => AttrValue::Bool(v.is_truthy()?),
        daso3_core::relation::Kind::Time | daso3_core::relation::Kind::Dur => {
            AttrValue::Ticks(v.extract()?)
        }
    };
    let units = typed.getattr("units")?;
    Ok(Attr {
        name,
        kind,
        value,
        units: if units.is_none() {
            None
        } else {
            Some(units.extract()?)
        },
    })
}

/// A record's attr as dascore's `TypedValue`.
fn typed_value<'py>(py: Python<'py>, a: &Attr) -> PyResult<Bound<'py, PyAny>> {
    let value = match &a.value {
        AttrValue::Num(x) => x.into_pyobject(py)?.into_any(),
        AttrValue::Str(s) => s.into_pyobject(py)?.into_any(),
        AttrValue::Bool(b) => pyo3::types::PyBool::new(py, *b).to_owned().into_any(),
        AttrValue::Ticks(t) => t.into_pyobject(py)?.into_any(),
    };
    python!(py, "dascore.io.index.ingest", "TypedValue")?.call1((
        a.kind.name(),
        value,
        a.units.as_deref(),
    ))
}

/// Each source's path relative to the root, its hive attrs over the
/// files', and dascore's one warning for those that override what a file
/// states (`summaries_to_records` with `relative_to`).
fn relative(py: Python<'_>, root: &Path, records: &mut [Record]) -> PyResult<()> {
    let prefix = posix(root).trim_end_matches('/').to_string();
    let hive = python!(py, "dascore.io.index.ingest", "hive_path_attrs")?;
    let differs = python!(py, "dascore.io.index.ingest", "_states_something_else")?;
    let mut overridden: Vec<(String, String)> = vec![];
    for record in records.iter_mut() {
        let path = record.path.clone();
        let inside = path == prefix || path.starts_with(&format!("{prefix}/"));
        if !inside {
            continue;
        }
        let rest = path[prefix.len()..].trim_start_matches('/');
        let store = if rest.is_empty() { "." } else { rest }.to_string();
        let found = hive.call1((&store,))?;
        let pairs: Vec<(String, String)> = found
            .cast::<PyDict>()?
            .iter()
            .map(|(k, v)| Ok((k.extract()?, v.extract()?)))
            .collect::<PyResult<_>>()?;
        record.path = store.clone();
        if pairs.is_empty() {
            record.path_attrs = None;
            continue;
        }
        for patch in &mut record.patches {
            for (name, value) in &pairs {
                if let Some(existing) = patch.attrs.iter().find(|a| a.name == *name) {
                    let stated = differs.call1((typed_value(py, existing)?, value))?;
                    if stated.is_truthy()? && !overridden.iter().any(|(n, _)| n == name) {
                        overridden.push((name.clone(), store.clone()));
                    }
                }
                let hived = Attr {
                    name: name.clone(),
                    kind: daso3_core::relation::Kind::Str,
                    value: AttrValue::Str(value.clone()),
                    units: None,
                };
                match patch.attrs.iter().position(|a| a.name == *name) {
                    Some(i) => patch.attrs[i] = hived,
                    None => patch.attrs.push(hived),
                }
            }
        }
        record.path_attrs = Some(pairs);
    }
    if overridden.is_empty() {
        return Ok(());
    }
    overridden.sort();
    let shown: Vec<String> = overridden
        .iter()
        .map(|(k, v)| {
            let (k, v) = (PyString::new(py, k).repr()?, PyString::new(py, v).repr()?);
            Ok(format!("{k} (e.g. {v})"))
        })
        .collect::<PyResult<_>>()?;
    let msg = format!(
        "Hive-style path segments override attrs the files themselves state: {}. \
         The path wins, which is how a directory rename corrects metadata; check the \
         layout if that was not intended.",
        shown.join(", ")
    );
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 2)
}
