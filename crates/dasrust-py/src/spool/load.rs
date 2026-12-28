//! A row into a patch: a live row is the patch the registry holds, a file
//! row is read natively where a kernel reads it, else through dascore's
//! reader, its metadata only, and becomes a dasrust patch whose data are read
//! when asked for. The view's selections are applied to the patch after,
//! as dascore applies them.

use arrow_array::Array;
use dasrust_core::catalog::made::last_time;
use dasrust_core::catalog::names::IDS;
use dasrust_core::catalog::replay::hints::{self, Hint};
use dasrust_core::index::base::Directory;
use dasrust_core::index::hive;
use dasrust_core::io::kernels;
use dasrust_core::lazy::source::grows;
use dasrust_core::relation::{Relation, Resolver, text_at};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{IntoPyDict, PyDict, PyList, PyTuple};

use super::{Source, State, made};
use crate::errors::dascore;
use crate::py::{none, within};

/// Whether an error is dascore's `MissingPatchError`.
pub fn missing(py: Python<'_>, e: &PyErr) -> PyResult<bool> {
    let class = python!(py, "dascore.exceptions", "MissingPatchError")?;
    e.value(py).is_instance(class)
}

/// The patch of row `i` a spool presents. A plan's rows have their
/// sample ranges restated as values, as a file's are, since dascore's
/// catalog of a plan finds no plans in its resolver (`_samples_as_values`).
pub fn presented<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if !matches!(s.source, Source::Plan(_)) || s.given.is_empty() {
        return patch(py, s, rel, i);
    }
    let (trim, exact_residuals) = hints(py, s, rel, i)?;
    exact(py, source(py, s, rel, i, Some(&trim))?, &exact_residuals)
}

/// The patch of row `i`, the spool's selections applied as dascore's
/// plans apply them to a member.
pub fn patch<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
) -> PyResult<Bound<'py, PyAny>> {
    // a file is read with what the selections tell of its row
    let file = rel.rows.resolver.value(i) == Resolver::File as u8;
    if !file || s.given.is_empty() {
        let patch = source(py, s, rel, i, None)?;
        return exact(py, patch, s.residuals_py(py)?.as_any());
    }
    let (trim, exact_residuals) = hints(py, s, rel, i)?;
    exact(py, source(py, s, rel, i, Some(&trim))?, &exact_residuals)
}

/// The patch of row `i` as its source holds it, none of the spool's own
/// selections applied; a file is read with `hints`, as a plan's members
/// read under a collapse (`PlanResolver._load_member`).
pub fn source<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
    hints: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    match &s.source {
        Source::Union(u) => {
            let row = rel.rows.patch_row.value(i);
            let origin = u.origins[(row - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            let part = part.get();
            // a part with selections is a plan of its rows, which selects
            // from them whole; any other is its sources' rows, trimmed only
            // once a snap has moved them
            let whole = u.snap.is_some() || !part.given.is_empty();
            let patch = source(py, part, rows, origin.row, hints.filter(|_| !whole))?;
            let patch = exact(py, patch, part.residuals_py(py)?.as_any())?;
            match &u.snap {
                Some(snap) => {
                    let snap = snap.bind(py);
                    let Some(names) = super::snap::names(snap, &patch.getattr("dims")?)? else {
                        return Ok(patch);
                    };
                    let kwargs = snap.get_item(1)?.cast_into::<PyDict>()?;
                    patch.call_method("snap_coords", names, Some(&kwargs))
                }
                None => Ok(patch),
            }
        }
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            let d = &rel.rows.dtype;
            let dtype = d.is_valid(i).then(|| d.value(i));
            let patch = super::chunk::load_output(py, planned, output, dtype, hints)?;
            let patch = as_planned(patch)?;
            // a cut's outputs, and a plan's over them, state what their rows do
            let stamped = planned.stamped(py);
            if stamped.is_empty() {
                return Ok(patch);
            }
            // as the plan's own row of the output states them
            let (outputs, at) = s.output_row(py, output)?;
            let attrs = PyDict::new(py);
            for name in &stamped {
                attrs.set_item(name, stated(py, outputs, name, at)?)?;
            }
            patch.call_method("update_attrs", (), Some(&attrs))
        }
        Source::Live(live) => {
            let path = rel.rows.source_path.value(i);
            match live.patches.get(path) {
                Some(patch) => Ok(patch.bind(py).clone()),
                None => {
                    let msg = format!(
                        "The in-memory patch for {path} is not available in this session (e.g. \
                         the row came from a reopened index). In-memory patches only persist by \
                         writing them to files."
                    );
                    Err(dascore(py, "MissingPatchError", msg))
                }
            }
        }
        Source::Directory(dir) => {
            let none = PyDict::new(py);
            read(py, s, dir, rel, i, hints.unwrap_or(&none))
        }
    }
}

/// A plan's output, whose source says that a plan made it: its file's name
/// is not its own (`PlanResolver.resolve`).
fn as_planned(patch: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyAny>> {
    let py = patch.py();
    let source = patch.getattr("_source")?;
    if source.is_none() || source.getattr("planned")?.is_truthy()? {
        return Ok(patch);
    }
    let marked = [("planned", true)].into_py_dict(py)?;
    let source = python!(py, "dataclasses", "replace")?.call((source,), Some(&marked))?;
    let kwargs = [("source", source)].into_py_dict(py)?;
    patch.call_method("update", (), Some(&kwargs))
}

/// The value of a stamped attr row `i` states: a cut's number as an
/// integer, text as given (blank text empty), None where blank.
fn stated<'py>(
    py: Python<'py>,
    rel: &Relation,
    name: &str,
    i: usize,
) -> PyResult<Bound<'py, PyAny>> {
    use dasrust_core::relation::AttrValues;
    let whole = dasrust_core::plan::cut::STAMPS.contains(&name);
    for a in rel.attrs_named(name) {
        match &a.values {
            AttrValues::Num(v) if v.is_valid(i) && !v.value(i).is_nan() => {
                let x = v.value(i);
                return match whole {
                    true => Ok((x as i64).into_pyobject(py)?.into_any()),
                    false => Ok(x.into_pyobject(py)?.into_any()),
                };
            }
            AttrValues::Bool(v) if v.is_valid(i) => {
                return Ok(pyo3::types::PyBool::new(py, v.value(i))
                    .to_owned()
                    .into_any());
            }
            AttrValues::Str(v) if v.is_valid(i) => {
                return Ok(pyo3::types::PyString::new(py, v.value(i)).into_any());
            }
            _ => {}
        }
    }
    Ok(match name {
        "feature_id" => pyo3::types::PyString::new(py, "").into_any(),
        _ => none(py),
    })
}

/// Whether the kernel of row `i`'s format gives patches keys of its own, by
/// which a foreign backend finds none in dascore's reader.
fn own_keys(rel: &Relation, i: usize) -> bool {
    let (format, version) = (&rel.rows.source_format, &rel.rows.source_version);
    format.is_valid(i)
        && version.is_valid(i)
        && kernels::own_keys(format.value(i), version.value(i))
}

/// Whether dascore scanned row `i`, of a format whose kernel has keys of its
/// own, as for a client or under a stated snap: only its reader finds the key.
fn dascores(rel: &Relation, i: usize) -> bool {
    let of = (&rel.rows.source_format, &rel.rows.source_patch_key);
    own_keys(rel, i) && !grows(text_at(of.0, i), text_at(of.1, i))
}

/// A file row read with read hints: natively where a kernel reads it and
/// the backend reads none its own way, or could not, else through dascore's
/// resolver, lazily where the reader leaves one stored window, the engine
/// reading the formats its kernels read; the patch as dasrust's.
fn read<'py>(
    py: Python<'py>,
    s: &State,
    dir: &Directory,
    rel: &Relation,
    i: usize,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    // a reader takes a hint of an id's name for the attr, so a coordinate
    // named so is read whole
    let trim = &trim.copy()?;
    for id in IDS {
        if trim.contains(id)? {
            trim.del_item(id)?;
        }
    }
    let own = super::backend::reads_its_own_way(py)?;
    if !dascores(rel, i)
        && (!own || own_keys(rel, i))
        && let Some(patch) = native(py, s, dir, rel, i, trim)?
    {
        let Some(last) = last_time(rel, i) else {
            return Ok(patch);
        };
        let last = python!(py, "numpy", "datetime64")?.call1((last, "ns"))?;
        let kwargs = [("time", (py.None(), last))].into_py_dict(py)?;
        return patch.call_method("select", (), Some(&kwargs));
    }
    let row = row_dict(py, rel, i)?;
    let resolver = s.resolver(py, dir)?;
    let resolve = || {
        let resolve = || resolver.call_method("resolve", (&row,), Some(trim));
        match dascores(rel, i) {
            true => resolve(),
            false => crate::io::provider::natively(py, resolve),
        }
    };
    // a remote file reads now, as dascore's spool of no backend reads it: a
    // lazy source names its path as text, without the path's storage options
    let remote = dir
        .file
        .as_ref()
        .is_some_and(|f| f.0.to_string_lossy().contains("://"));
    // a backend which makes its arrays its own way is handed each stored
    // window by dascore's reader, as dascore's spool hands it
    let read_patch = match remote || own {
        true => resolve()?,
        false => {
            let context = python!(py, "dascore.extensions", "reading_onto")?.call1((late(py)?,))?;
            within(&context, |_| resolve())?
        }
    };
    crate::patch::from_dascore(&read_patch)
}

/// dascore's NumPy backend, its reads handing each stored window to the
/// engine's lazy array, with no dascore recipe made of it
/// (`ArrayBackend.from_source`); what is not one window is read now, as
/// dascore's spool of no backend reads it. Not registered, so no patch
/// states it.
fn late(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static LATE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    LATE.get_or_try_init(py, || {
        let ns = PyDict::new(py);
        ns.set_item("__module__", "dasrust.core.spool")?;
        let lazy = wrap_pyfunction!(read_late, py)?;
        let from_source = python!(py, "builtins", "staticmethod")?.call1((lazy,))?;
        ns.set_item("from_source", from_source)?;
        let base = python!(py, "dascore.extensions", "NumpyBackend")?;
        let class =
            python!(py, "builtins", "type")?.call1(("LateReads", PyTuple::new(py, [base])?, ns))?;
        Ok(class.call0()?.unbind())
    })
    .map(|x| x.bind(py))
}

/// The engine's lazy array of a stored window, which dascore's spool of no
/// backend holds read.
#[pyfunction]
fn read_late(source: &Bound<'_, PyAny>) -> PyResult<crate::lazy::LazyArray> {
    crate::lazy::LazyArray::of_data(source, true)
}

/// How a kernel reads a directory's row natively (`FileResolver.resolve`):
/// its file, the recorded reader and key, and the directory's `max_shift`.
struct Native<'a> {
    path: std::path::PathBuf,
    shown: String,
    reader: (&'a str, &'a str),
    key: &'a str,
    max_shift: f64,
}

/// Row `i` as a native read takes it; None where it is dascore's to read: a
/// remote or unnamed source, a decode, native reads off.
fn native_of<'a>(
    py: Python<'_>,
    dir: &Directory,
    rel: &'a Relation,
    i: usize,
) -> PyResult<Option<Native<'a>>> {
    let r = &rel.rows;
    fn text(a: &arrow_array::StringArray, i: usize) -> Option<&str> {
        a.is_valid(i).then(|| a.value(i))
    }
    let (Some(stored), Some(format), Some(version)) = (
        text(&r.source_path, i),
        text(&r.source_format, i),
        text(&r.source_version, i),
    ) else {
        return Ok(None);
    };
    let plain = !format.is_empty() && !version.is_empty() && !stored.contains("://");
    if !plain || dir.decode.0 != "null" || !crate::io::switch::enabled(py)? {
        return Ok(None);
    }
    let path = dir.file_path(stored);
    Ok(Some(Native {
        shown: path.to_string_lossy().into_owned(),
        path,
        reader: (format, version),
        key: text(&r.source_patch_key, i).unwrap_or(""),
        max_shift: dir.decode.1,
    }))
}

/// Row `i` of a directory as its run knows it, where a native read of it
/// may be made from its row.
pub(super) fn made_row<'a>(
    py: Python<'_>,
    dir: &Directory,
    rel: &'a Relation,
    i: usize,
) -> PyResult<Option<made::Row<'a>>> {
    match native_of(py, dir, rel, i)? {
        Some(n) => Ok(made::Row::of(rel, i, (n.path, n.shown), n.max_shift)),
        None => Ok(None),
    }
}

/// A file row's patch read natively, as `FileResolver.resolve` reads it
/// (the recorded format, version and key, the directory's decode, the
/// trims; a positional key reads its whole source), where a kernel reads
/// the file, made from the row where its run states the rest; None where
/// it is dascore's to read.
fn native<'py>(
    py: Python<'py>,
    s: &State,
    dir: &Directory,
    rel: &Relation,
    i: usize,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(n) = native_of(py, dir, rel, i)? else {
        return Ok(None);
    };
    let positional = !n.key.is_empty() && n.key.chars().all(|c| c.is_ascii_digit());
    let whole = PyDict::new(py);
    let trim = if positional { &whole } else { trim };
    let (path, shown) = (n.path.clone(), n.shown.clone());
    let side = rel.side.get(rel.rows.patch_row.value(i));
    let hived = side.path_attrs.as_deref().filter(|a| !a.is_empty());
    let row = made::Row::of(rel, i, (n.path, n.shown), n.max_shift);
    let made = match &row {
        Some(row) => made::patch(py, &s.runs, row, trim)?,
        None => None,
    };
    let patch = match made {
        Some(patch) => patch,
        None => {
            let read = (path.as_path(), shown.as_str());
            let read =
                crate::io::row::patch(py, read, n.reader, (n.key, trim, hived), n.max_shift)?;
            let Some((patch, found)) = read else {
                return Ok(None);
            };
            if let Some(row) = &row {
                made::learn(py, &s.runs, row, (&patch, &found), trim)?;
            }
            patch
        }
    };
    // hive path attrs override what the file recorded; the read named its
    // array for them, as the row does
    let Some(attrs) = hived else {
        return Ok(Some(patch));
    };
    let stated = python!(py, "json", "loads")?.call1((attrs,))?;
    let stated = stated.cast::<PyDict>()?;
    let update = || patch.call_method("update_attrs", (), Some(stated));
    if crate::py::ids_enabled(py)? {
        let context = python!(py, "dascore.extensions", "operation_context")?.call0()?;
        return within(&context, |_| update()).map(Some);
    }
    // with ids off, the update drops those the file states
    let data_id: String = patch.getattr("attrs")?.getattr("data_id")?.extract()?;
    stated.set_item("data_id", hive::data_id(&data_id, Some(attrs)))?;
    update().map(Some)
}

/// The view's selections applied to a loaded patch, as dascore applies them.
pub fn exact<'py>(
    py: Python<'py>,
    patch: Bound<'py, PyAny>,
    residuals: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if residuals.len()? == 0 {
        return Ok(patch);
    }
    python!(py, "dasrust._borrowed", "apply_exact_residuals")?.call1((patch, residuals))
}

/// The reader hints and the exact selections of a row, as dascore's
/// `PatchCatalog.resolve_row` derives them: the engine's hints, with each
/// sample range it restates widened by half a step for the reader and
/// selected exactly by its first and last labels.
fn hints<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyAny>)> {
    // the selections as the residuals state them, which an unpickled view
    // keeps without its log
    let residuals = s.residuals_py(py)?;
    let log = s.given.log();
    let envelopes = s.engine(py, |v| v.tells_envelopes(log))?;
    let found = hints::hints(log, rel, i, envelopes);
    // each restated range's first and last labels, and half a step
    let picked = |coord: &std::sync::Arc<dasrust_core::coords::numeric::NumericCoord>| {
        let coord = Bound::new(py, crate::coord::Coord::new(coord.clone()))?;
        let half = python!(py, "builtins", "abs")?
            .call1((coord.getattr("step")?,))?
            .div(2)?;
        let (lo, hi) = (coord.call_method0("min")?, coord.call_method0("max")?);
        PyResult::Ok((lo, hi, half))
    };
    let exact_residuals = PyList::empty(py);
    let mut widened: Vec<Bound<'py, PyDict>> = vec![];
    let no = false.into_pyobject(py)?.to_owned();
    for (r, restated) in residuals.iter().zip(&found.restated) {
        let (hint, values) = (PyDict::new(py), PyDict::new(py));
        for (name, coord) in restated {
            let (lo, hi, half) = picked(coord)?;
            hint.set_item(&**name, (lo.sub(&half)?, hi.add(&half)?))?;
            values.set_item(&**name, (lo, hi))?;
        }
        widened.push(hint);
        if values.is_empty() {
            exact_residuals.append(&r)?;
            continue;
        }
        exact_residuals.append((values, &no, &no))?;
        let rest = r.get_item(0)?.cast_into::<PyDict>()?.copy()?;
        for (name, _) in restated {
            rest.del_item(&**name)?;
        }
        if !rest.is_empty() {
            exact_residuals.append((rest, r.get_item(1)?, r.get_item(2)?))?;
        }
    }
    let trim = PyDict::new(py);
    for (name, hint) in &found.trim {
        let value = match *hint {
            Hint::Given(k) => residuals.get_item(k)?.get_item(0)?.get_item(&**name)?,
            Hint::Restated(k) => widened[k].get_item(&**name)?.expect("a restated range"),
        };
        trim.set_item(&**name, value)?;
    }
    Ok((trim, PyTuple::new(py, exact_residuals)?.into_any()))
}

/// The row as dascore's relation holds it, as far as a read needs: the
/// source, its key and hive attrs.
fn row_dict<'py>(py: Python<'py>, rel: &Relation, i: usize) -> PyResult<Bound<'py, PyDict>> {
    let r = &rel.rows;
    let row = PyDict::new(py);
    let text = |a: &arrow_array::StringArray| a.is_valid(i).then(|| a.value(i).to_string());
    row.set_item("source_path", text(&r.source_path))?;
    row.set_item("source_format", text(&r.source_format))?;
    row.set_item("source_version", text(&r.source_version))?;
    row.set_item("source_patch_key", text(&r.source_patch_key))?;
    let side = rel.side.get(r.patch_row.value(i));
    row.set_item("_path_attrs", side.path_attrs.as_deref())?;
    Ok(row)
}
