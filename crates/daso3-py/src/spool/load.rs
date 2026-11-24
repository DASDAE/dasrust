//! A row into a patch: a live row is the patch the registry holds, a file
//! row is read natively where a kernel reads it, else through dascore's
//! reader, its metadata only, and becomes a daso3 patch whose data are read
//! when asked for. The view's selections are applied to the patch after,
//! as dascore applies them.

use std::path::PathBuf;

use arrow_array::Array;
use daso3_core::catalog::replay::hints::{self, Hint};
use daso3_core::catalog::replay::{Sel, Selection};
use daso3_core::index::base::Directory;
use daso3_core::relation::Relation;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use super::{Source, State};
use crate::errors::dascore;
use crate::py::within;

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
    let residuals = s.residuals.bind(py);
    if !matches!(s.source, Source::Plan(_)) || residuals.is_empty() {
        return patch(py, s, rel, i);
    }
    let (_, exact_residuals) = hints(py, s, rel, i)?;
    exact(py, source(py, s, rel, i, None)?, &exact_residuals)
}

/// The patch of row `i`, the spool's selections applied as dascore's
/// plans apply them to a member.
pub fn patch<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let residuals = s.residuals.bind(py);
    let Source::Directory(dir) = &s.source else {
        return exact(py, source(py, s, rel, i, None)?, residuals);
    };
    let (trim, exact_residuals) = if residuals.is_empty() {
        (PyDict::new(py), residuals.clone().into_any())
    } else {
        hints(py, s, rel, i)?
    };
    let patch = read(py, s, dir, rel, i, &trim)?;
    exact(py, patch, &exact_residuals)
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
            // a part with selections loads under them, as its identity
            // plan does; any other is its sources' rows
            if hints.is_some() && part.get().residuals.bind(py).is_empty() {
                return source(py, part.get(), rows, origin.row, hints);
            }
            patch(py, part.get(), rows, origin.row)
        }
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            super::chunk::load_output(py, planned, output)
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

/// A file row read with read hints: natively where a kernel reads it and
/// nothing trims it, else through dascore's resolver, lazily where the
/// reader can, the engine reading the formats its kernels read; the patch
/// as daso3's.
fn read<'py>(
    py: Python<'py>,
    s: &State,
    dir: &Directory,
    rel: &Relation,
    i: usize,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(patch) = native(py, dir, rel, i, trim)? {
        return Ok(patch);
    }
    let row = row_dict(py, rel, i)?;
    let resolver = s.resolver(py, dir)?;
    let read = |lazy: bool| -> PyResult<Bound<'py, PyAny>> {
        let backend: Option<&str> = lazy.then_some("numpy");
        let context =
            python!(py, "dascore.utils.array_api", "reading_lazily")?.call1((backend,))?;
        within(&context, |_| {
            crate::io::provider::natively(py, || {
                resolver.call_method("resolve", (&row,), Some(trim))
            })
        })
    };
    // what cannot be read lazily is read in memory, as dascore's spool reads it
    let refused = python!(py, "dascore.exceptions", "LazyOperationError")?;
    let read_patch = match read(true) {
        Ok(p) => p,
        Err(e) if e.value(py).is_instance(refused)? => read(false)?,
        Err(e) => return Err(e),
    };
    daso3_patch(py, &read_patch)
}

/// A file row's patch read natively, as `FileResolver.resolve` reads it
/// (the recorded format, version and key, the directory's decode), where a
/// kernel reads the file and no trim is passed down (a positional key reads
/// its whole source); None where it is dascore's to read.
fn native<'py>(
    py: Python<'py>,
    dir: &Directory,
    rel: &Relation,
    i: usize,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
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
    let key = text(&r.source_patch_key, i).unwrap_or("");
    let positional = !key.is_empty() && key.chars().all(|c| c.is_ascii_digit());
    let plain = !format.is_empty() && !version.is_empty() && !stored.contains("://");
    if !plain || !(trim.is_empty() || positional) || dir.decode.0 != "null" {
        return Ok(None);
    }
    if !crate::io::switch::enabled(py)? {
        return Ok(None);
    }
    let path = file_path(dir, stored);
    let shown = path.to_string_lossy();
    let read = crate::io::row::patch(py, (&path, &shown), (format, version), key, dir.decode.1)?;
    let Some(patch) = read else {
        return Ok(None);
    };
    // hive path attrs override what the file recorded
    let side = rel.side.get(r.patch_row.value(i));
    Ok(Some(
        match side.path_attrs.as_deref().filter(|a| !a.is_empty()) {
            Some(attrs) => {
                let attrs = python!(py, "json", "loads")?.call1((attrs,))?;
                patch.call_method("update_attrs", (), Some(attrs.cast::<PyDict>()?))?
            }
            None => patch,
        },
    ))
}

/// A file row's stored path against the root, as `resolve_against_root`
/// joins it; a spool of one file names it as given.
pub fn file_path(dir: &Directory, stored: &str) -> PathBuf {
    match stored {
        _ if dir.file.is_some() => stored.into(),
        "." => dir.root.clone(),
        _ => dir.root.join(stored).components().collect(),
    }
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
    python!(py, "dascore.io.index.catalog", "apply_exact_residuals")?.call1((patch, residuals))
}

/// A patch dascore's reader gave as daso3's: its data a daso3 lazy array
/// over the same source where the read was lazy, else as read.
fn daso3_patch<'py>(py: Python<'py>, read: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let data = read.getattr("_data")?;
    let lazy = python!(py, "dascore.lazy.array", "LazyArray")?;
    if !data.is_instance(lazy)? || data.getattr("chain")?.len()? != 0 {
        return crate::patch::from_dascore(read);
    }
    // a lazy read is the window its source names, anchored
    let source = read.getattr("_source")?;
    let input = if source.is_none() {
        data.getattr("recipe")?
    } else {
        source.call_method0("anchored")?
    };
    let array = python!(py, "daso3._engine", "LazyArray")?.call1((input,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", array)?;
    kwargs.set_item("coords", read.getattr("coords")?)?;
    kwargs.set_item("attrs", read.getattr("attrs")?)?;
    kwargs.set_item("source", read.getattr("_source")?)?;
    crate::patch::new_patch(&kwargs)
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
    let residuals = s.residuals.bind(py);
    // the selections as the residuals state them, which an unpickled view
    // keeps without its log
    let mut log = vec![];
    for r in residuals.iter() {
        let samples = r.get_item(1)?.is_truthy()?;
        let (mut coords, mut flags) = (vec![], vec![]);
        for (k, v) in r.get_item(0)?.cast_into::<PyDict>()?.iter() {
            let sel = if samples {
                super::select::sample_sel(py, &v)?
            } else {
                Sel::Opaque
            };
            coords.push((std::sync::Arc::from(k.extract::<String>()?.as_str()), sel));
            flags.push(super::select::bare(&v)?);
        }
        log.push(Selection {
            coords,
            samples,
            relative: r.get_item(2)?.is_truthy()?,
            bare: flags,
        });
    }
    let envelopes = s.engine(py, |v| v.tells_envelopes())?;
    let found = hints::hints(&log, rel, i, envelopes);
    // each restated range's first and last labels, and half a step
    let picked = |coord: &std::sync::Arc<daso3_core::coords::numeric::NumericCoord>| {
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
