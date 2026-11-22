//! A row into a patch: a live row is the patch the registry holds, a file
//! row is read through dascore's reader, its metadata only, and becomes a
//! daso3 patch whose data are read when asked for. The view's selections
//! are applied to the patch after, as dascore applies them.

use arrow_array::Array;
use daso3_core::catalog::replay::hints::{self, Hint};
use daso3_core::catalog::replay::{Sel, Selection};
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
    let row = row_dict(py, rel, i)?;
    let resolver = s.resolver(py, dir)?;
    let (trim, exact_residuals) = if residuals.is_empty() {
        (PyDict::new(py), residuals.clone().into_any())
    } else {
        hints(py, s, rel, i)?
    };
    let patch = read(py, &resolver, &row, &trim)?;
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
            let row = row_dict(py, rel, i)?;
            let resolver = s.resolver(py, dir)?;
            let none = PyDict::new(py);
            read(py, &resolver, &row, hints.unwrap_or(&none))
        }
    }
}

/// Whether row `i` loads from a patch held in memory, which no read hint
/// narrows.
pub fn in_memory(s: &State, rel: &Relation, i: usize) -> bool {
    match &s.source {
        Source::Live(_) => true,
        Source::Union(u) => {
            let origin = u.origins[(rel.rows.patch_row.value(i) - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            in_memory(part.get(), rows, origin.row)
        }
        Source::Plan(_) | Source::Directory(_) => false,
    }
}

/// A file row read through dascore's resolver with read hints, lazily
/// where the reader can; the patch as daso3's.
fn read<'py>(
    py: Python<'py>,
    resolver: &Bound<'py, PyAny>,
    row: &Bound<'py, PyDict>,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(patch) = native(py, resolver, row, trim)? {
        return Ok(patch);
    }
    let read = |lazy: bool| -> PyResult<Bound<'py, PyAny>> {
        let backend: Option<&str> = lazy.then_some("numpy");
        let context =
            python!(py, "dascore.utils.array_api", "reading_lazily")?.call1((backend,))?;
        within(&context, |_| {
            resolver.call_method("resolve", (row,), Some(trim))
        })
    };
    // what cannot be read lazily is read in memory, as dascore's spool reads
    // it; dascore's lazy read also refuses stored data of another byte order
    let refusals = PyTuple::new(
        py,
        [
            python!(py, "dascore.exceptions", "LazyOperationError")?,
            python!(py, "dascore.exceptions", "InvalidFiberIOError")?,
        ],
    )?;
    let read_patch = match read(true) {
        Ok(p) => p,
        Err(e) if e.value(py).is_instance(&refusals)? => read(false)?,
        Err(e) => return Err(e),
    };
    daso3_patch(py, &read_patch)
}

/// A row's patch read natively, as `FileResolver.resolve` reads it through
/// `dc.read` (the recorded format and version, the decode the source was
/// scanned under, the range trims as hints), its data left to fill when
/// asked for; None where a kernel does not read the file.
fn native<'py>(
    py: Python<'py>,
    resolver: &Bound<'py, PyAny>,
    row: &Bound<'py, PyDict>,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let text = |name: &str| -> PyResult<Option<String>> {
        Ok(match row.get_item(name)? {
            Some(v) if v.is_truthy()? => Some(v.extract()?),
            _ => None,
        })
    };
    let (Some(format), Some(version)) = (text("source_format")?, text("source_version")?) else {
        return Ok(None);
    };
    let path = resolver.call_method1("resolve_path", (row.get_item("source_path")?,))?;
    let key: String = python!(py, "dascore.io.index.catalog", "_row_source_patch_key")?
        .call1((row,))?
        .extract()?;
    // positional keys index the whole source's read
    let all = if key.chars().all(|c| c.is_ascii_digit()) && !key.is_empty() {
        PyDict::new(py)
    } else {
        trim.copy()?
    };
    if !key.is_empty() {
        all.set_item("source_patch_key", &key)?;
    }
    let shown = python!(py, "builtins", "str")?.call1((row.get_item("source_path")?,))?;
    let decode = resolver.call_method1("decode", (shown,))?;
    let (snap, shift) = (decode.get_item(0)?, decode.get_item(1)?);
    if !snap.is_none() {
        all.set_item("snap", snap)?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("max_shift", shift)?;
    let context = python!(py, "dascore", "config_context")?.call((), Some(&kwargs))?;
    let out = within(&context, |_| {
        let (format, version) = (
            format.into_pyobject(py)?.into_any(),
            version.into_pyobject(py)?.into_any(),
        );
        crate::io::read::attempt(py, &path, &format, &version, &all, true)
    })?;
    let crate::io::read::Attempt::Read(spool) = out else {
        return Ok(None);
    };
    let patch = python!(py, "dascore.io.core", "_resolve_read_spool")?.call1((spool, &key))?;
    // hive path attrs override what the file recorded
    Ok(Some(match row.get_item("_path_attrs")? {
        Some(attrs) if attrs.is_instance_of::<pyo3::types::PyString>() && attrs.is_truthy()? => {
            let attrs = python!(py, "json", "loads")?.call1((attrs,))?;
            patch.call_method("update_attrs", (), Some(attrs.cast::<PyDict>()?))?
        }
        _ => patch,
    }))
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
    new_patch(&kwargs)
}

/// A daso3 patch made inside an operation's body, which leaves its ids
/// alone (`operation_context`).
pub fn new_patch<'py>(kwargs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    let py = kwargs.py();
    let context = python!(py, "dascore.utils.identity", "operation_context")?.call0()?;
    within(&context, |_| {
        python!(py, "daso3.core.patch", "Patch")?.call((), Some(kwargs))
    })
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
    // keeps without its log; and whether each value is a bare range, a
    // tuple whose bounds have no units (`_is_reader_hintable`)
    let (mut log, mut bare) = (vec![], vec![]);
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
            let mut units = false;
            if v.is_instance_of::<PyTuple>() {
                for b in v.try_iter()? {
                    units |= b?.hasattr("units")?;
                }
            }
            flags.push(v.is_instance_of::<PyTuple>() && !units);
        }
        log.push(Selection {
            coords,
            samples,
            relative: r.get_item(2)?.is_truthy()?,
        });
        bare.push(flags);
    }
    let envelopes = s.engine(py, |v| v.tells_envelopes())?;
    let found = hints::hints(&log, &bare, rel, i, envelopes);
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
