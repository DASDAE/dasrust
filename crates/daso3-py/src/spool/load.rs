//! A row into a patch: a live row is the patch the registry holds, a file
//! row is read through dascore's reader, its metadata only, and becomes a
//! daso3 patch whose data are read when asked for. The view's selections
//! are applied to the patch after, as dascore applies them.

use arrow_array::Array;
use daso3_core::relation::defs::{Bound as End, Def};
use daso3_core::relation::{Family, Relation};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::{Source, State, dascore_error};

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
    let envelopes = s.engine(py, |v| v.tells_envelopes())?;
    let row = row_dict(py, rel, i, residuals, envelopes)?;
    let catalog = py.import("dascore.io.index.catalog")?;
    let none = py.None().into_bound(py);
    let (_, exact_residuals) = hints(py, &catalog, &none, residuals, &row)?;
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
    let envelopes = s.engine(py, |v| v.tells_envelopes())?;
    let row = row_dict(py, rel, i, residuals, envelopes)?;
    let catalog = py.import("dascore.io.index.catalog")?;
    let resolver = s.resolver(py, dir)?;
    let (trim, exact_residuals) = if residuals.is_empty() {
        (PyDict::new(py), residuals.clone().into_any())
    } else {
        hints(py, &catalog, &resolver, residuals, &row)?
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
                    Err(dascore_error(py, "MissingPatchError", msg))
                }
            }
        }
        Source::Directory(dir) => {
            let empty = PyTuple::empty(py);
            let row = row_dict(py, rel, i, &empty, false)?;
            let resolver = s.resolver(py, dir)?;
            let none = PyDict::new(py);
            read(py, &resolver, &row, hints.unwrap_or(&none))
        }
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
        context.call_method0("__enter__")?;
        let out = resolver.call_method("resolve", (row,), Some(trim));
        context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
        out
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
    context.call_method0("__enter__")?;
    let (format, version) = (
        format.into_pyobject(py)?.into_any(),
        version.into_pyobject(py)?.into_any(),
    );
    let out = crate::io::read::attempt(py, &path, &format, &version, &all, true);
    context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
    let crate::io::read::Attempt::Read(spool) = out? else {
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
fn exact<'py>(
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
    let context = python!(py, "dascore.utils.identity", "operation_context")?.call0()?;
    context.call_method0("__enter__")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", array)?;
    kwargs.set_item("coords", read.getattr("coords")?)?;
    kwargs.set_item("attrs", read.getattr("attrs")?)?;
    kwargs.set_item("source", read.getattr("_source")?)?;
    let out = python!(py, "daso3.core.patch", "Patch")?.call((), Some(&kwargs));
    context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
    out
}

/// The reader hints and the exact selections of a row, as dascore's
/// `PatchCatalog.resolve_row` derives them.
fn hints<'py>(
    py: Python<'py>,
    catalog: &Bound<'py, PyModule>,
    resolver: &Bound<'py, PyAny>,
    residuals: &Bound<'py, PyTuple>,
    row: &Bound<'py, PyDict>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyAny>)> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("resolver", resolver)?;
    kwargs.set_item("residuals", residuals)?;
    let stub = catalog.getattr("PatchCatalog")?.call((), Some(&kwargs))?;
    let out = stub.call_method1("_samples_as_values", (row,))?;
    let (hints, exact) = (out.get_item(0)?, out.get_item(1)?);
    let hintable = catalog.getattr("_is_reader_hintable")?;
    let trim = PyDict::new(py);
    let mut local: Vec<Bound<'py, PyAny>> = vec![];
    for h in hints.try_iter()? {
        let h = h?;
        let coords = h.get_item(0)?.cast_into::<PyDict>()?;
        if h.get_item(1)?.is_truthy()? || h.get_item(2)?.is_truthy()? {
            local.extend(coords.keys());
            continue;
        }
        for (k, v) in coords.iter() {
            let owned = local.iter().any(|x| x.eq(&k).unwrap_or(false));
            if !owned && hintable.call1((&v,))?.is_truthy()? {
                trim.set_item(k, v)?;
            }
        }
    }
    for name in &local {
        if trim.contains(name)? {
            trim.del_item(name)?;
        }
    }
    let names = python!(py, "builtins", "set")?.call1((trim.keys(),))?;
    let coords = stub.call_method1("_source_coords", (row, names))?;
    let kept = PyDict::new(py);
    for (k, v) in trim.iter() {
        if coords.contains(&k)? {
            kept.set_item(k, v)?;
        }
    }
    Ok((kept, exact))
}

/// The row as dascore's relation holds it, as far as a read needs: the
/// source, its key and hive attrs, and the untrimmed envelopes of the
/// coordinates the selections name.
fn row_dict<'py>(
    py: Python<'py>,
    rel: &Relation,
    i: usize,
    residuals: &Bound<'py, PyTuple>,
    envelopes: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let r = &rel.rows;
    let row = PyDict::new(py);
    let text = |a: &arrow_array::StringArray| a.is_valid(i).then(|| a.value(i).to_string());
    row.set_item("source_path", text(&r.source_path))?;
    row.set_item("source_format", text(&r.source_format))?;
    row.set_item("source_version", text(&r.source_version))?;
    row.set_item("source_patch_key", text(&r.source_patch_key))?;
    let side = rel.side.get(r.patch_row.value(i));
    row.set_item("_path_attrs", side.path_attrs.as_deref())?;
    if residuals.is_empty() || !envelopes {
        return Ok(row);
    }
    let mut named: Vec<String> = vec![];
    for res in residuals.iter() {
        for k in res.get_item(0)?.cast_into::<PyDict>()?.keys() {
            let k: String = k.extract()?;
            if !named.contains(&k) {
                named.push(k);
            }
        }
    }
    for name in named {
        let Some(col) = rel.coords_named(&name).find(|c| c.held(i)) else {
            continue;
        };
        let def = rel.defs.get(col.def.value(i));
        let units = col
            .units
            .is_valid(i)
            .then(|| col.units.value(i).to_string());
        row.set_item(format!("_{name}_units"), &units)?;
        let envelope = PyDict::new(py);
        envelope.set_item(
            format!("{name}_min"),
            bound_out(py, def.min.as_ref(), def.family, false)?,
        )?;
        envelope.set_item(
            format!("{name}_max"),
            bound_out(py, def.max.as_ref(), def.family, false)?,
        )?;
        let step = if def.exact { def.step.as_ref() } else { None };
        envelope.set_item(
            format!("{name}_step"),
            bound_out(py, step, def.family, true)?,
        )?;
        envelope.set_item(format!("_{name}_grid"), grid(py, def)?)?;
        let dtype = col
            .dtype
            .is_valid(i)
            .then(|| col.dtype.value(i).to_string());
        envelope.set_item(format!("_{name}_coord_dtype"), dtype)?;
        envelope.set_item(format!("_{name}_units"), &units)?;
        row.set_item(format!("_{name}_source_envelope"), envelope)?;
    }
    Ok(row)
}

/// The exact grid a definition states where its envelope cannot.
fn grid<'py>(py: Python<'py>, def: &Def) -> PyResult<Bound<'py, PyAny>> {
    match (def.terms, def.len) {
        (Some((n, d, o)), Some(len)) if d != 1 || o != 0 || n < 0 => {
            Ok(PyTuple::new(py, [n, d, o, len])?.into_any())
        }
        _ => Ok(py.None().into_bound(py)),
    }
}

/// An envelope value as dascore's relation holds it.
fn bound_out<'py>(
    py: Python<'py>,
    b: Option<&End>,
    family: Family,
    step: bool,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match b {
        None => py.None().into_bound(py),
        Some(End::Num(x)) => x.into_pyobject(py)?.into_any(),
        Some(End::Str(s)) => s.as_ref().into_pyobject(py)?.into_any(),
        Some(End::Ticks(t)) if family == Family::Time && !step => {
            python!(py, "pandas", "Timestamp")?.call1((*t,))?
        }
        Some(End::Ticks(t)) => python!(py, "pandas", "Timedelta")?.call1((*t,))?,
    })
}
