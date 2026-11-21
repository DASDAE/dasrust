//! A kernel's patches as daso3 `PatchMeta` objects, as its dascore reader's
//! `get_metadata` gives them, whichever kernel reads the file: coordinates
//! from the engine; the attrs payload made into the dict the reader builds,
//! its units converted by dascore's `convert_attr_units` once per file, and
//! validated by the reader's attrs class; the warnings the reader gives,
//! given only once the whole file is read.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use daso3_core::io::h5::{Decline, File};
use daso3_core::io::kernels::found::{Ctx, Field, Fields, Make, Named, Patch, Snap};
use daso3_core::io::kernels::{self, Kernel};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

use super::dasdae;
use super::h5::value_out;
use crate::manager::Manager;

/// The patches of a file the reader `io` stands for, of `keys` only where
/// the reader reads by key, or None where the kernel declines the file.
pub fn metadata<'py>(
    py: Python<'py>,
    io: &Bound<'py, PyAny>,
    file: &File,
    keys: Option<&HashSet<String>>,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let format: String = io.getattr("name")?.extract()?;
    let version: String = io.getattr("version")?.extract()?;
    match kernels::kernel(&format, &version) {
        Some(k) if k.name() == kernels::dasdae::DASDAE.name() => {
            dasdae::metadata(py, file, keys, snap)
        }
        Some(k) => found(py, k, file, snap),
        None => Ok(None),
    }
}

/// What a resolved `snap` names, None where it is not names or a bool.
fn snap_of(snap: &Bound<'_, PyAny>) -> PyResult<Option<Snap>> {
    if snap.is_instance_of::<pyo3::types::PyBool>() {
        return Ok(Some(Snap::All(snap.is_truthy()?)));
    }
    if let Ok(name) = snap.cast::<PyString>() {
        return Ok(Some(Snap::Names(vec![name.to_string()])));
    }
    let Ok(items) = snap.try_iter() else {
        return Ok(None);
    };
    let mut names = vec![];
    for item in items {
        match item?.cast::<PyString>() {
            Ok(s) => names.push(s.to_string()),
            Err(_) => return Ok(None),
        }
    }
    Ok(Some(Snap::Names(names)))
}

/// The warnings `f` gives, held: its result and each warning's category
/// and message.
type Held<'py, T> = (T, Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>);

fn holding<'py, T>(py: Python<'py>, f: impl FnOnce() -> PyResult<T>) -> PyResult<Held<'py, T>> {
    let warnings = py.import("warnings")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("record", true)?;
    let catcher = warnings.call_method("catch_warnings", (), Some(&kwargs))?;
    let caught = catcher.call_method0("__enter__")?;
    warnings.call_method1("simplefilter", ("always",))?;
    let out = f();
    catcher.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
    let held = caught
        .try_iter()?
        .map(|w| {
            let w = w?;
            Ok((w.getattr("category")?, w.getattr("message")?))
        })
        .collect::<PyResult<_>>()?;
    Ok((out?, held))
}

/// A kernel's patches of a file, or None where it declines the file or
/// dascore's reader would raise on it.
fn found<'py>(
    py: Python<'py>,
    kernel: &dyn Kernel,
    file: &File,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let Some(snap) = snap_of(snap)? else {
        return Ok(None);
    };
    let config = python!(py, "dascore", "get_config")?.call0()?;
    let max_shift = config.getattr("max_shift")?;
    let mut spelled: HashMap<String, Option<Arc<str>>> = HashMap::new();
    let mut units = |text: &str| -> Result<Option<Arc<str>>, Decline> {
        if let Some(found) = spelled.get(text) {
            return Ok(found.clone());
        }
        let out = crate::edge::units(&PyString::new(py, text))
            .map_err(|e| Decline::new(e.to_string()))?;
        spelled.insert(text.to_string(), out.clone());
        Ok(out)
    };
    let mut ctx = Ctx {
        snap,
        max_shift: max_shift.extract()?,
        max_shift_text: max_shift.str()?.to_string(),
        limit: crate::py::max_index_runs(py)?,
        units: &mut units,
        kept: vec![],
    };
    // attached: units are dascore's to spell
    let Ok(found) = kernels::found(kernel, file, &mut ctx) else {
        return Ok(None);
    };
    let kept = std::mem::take(&mut ctx.kept);
    let place = file.path.to_string_lossy().to_string();
    let made = holding(py, || {
        let Some(shared) = dict_of(py, &found.shared)? else {
            return Ok(None);
        };
        let convert = python!(py, "dascore.io.utils", "convert_attr_units")?;
        for then in &found.then {
            let kwargs = PyDict::new(py);
            kwargs.set_item("from_units", then.from)?;
            convert.call((&shared, then.name, then.to), Some(&kwargs))?;
        }
        let warn = python!(py, "warnings", "warn")?;
        for (name, why) in &kept {
            let snap_warning = python!(py, "dascore.warnings", "SnapWarning")?;
            let msg = format!(
                "{place}: the stored {name} labels {why}, so they are kept as stored; \
                 Patch.snap_coords puts them on a grid."
            );
            warn.call1((msg, snap_warning))?;
        }
        let mut out = vec![];
        for patch in found.patches {
            match patch_meta(py, file, &shared, patch)? {
                Some(meta) => out.push(meta),
                None => return Ok(None),
            }
        }
        Ok(Some(out))
    });
    // dascore's reader raises on what does not validate: its error is its own
    let Ok((Some(out), held)) = made else {
        return Ok(None);
    };
    let warn = python!(py, "warnings", "warn")?;
    for (category, message) in held {
        warn.call1((message, category))?;
    }
    Ok(Some(out))
}

/// A Python dict of fields, as the reader builds it; None where a value is
/// not one h5py gives as this does.
fn dict_of<'py>(py: Python<'py>, fields: &Fields) -> PyResult<Option<Bound<'py, PyDict>>> {
    let out = PyDict::new(py);
    Ok(fill(py, &out, fields)?.then_some(out))
}

fn fill<'py>(py: Python<'py>, out: &Bound<'py, PyDict>, fields: &Fields) -> PyResult<bool> {
    let unbyte = python!(py, "dascore.utils.misc", "unbyte")?;
    let unpack = python!(py, "dascore.utils.misc", "_maybe_unpack")?;
    let parse = python!(py, "dascore.io.utils", "parse_units")?;
    for (name, field) in &fields.0 {
        let value = match field {
            Field::Attr(v, unpacked) => {
                let Some(v) = value_out(py, v)? else {
                    return Ok(false);
                };
                let v = unbyte.call1((v,))?;
                if *unpacked { unpack.call1((v,))? } else { v }
            }
            Field::Text(t) => PyString::new(py, t).into_any(),
            Field::Float(x) => x.into_pyobject(py)?.into_any(),
            Field::Int(x) => x.into_pyobject(py)?.into_any(),
            Field::Bool(x) => pyo3::types::PyBool::new(py, *x).to_owned().into_any(),
            Field::None => py.None().into_bound(py),
            Field::Texts(t) => PyTuple::new(py, t)?.into_any(),
            Field::Units(text, other) => {
                let mut found = parse.call1((text,))?;
                if !found.is_truthy()? {
                    if let Some(other) = other {
                        found = parse.call1((other,))?;
                    }
                }
                if found.is_none() {
                    if out.contains(name)? {
                        out.del_item(name)?;
                    }
                    continue;
                }
                found
            }
        };
        out.set_item(name, value)?;
    }
    Ok(true)
}

/// One patch's `PatchMeta`, its attrs validated as the reader validates them.
fn patch_meta<'py>(
    py: Python<'py>,
    file: &File,
    shared: &Bound<'py, PyDict>,
    patch: Patch,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let attrs = shared.copy()?;
    if !fill(py, &attrs, &patch.attrs.fields)? {
        return Ok(None);
    }
    let (module, name) = patch.attrs.class;
    let cls = py.import(module)?.getattr(name)?;
    let attrs = if patch.attrs.known {
        let names = python!(py, "dascore.io.utils", "get_attr_names")?.call1((&cls,))?;
        let kept = PyDict::new(py);
        for (k, v) in attrs.iter() {
            if names.contains(&k)? {
                kept.set_item(k, v)?;
            }
        }
        kept
    } else {
        attrs
    };
    let attrs = match patch.attrs.make {
        Make::Call => cls.call((), Some(&attrs))?,
        Make::FromDict => cls.call_method1("from_dict", (attrs,))?,
        Make::Validate => cls.call_method1("model_validate", (attrs,))?,
        Make::Dict => attrs.into_any(),
    };
    let kwargs = PyDict::new(py);
    kwargs.set_item("attrs", attrs)?;
    kwargs.set_item("coords", Manager::from_core(py, patch.coords)?)?;
    kwargs.set_item("dtype", &patch.dtype)?;
    if let Some(source) = source(py, file, &patch.source)? {
        kwargs.set_item("source", source)?;
    }
    let meta = python!(py, "daso3.core.patch", "PatchMeta")?.call((), Some(&kwargs))?;
    Ok(Some(meta))
}

/// The `ArraySource` a reader names a patch's data with.
fn source<'py>(py: Python<'py>, file: &File, named: &Named) -> PyResult<Option<Bound<'py, PyAny>>> {
    let class = python!(py, "dascore.core.source", "ArraySource")?;
    let kwargs = PyDict::new(py);
    match named {
        Named::Nothing => return Ok(None),
        Named::Key(key) | Named::Dataset(key, None) => kwargs.set_item("key", key)?,
        Named::Dataset(key, Some((layout, extent))) => {
            kwargs.set_item("key", key)?;
            kwargs.set_item("offsets", PyTuple::new(py, &layout.offsets)?)?;
            kwargs.set_item("chunk_rows", layout.chunk_rows)?;
            kwargs.set_item("extent", PyTuple::new(py, extent)?)?;
            kwargs.set_item("mtime_ns", file.stat.mtime_ns)?;
            kwargs.set_item("size_bytes", file.stat.size)?;
        }
    }
    Ok(Some(class.call((), Some(&kwargs))?))
}
