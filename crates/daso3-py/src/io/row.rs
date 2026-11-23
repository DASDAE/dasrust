//! A spool row's patch read natively, as dascore's `FileResolver` reads a
//! row it gives no trims (`dc.read` of the file under the recorded format,
//! version and key): the kernel's metadata, as an update reads it; the
//! attrs validated by the reader's class, with the ids an update stamps;
//! the data a lazy array of the stored array, read when asked for. A file
//! no kernel reads, or whose read dascore would refuse, is dascore's.

use std::collections::HashSet;
use std::path::Path;

use daso3_core::io::kernels::found::Named;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::attrs::{give, holding};
use super::{eligible, fiberio, ingest, kernel_io, meta};
use crate::manager::Manager;

/// The patch `key` names (the only one, where empty) in the file at
/// `path`, as `dc.read(shown, format, version, source_patch_key=key)` reads
/// it under `max_shift`, its data lazy; None where it is dascore's to read.
pub fn patch<'py>(
    py: Python<'py>,
    (path, shown): (&Path, &str),
    reader: (&str, &str),
    key: &str,
    max_shift: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let configured: f64 = python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("max_shift")?
        .extract()?;
    if configured == max_shift {
        return read(py, (path, shown), reader, key, max_shift);
    }
    // the whole read, its validators included, as the resolver reads it
    let kwargs = PyDict::new(py);
    kwargs.set_item("max_shift", max_shift)?;
    let context = python!(py, "dascore", "config_context")?.call((), Some(&kwargs))?;
    crate::py::within(&context, |_| {
        read(py, (path, shown), reader, key, max_shift)
    })
}

/// `patch`, read under the config in force.
fn read<'py>(
    py: Python<'py>,
    (path, shown): (&Path, &str),
    reader: (&str, &str),
    key: &str,
    max_shift: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(io) = fiberio(py, reader.0, reader.1) else {
        return Ok(None);
    };
    if !kernel_io(&io)? {
        return Ok(None);
    }
    let Some(file) = super::format::open(py, path) else {
        return Ok(None);
    };
    let snap = eligible::default_snap(&io)?;
    let keys = (!key.is_empty()).then(|| HashSet::from([key.to_string()]));
    let mut cache = meta::Cache::default();
    let found = meta::found(py, &mut cache, reader, &file, keys.as_ref(), &snap)?;
    let Some((mut patches, held)) = found else {
        return Ok(None);
    };
    // the patch the key picks, as `FiberIO.read` filters by it
    let picked: Vec<usize> = (0..patches.len())
        .filter(|&i| match patches[i].source.key() {
            _ if key.is_empty() => true,
            "" => i.to_string() == key,
            own => own == key,
        })
        .collect();
    let [index] = picked[..] else {
        return Ok(None);
    };
    if !ingest::snaps(&patches[index], &snap)? {
        return Ok(None);
    }
    // every patch validates, as the metadata dascore is given do
    let validated = holding(py, || {
        let made = patches
            .iter()
            .map(|p| meta::made(&p.class, p.make, &p.payload));
        made.collect::<PyResult<Vec<_>>>()
    });
    let Ok((mut validated, warned)) = validated else {
        return Ok(None);
    };
    give(py, &held)?;
    give(py, &warned)?;
    let count = patches.len();
    let patch = patches.swap_remove(index);
    let mut attrs = validated.swap_remove(index);
    let reader = (
        io.getattr("name")?.extract::<String>()?,
        io.getattr("version")?.extract::<String>()?,
    );
    let ids_kept = python!(py, "dascore.utils.identity", "ids_enabled")?
        .call0()?
        .is_truthy()?;
    let stored = !patch.stored.is_empty();
    let ids = match ids_kept {
        true => {
            let stated = match stored {
                true => attrs.getattr("data_id")?.str()?.to_string(),
                false => String::new(),
            };
            let at = (index, &ingest::snap_names(&snap)?, max_shift);
            let ids = ingest::ids(&file, (&reader.0, &reader.1), &patch, &stated, at);
            let update = PyDict::new(py);
            update.set_item("origin_id", &ids.origin_id)?;
            update.set_item("data_id", &ids.data_id)?;
            Some((ids.data_id, update))
        }
        false => None,
    };
    // the attrs as `_stamp_source_ids` and then `_selected_read_attrs` make
    // them, each validation run as there: ids a file states validated with
    // the rest and derived ones copied in, the stamped names dropped, and
    // the whole array's ids validated again as the window read
    if let Some((_, update)) = &ids {
        attrs = match stored {
            true => attrs.call_method("update", (), Some(update))?,
            false => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("update", update)?;
                attrs.call_method("model_copy", (), Some(&kwargs))?
            }
        };
    }
    let mut stamped = vec![];
    for name in [meta::STORED_ORIGIN_ID, meta::SNAPPED_DIMS] {
        if attrs.hasattr(name)? {
            stamped.push(name);
        }
    }
    if !stamped.is_empty() {
        attrs = attrs.call_method1("drop", PyTuple::new(py, stamped)?)?;
    }
    let mut data_id = String::new();
    if let Some((id, update)) = ids {
        attrs = attrs.call_method("update", (), Some(&update))?;
        data_id = id;
    }
    let shape: Vec<i64> = patch
        .coords
        .shape()
        .map_err(|e| crate::errors::to_py(py, e, None))?
        .iter()
        .map(|&n| n as i64)
        .collect();
    // the source `_stamp_source_ids` describes, anchored where it has an id
    let source = PyDict::new(py);
    let anchored = data_id.is_empty() || Path::new(shown).is_absolute();
    match anchored {
        true => source.set_item("path", shown)?,
        false => source.set_item("path", file.canonical())?,
    }
    source.set_item("format", &reader.0)?;
    source.set_item("version", &reader.1)?;
    match patch.source.key() {
        "" if count > 1 => source.set_item("key", index.to_string())?,
        own => source.set_item("key", own)?,
    }
    let windows: Vec<(i64, i64)> = shape.iter().map(|&n| (0, n)).collect();
    source.set_item("windows", PyTuple::new(py, windows)?)?;
    source.set_item("shape", PyTuple::new(py, &shape)?)?;
    source.set_item("extent", PyTuple::new(py, &shape)?)?;
    let np = crate::convert::numpy(py)?;
    source.set_item("dtype", np.getattr("dtype")?.call1((&patch.dtype,))?)?;
    source.set_item("origin_id", &data_id)?;
    // byte offsets are kept only where they describe the whole stored array
    if let Named::Dataset(_, Some((layout, extent))) = &patch.source
        && (layout.offsets.is_empty() || extent.iter().map(|&n| n as i64).eq(shape.clone()))
    {
        source.set_item("offsets", PyTuple::new(py, &layout.offsets)?)?;
        source.set_item("chunk_rows", layout.chunk_rows)?;
        source.set_item("mtime_ns", file.stat.mtime_ns)?;
        source.set_item("size_bytes", file.stat.size)?;
    }
    let source = python!(py, "dascore.core.source", "ArraySource")?.call((), Some(&source))?;
    let kwargs = PyDict::new(py);
    let data = python!(py, "daso3._engine", "LazyArray")?.call1((&source,))?;
    kwargs.set_item("data", data)?;
    kwargs.set_item("coords", Manager::from_core(py, patch.coords)?)?;
    kwargs.set_item("attrs", attrs)?;
    kwargs.set_item("source", source)?;
    crate::patch::new_patch(&kwargs).map(Some)
}
