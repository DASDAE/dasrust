//! A spool row's patch read natively, as dascore's `FileResolver` reads a
//! row (`dc.read` of the file under the recorded format, version, key and
//! trims): the kernel's metadata, as an update reads it; the attrs
//! validated by the reader's class, with the ids an update stamps; the data
//! a lazy array of the stored array, read when asked for; then cut to the
//! trims. A file no kernel reads, or whose read dascore would refuse, is
//! dascore's.

use std::collections::HashSet;
use std::path::Path;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::attrs::{give, holding};
use super::{eligible, fiberio, ingest, kernel_io, meta, stamp};
use crate::lazy::LazyArray;
use crate::manager::Manager;

/// The patch `key` names (the only one, where empty) in the file at
/// `path`, as `dc.read(shown, format, version, source_patch_key=key,
/// **trim)` reads it under `max_shift`, its data lazy; None where it is
/// dascore's to read.
pub fn patch<'py>(
    py: Python<'py>,
    (path, shown): (&Path, &str),
    reader: (&str, &str),
    (key, trim): (&str, &Bound<'py, PyDict>),
    max_shift: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let configured: f64 = python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("max_shift")?
        .extract()?;
    let cut = || match read(py, (path, shown), reader, key, max_shift)? {
        Some(patch) => trimmed(py, patch, trim),
        None => Ok(None),
    };
    if configured == max_shift {
        return cut();
    }
    // the whole read, its validators included, as the resolver reads it
    let kwargs = PyDict::new(py);
    kwargs.set_item("max_shift", max_shift)?;
    let context = python!(py, "dascore", "config_context")?.call((), Some(&kwargs))?;
    crate::py::within(&context, |_| cut())
}

/// A patch cut to a read's trims, as `FiberIO.read` cuts it: each value
/// range on a one-dimensional coordinate the patch has, none where a trim
/// names an attribute, whose filter is dascore's; a cut leaving no sample is
/// no patch.
fn trimmed<'py>(
    py: Python<'py>,
    patch: Bound<'py, PyAny>,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if trim.is_empty() {
        return Ok(Some(patch));
    }
    let attrs = patch.getattr("attrs")?.call_method0("flat_dump")?;
    let map = patch.getattr("coords")?.getattr("coord_map")?;
    let queries = PyDict::new(py);
    for (name, value) in trim.iter() {
        if attrs.contains(&name)? {
            return Ok(None);
        }
        let coord = map.call_method1("get", (&name,))?;
        if !value.is_none() && !coord.is_none() && coord.getattr("ndim")?.extract::<usize>()? == 1 {
            queries.set_item(name, value)?;
        }
    }
    if queries.is_empty() {
        return Ok(Some(patch));
    }
    let cut = patch.call_method("select", (), Some(&queries))?;
    if cut.getattr("coords")?.getattr("size")?.extract::<usize>()? == 0 {
        let msg = "No patch remained after applying load filters; the requested range may have \
                   trimmed it to nothing.";
        return Err(crate::errors::dascore(py, "MissingPatchError", msg));
    }
    Ok(Some(cut))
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
    let attrs = validated.swap_remove(index);
    let (name, version): (String, String) = (
        io.getattr("name")?.extract()?,
        io.getattr("version")?.extract()?,
    );
    let reader = (name.as_str(), version.as_str());
    let ids_kept = python!(py, "dascore.utils.identity", "ids_enabled")?
        .call0()?
        .is_truthy()?;
    let stated = stamp::Stated::of(&attrs)?;
    let ids = match ids_kept {
        true => {
            let snap = ingest::snap_names(&snap)?;
            let at = (index, (&snap, &snap), max_shift);
            let place = stamp::Place::of(&file);
            Some(stamp::ids(&place, reader, patch.source.key(), &stated, at))
        }
        false => None,
    };
    // the attrs as `_stamp_source_ids` and then `_selected_read_attrs` make
    // them: stamped, and the whole array's ids validated again as the
    // window read
    let mut attrs = stamp::attrs(attrs, ids.as_ref(), &stated)?;
    if let Some(ids) = &ids {
        attrs = attrs.call_method("update", (), Some(&stamp::update(py, ids)?))?;
    }
    let data_id = ids.map_or(String::new(), |x| x.data_id);
    let shape: Vec<i64> = patch
        .coords
        .shape()
        .map_err(|e| crate::errors::to_py(py, e, None))?
        .iter()
        .map(|&n| n as i64)
        .collect();
    // the stamped source, anchored where it has an id
    let path = match data_id.is_empty() || Path::new(shown).is_absolute() {
        true => shown.to_string(),
        false => file.canonical().to_string(),
    };
    let dtype = crate::convert::numpy(py)?
        .getattr("dtype")?
        .call1((&patch.dtype,))?;
    let at = (index, count);
    let named = &patch.source;
    let source = stamp::source(
        py,
        (&file, reader),
        &path,
        named,
        at,
        (&shape, &dtype),
        &data_id,
    )?;
    let data = Bound::new(py, LazyArray::new(&source)?)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", data)?;
    kwargs.set_item("coords", Manager::from_core(py, patch.coords)?)?;
    kwargs.set_item("attrs", attrs)?;
    kwargs.set_item("source", source)?;
    crate::patch::new_patch(&kwargs).map(Some)
}
