//! A spool row's patch read natively, as dascore's `FileResolver` reads a
//! row (`dc.read` of the file under the recorded format, version, key and
//! trims): the kernel's metadata, as an update reads it; the attrs
//! validated by the reader's class, with the ids an update stamps; the data
//! a lazy array of the stored array, read when asked for; then cut to the
//! trims. A file no kernel reads, or whose read dascore would refuse, is
//! dascore's.

use std::collections::HashSet;
use std::path::Path;

use dasrust_core::index::hive;
use dasrust_core::io::kernels::own_keys;
use dasrust_core::lazy::source::changed;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::attrs::{give, holding, passed};
use super::{eligible, fiberio, ingest, kernel_io, meta, stamp};
use crate::errors::Raised;
use crate::lazy::LazyArray;
use crate::manager::Manager;

/// What a read found beside its patch: the attrs its reader converts for
/// their units, whether it drops those its class does not hold, and whether
/// it warned.
pub struct Read {
    pub converted: Vec<&'static str>,
    pub drops_unheld: bool,
    pub warned: bool,
}

/// The patch `key` names (the only one, where empty) in the file at
/// `path`, as `dc.read(shown, format, version, source_patch_key=key,
/// **trim)` reads it under `max_shift`, its data lazy and named for the
/// attrs the folders above it state (`path_attrs`, JSON); None where it is
/// dascore's to read.
pub fn patch<'py>(
    py: Python<'py>,
    (path, shown): (&Path, &str),
    reader: (&str, &str),
    (key, trim, path_attrs): (&str, &Bound<'py, PyDict>, Option<&str>),
    max_shift: f64,
) -> PyResult<Option<(Bound<'py, PyAny>, Read)>> {
    under(py, max_shift, || {
        let row = (key, trim, path_attrs);
        read(py, (path, shown), reader, row, max_shift)
    })
}

/// `f()` under `max_shift`, as the resolver reads a row: its validators
/// included.
pub fn under<'py, T>(
    py: Python<'py>,
    max_shift: f64,
    f: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    let configured: f64 = python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("max_shift")?
        .extract()?;
    if configured == max_shift {
        return f();
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("max_shift", max_shift)?;
    let context = python!(py, "dascore", "config_context")?.call((), Some(&kwargs))?;
    crate::py::within(&context, |_| f())
}

/// The trims a read applies to a patch, as `FiberIO.read` takes them: each
/// value range on a one-dimensional coordinate the patch has; None where a
/// trim names an attribute, whose filter is dascore's.
pub fn queries<'py>(
    py: Python<'py>,
    attrs: &Bound<'py, PyAny>,
    coords: &Bound<'py, PyAny>,
    trim: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let queries = PyDict::new(py);
    if trim.is_empty() {
        return Ok(Some(queries));
    }
    let flat = attrs.call_method0("flat_dump")?;
    let map = coords.getattr("coord_map")?;
    for (name, value) in trim.iter() {
        if flat.contains(&name)? {
            return Ok(None);
        }
        let coord = map.call_method1("get", (&name,))?;
        if !value.is_none() && !coord.is_none() && coord.getattr("ndim")?.extract::<usize>()? == 1 {
            queries.set_item(name, value)?;
        }
    }
    Ok(Some(queries))
}

/// The coordinates, attrs and source of a patch a read cut to `queries`,
/// as `FiberIO.read` makes them (`_selected_read_attrs`); None where the cut
/// keeps no single window, which is dascore's to read.
fn cut<'py>(
    py: Python<'py>,
    (coords, attrs, source): (&Bound<'py, PyAny>, &Bound<'py, PyAny>, &Bound<'py, PyAny>),
    queries: &Bound<'py, PyDict>,
) -> PyResult<Option<[Bound<'py, PyAny>; 3]>> {
    let kwargs = queries.copy()?;
    kwargs.set_item("relative", false)?;
    kwargs.set_item("samples", false)?;
    let (kept, indexers) = coords
        .call_method("select_indexers", (), Some(&kwargs))?
        .extract::<(Bound<'py, PyAny>, Bound<'py, PyDict>)>()?;
    if kept.getattr("size")?.extract::<usize>()? == 0 {
        let msg = "No patch remained after applying load filters; the requested range may have \
                   trimmed it to nothing.";
        return Err(crate::errors::dascore(py, "MissingPatchError", msg));
    }
    let every = pyo3::types::PySlice::full(py).into_any();
    let mut index = vec![];
    for dim in coords.getattr("dims")?.try_iter()? {
        let taken = indexers.get_item(dim?)?.unwrap_or_else(|| every.clone());
        let step = taken
            .cast::<pyo3::types::PySlice>()
            .ok()
            .map(|s| s.getattr("step"));
        match step.transpose()? {
            Some(step) if step.is_none() || step.eq(1)? => index.push(taken),
            _ => return Ok(None),
        }
    }
    let index = PyTuple::new(py, index)?;
    let after = source.call_method1("narrow", (&index,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("coords", coords)?;
    kwargs.set_item("new_coords", &kept)?;
    kwargs.set_item("indexer", &index)?;
    kwargs.set_item("relative", false)?;
    kwargs.set_item("samples", false)?;
    let attrs = python!(py, "dasrust._borrowed", "_selected_read_attrs")?
        .call((attrs, source, &after, queries), Some(&kwargs))?;
    Ok(Some([kept, attrs, after]))
}

/// `patch`, read under the config in force.
fn read<'py>(
    py: Python<'py>,
    (path, shown): (&Path, &str),
    reader: (&str, &str),
    (key, trim, path_attrs): (&str, &Bound<'py, PyDict>, Option<&str>),
    max_shift: f64,
) -> PyResult<Option<(Bound<'py, PyAny>, Read)>> {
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
    if picked.is_empty() && own_keys(reader.0, reader.1) {
        return Err(changed(shown, Some(file.stat))).raised(py);
    }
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
    let Some((mut validated, warned)) = passed(py, validated)? else {
        return Ok(None);
    };
    give(py, &held)?;
    give(py, &warned)?;
    let found = Read {
        converted: std::mem::take(&mut patches[index].converted),
        drops_unheld: patches[index].drops_unheld,
        warned: !held.is_empty() || !warned.is_empty(),
    };
    let count = patches.len();
    let patch = patches.swap_remove(index);
    let attrs = validated.swap_remove(index);
    let (name, version): (String, String) = (
        io.getattr("name")?.extract()?,
        io.getattr("version")?.extract()?,
    );
    let reader = (name.as_str(), version.as_str());
    let ids_kept = crate::py::ids_enabled(py)?;
    let stated = stamp::Stated::of(&attrs)?;
    let mut ids = match ids_kept {
        true => {
            let snap = ingest::snap_names(&snap)?;
            let at = (index, (&snap, &snap), max_shift);
            let place = stamp::Place::of(&file);
            Some(stamp::ids(&place, reader, patch.source.key(), &stated, at))
        }
        false => None,
    };
    if let Some(ids) = &mut ids {
        ids.data_id = hive::data_id(&ids.data_id, path_attrs);
    }
    // the attrs as `_stamp_source_ids` and then `_selected_read_attrs` make
    // them: stamped, and the whole array's ids validated again as the
    // window read, or the trimmed one's
    let mut attrs = stamp::attrs(attrs, ids.as_ref(), &stated)?;
    let shape: Vec<i64> = patch
        .coords
        .shape()
        .raised(py)?
        .iter()
        .map(|&n| n as i64)
        .collect();
    let coords = Manager::from_core(py, patch.coords)?
        .into_bound(py)
        .into_any();
    let Some(queries) = queries(py, &attrs, &coords, trim)? else {
        return Ok(None);
    };
    if let Some(ids) = ids.as_ref().filter(|_| queries.is_empty()) {
        attrs = attrs.call_method("update", (), Some(&stamp::update(py, ids)?))?;
    }
    let data_id = ids.map_or(String::new(), |x| x.data_id);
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
        (file.stat, reader),
        &path,
        named,
        at,
        (&shape, &dtype),
        &data_id,
    )?;
    Ok(made(py, [coords, attrs, source], &queries)?.map(|p| (p, found)))
}

/// The patch of a read's coordinates, attrs and source, cut to `queries`
/// as `FiberIO.read` cuts it, its data a lazy array of the source; None
/// where the cut is dascore's to read.
pub fn made<'py>(
    py: Python<'py>,
    parts: [Bound<'py, PyAny>; 3],
    queries: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match cut_to(py, parts, queries)? {
        Some(parts) => patch_of(py, parts).map(Some),
        None => Ok(None),
    }
}

/// A read's coordinates, attrs and source cut to `queries`; None where the
/// cut is dascore's to read.
pub fn cut_to<'py>(
    py: Python<'py>,
    [coords, attrs, source]: [Bound<'py, PyAny>; 3],
    queries: &Bound<'py, PyDict>,
) -> PyResult<Option<[Bound<'py, PyAny>; 3]>> {
    match queries.is_empty() {
        true => Ok(Some([coords, attrs, source])),
        false => cut(py, (&coords, &attrs, &source), queries),
    }
}

/// The patch of coordinates, attrs and a source, its data a lazy array of
/// the source, which dascore's read holds in memory.
pub fn patch_of<'py>(
    py: Python<'py>,
    [coords, attrs, source]: [Bound<'py, PyAny>; 3],
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("data", Bound::new(py, LazyArray::of_data(&source, true)?)?)?;
    kwargs.set_item("coords", coords)?;
    kwargs.set_item("attrs", attrs)?;
    kwargs.set_item("source", source)?;
    crate::patch::new_patch(&kwargs)
}
