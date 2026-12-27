//! A kernel's patches as its dascore reader's `get_metadata` describes
//! them, whichever kernel reads the file: coordinates from the engine; the
//! attrs payload made into the dict the reader builds, its units converted
//! by dascore's `convert_attr_units` once per distinct value; the warnings
//! the reader gives, held until the whole file is read. DASDAE's attrs are
//! decoded as dascore's attr decoding decodes them, for the class its group
//! names. A payload is validated by its class later: alone, into a
//! `PatchMeta` (`metadata`), or with every other of its class (an update).
//! The kernel's parse asks Python nothing but through its callbacks, so an
//! update can run it on the pool (`parse`), its payloads made after
//! (`payloads`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use dasrust_core::io::h5::{Decline, File, Value};
use dasrust_core::io::kernels::found::{
    self, Ctx, Field, Fields, Make, NameSet, Named, STORED_ORIGIN_ID, SetOrder, Snap, Then, Units,
    Warned,
};
use dasrust_core::io::kernels::hdf5::dasdae::{self, DASDAE};
use dasrust_core::io::kernels::{self, Kernel};
use dasrust_core::manager::CoordManager;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use super::attrs::{Warnings, give, holding, passed};
use super::h5::value_out;
use crate::manager::Manager;
use crate::py::none;

/// One patch a kernel found: its coordinates and data, and the attrs
/// payload its reader validates with `class`, the `make` way.
pub struct Found<'py> {
    pub class: Bound<'py, PyAny>,
    pub make: Make,
    pub payload: Bound<'py, PyDict>,
    pub coords: CoordManager,
    /// The dims a DASDAE group names; else the coordinates'.
    pub dims: Option<Vec<String>>,
    pub dtype: String,
    pub source: Named,
    /// The attrs its reader converts for their units, and whether it drops
    /// those its class does not hold: values it may leave out, warning.
    pub converted: Vec<&'static str>,
    pub drops_unheld: bool,
}

/// What reading metadata asks Python for, asked once per text or class.
#[derive(Default)]
pub struct Cache {
    /// Unit text as dascore spells it, None where it does not parse.
    spelled: HashMap<String, Option<Option<Arc<str>>>>,
    /// The order Python iterates each set dascore holds, by reader role.
    sets: HashMap<NameSet, Vec<String>>,
    /// Whether `parse_units` keeps a text.
    parses: HashMap<String, bool>,
    quantities: HashMap<String, Py<PyAny>>,
    tags: HashMap<(String, bool), Py<PyAny>>,
    names: Vec<(Py<PyAny>, Py<PyAny>)>,
    converted: HashMap<String, (Option<Py<PyAny>>, Warnings)>,
}

impl Cache {
    /// Unit text as dascore spells it, where it was asked already.
    pub fn spelled_before(&self, text: &str) -> Option<Result<Option<Arc<str>>, Decline>> {
        let found = self.spelled.get(text)?;
        Some(unspelled(text, found.clone()))
    }

    /// The order Python iterates a set in, where it was asked already.
    pub fn ordered_before(&self, set: NameSet) -> Option<Vec<String>> {
        self.sets.get(&set).cloned()
    }

    /// Whether `parse_units` keeps a text: whether it reads as units.
    fn parses(&mut self, py: Python<'_>, text: &str) -> PyResult<bool> {
        if let Some(found) = self.parses.get(text) {
            return Ok(*found);
        }
        let kept = !python!(py, "dasrust._borrowed", "parse_units")?
            .call1((text,))?
            .is_none();
        self.parses.insert(text.to_string(), kept);
        Ok(kept)
    }

    /// `get_quantity(text)`, which dascore caches too.
    fn quantity<'py>(&mut self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
        if let Some(q) = self.quantities.get(text) {
            return Ok(q.bind(py).clone());
        }
        let q = python!(py, "dascore.units", "get_quantity")?.call1((text,))?;
        self.quantities.insert(text.to_string(), q.clone().unbind());
        Ok(q)
    }

    /// The attrs class a reader or DASDAE group names (`resolve_tagged_model`).
    fn tagged<'py>(
        &mut self,
        py: Python<'py>,
        tag: Option<&str>,
        fallback: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let key = (tag.unwrap_or("").to_string(), fallback);
        if let Some(cls) = self.tags.get(&key) {
            return Ok(cls.bind(py).clone());
        }
        let kwargs = PyDict::new(py);
        if fallback {
            kwargs.set_item("default", python!(py, "dascore", "PatchAttrs")?)?;
        }
        let cls = python!(py, "dascore.extensions", "resolve_tagged_model")?
            .call((tag,), Some(&kwargs))?;
        self.tags.insert(key, cls.clone().unbind());
        Ok(cls)
    }

    /// The names a class takes (`get_attr_names`).
    fn names<'py>(&mut self, cls: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        if let Some((_, names)) = self.names.iter().find(|(c, _)| c.is(cls)) {
            return Ok(names.bind(py).clone());
        }
        let names = python!(py, "dasrust._borrowed", "get_attr_names")?.call1((cls,))?;
        self.names
            .push((cls.clone().unbind(), names.clone().unbind()));
        Ok(names)
    }

    /// `convert_attr_units(attrs, name, to, from_units=from)`, run once per
    /// distinct value and units, and replayed after.
    fn convert(
        &mut self,
        attrs: &Bound<'_, PyDict>,
        then: &Then,
        held: &mut Warnings,
    ) -> PyResult<()> {
        let py = attrs.py();
        let units_name = format!("{}_units", then.name);
        let value = attrs.get_item(then.name)?;
        let units = attrs.get_item(&units_name)?;
        let shown = |x: &Option<Bound<'_, PyAny>>| -> PyResult<String> {
            Ok(match x {
                Some(x) => x.repr()?.to_string(),
                None => "-".to_string(),
            })
        };
        let key = format!(
            "{}|{}|{}|{}|{}",
            then.name,
            then.to,
            then.from,
            shown(&value)?,
            shown(&units)?
        );
        if !self.converted.contains_key(&key) {
            let alone = PyDict::new(py);
            if let Some(v) = &value {
                alone.set_item(then.name, v)?;
            }
            if let Some(u) = &units {
                alone.set_item(&units_name, u)?;
            }
            let ((), warned) = holding(py, || {
                let kwargs = PyDict::new(py);
                kwargs.set_item("from_units", then.from)?;
                python!(py, "dasrust._borrowed", "convert_attr_units")?
                    .call((&alone, then.name, then.to), Some(&kwargs))?;
                Ok(())
            })?;
            let made = alone.get_item(then.name)?.map(Bound::unbind);
            self.converted.insert(key.clone(), (made, warned));
        }
        let (made, warned) = &self.converted[&key];
        if units.is_some() {
            attrs.del_item(&units_name)?;
        }
        match made {
            Some(v) => attrs.set_item(then.name, v.bind(py))?,
            None if value.is_some() => attrs.del_item(then.name)?,
            None => {}
        }
        held.extend(
            warned
                .iter()
                .map(|(c, m)| (c.clone_ref(py), m.clone_ref(py))),
        );
        Ok(())
    }
}

/// Unit text spelled, or declined where it does not parse.
fn unspelled(text: &str, found: Option<Option<Arc<str>>>) -> Result<Option<Arc<str>>, Decline> {
    found.ok_or_else(|| Decline::new(format!("units {text} do not parse")))
}

/// What a kernel reads a file's metadata under: its reader's snap as the
/// kernel takes it, and the `max_shift` and `max_index_runs` in force.
pub struct Under {
    kernel: &'static dyn Kernel,
    snap: Snapped,
    max_shift: (f64, String),
    limit: usize,
}

enum Snapped {
    Dasdae(dasdae::Snap),
    Found(Snap),
}

impl Under {
    /// What the reader `(format, version)` reads under `snap`; None where
    /// no kernel stands for it or its kernel takes no such snap.
    pub fn of(
        py: Python<'_>,
        reader: (&str, &str),
        snap: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Under>> {
        let Some(kernel) = kernels::kernel(reader.0, reader.1) else {
            return Ok(None);
        };
        let snap = match kernel.name() == DASDAE.name() {
            true => dasdae_snap(snap)?.map(Snapped::Dasdae),
            false => snap_of(snap)?.map(Snapped::Found),
        };
        let Some(snap) = snap else {
            return Ok(None);
        };
        Ok(Some(Under {
            kernel,
            snap,
            max_shift: max_shift(py)?,
            limit: crate::py::max_index_runs(py)?,
        }))
    }
}

/// A file's metadata as its kernel parsed it, none of it Python's yet.
pub enum Parsed {
    Groups(Vec<dasdae::Group>),
    /// The patches, the snap warnings, the `UserWarning`s and whether the
    /// shared attrs drop those no class holds.
    Found(found::Found, Vec<(String, String)>, Vec<Warned>, bool),
}

/// A file's metadata as its kernel parses it under `under`, of `keys` only
/// where the reader reads by key, units spelled and sets ordered as the
/// callers say; None where the kernel declines the file.
pub fn parse(
    file: &File,
    keys: Option<&HashSet<String>>,
    under: &Under,
    units: &mut Units<'_>,
    sets: &mut SetOrder<'_>,
) -> Option<Parsed> {
    match &under.snap {
        Snapped::Dasdae(snap) => {
            let shift = dasdae::Shift {
                max_shift: under.max_shift.0,
                limit: under.limit,
            };
            dasdae::metadata(file, keys, *snap, shift, units)
                .ok()
                .map(Parsed::Groups)
        }
        Snapped::Found(snap) => {
            let mut ctx = Ctx {
                snap: snap.clone(),
                max_shift: under.max_shift.0,
                max_shift_text: under.max_shift.1.clone(),
                limit: under.limit,
                units,
                sets,
                kept: vec![],
                warned: vec![],
                undecoded: false,
                held: false,
            };
            let found = kernels::found(under.kernel, file, &mut ctx).ok()?;
            Some(Parsed::Found(
                found,
                std::mem::take(&mut ctx.kept),
                std::mem::take(&mut ctx.warned),
                ctx.held,
            ))
        }
    }
}

/// The patches of a file the reader `(format, version)` stands for, of
/// `keys` only where the reader reads by key, and the warnings reading them
/// gives; None where the kernel declines the file, or dascore's reader would
/// raise on it.
pub fn found<'py>(
    py: Python<'py>,
    cache: &mut Cache,
    reader: (&str, &str),
    file: &File,
    keys: Option<&HashSet<String>>,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Option<(Vec<Found<'py>>, Warnings)>> {
    let Some(under) = Under::of(py, reader, snap)? else {
        return Ok(None);
    };
    // an interrupt or exit in a callback ends the parse, and is raised
    let stopped = std::cell::Cell::new(None);
    let parsed = {
        let Cache { spelled, sets, .. } = &mut *cache;
        let mut units = |text: &str| {
            let found = match spelled.get(text) {
                Some(found) => found.clone(),
                None => {
                    let parsed = crate::edge::units(&PyString::new(py, text));
                    let found = stopping(py, &stopped, parsed)?;
                    spelled.insert(text.to_string(), found.clone());
                    found
                }
            };
            unspelled(text, found)
        };
        let mut order = |set: NameSet| {
            if let Some(order) = sets.get(&set) {
                return Ok(order.clone());
            }
            let order = stopping(py, &stopped, set_order(py, set))?
                .ok_or_else(|| Decline::new("reader attribute names are unavailable"))?;
            sets.insert(set, order.clone());
            Ok(order)
        };
        parse(file, keys, &under, &mut units, &mut order)
    };
    if let Some(e) = stopped.take() {
        return Err(e);
    }
    match parsed {
        Some(parsed) => payloads(py, cache, &file.path.to_string_lossy(), parsed),
        None => Ok(None),
    }
}

/// A file's parsed metadata made into the payloads its reader validates,
/// and the warnings making them gives; `place` is where the file is, as
/// warnings name it. None where dascore's reader would raise on it.
pub fn payloads<'py>(
    py: Python<'py>,
    cache: &mut Cache,
    place: &str,
    parsed: Parsed,
) -> PyResult<Option<(Vec<Found<'py>>, Warnings)>> {
    match parsed {
        Parsed::Groups(groups) => {
            let mut out = vec![];
            for group in groups {
                match passed(py, dasdae_group(py, cache, group))? {
                    Some(Some(found)) => out.push(found),
                    // dascore's reader raises on this group, or the kernel declines it
                    _ => return Ok(None),
                }
            }
            Ok(Some((out, vec![])))
        }
        Parsed::Found(found, kept, warned, drops_unheld) => {
            kernel_made(py, cache, place, found, (kept, warned), drops_unheld)
        }
    }
}

/// The patches of a file as `PatchMeta`s, as the reader `io`'s
/// `get_metadata` gives them, each payload validated as the reader
/// validates it; None where the kernel declines the file, or dascore's
/// reader would raise on it.
pub fn metadata<'py>(
    py: Python<'py>,
    io: &Bound<'py, PyAny>,
    file: &File,
    keys: Option<&HashSet<String>>,
    snap: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let format: String = io.getattr("name")?.extract()?;
    let version: String = io.getattr("version")?.extract()?;
    let mut cache = Cache::default();
    let reader = (format.as_str(), version.as_str());
    let Some((patches, mut held)) = found(py, &mut cache, reader, file, keys, snap)? else {
        return Ok(None);
    };
    let made = holding(py, || {
        patches
            .into_iter()
            .map(|p| patch_meta(py, file, p))
            .collect::<PyResult<Vec<_>>>()
    });
    // dascore's reader raises on what does not validate: its error is its own
    let Some((out, warned)) = passed(py, made)? else {
        return Ok(None);
    };
    held.extend(warned);
    give(py, &held)?;
    Ok(Some(out))
}

/// A payload validated by its class the reader's way; a plain dict is
/// `PatchAttrs`', as `PatchMeta` takes it.
pub fn made<'py>(
    cls: &Bound<'py, PyAny>,
    make: Make,
    payload: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    match make {
        Make::Call => cls.call((), Some(payload)),
        Make::FromDict | Make::Dict => cls.call_method1("from_dict", (payload,)),
        Make::Validate => cls.call_method1("model_validate", (payload,)),
    }
}

/// One patch's `PatchMeta`, its payload validated the reader's way.
fn patch_meta<'py>(py: Python<'py>, file: &File, patch: Found<'py>) -> PyResult<Bound<'py, PyAny>> {
    let attrs = made(&patch.class, patch.make, &patch.payload)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("attrs", attrs)?;
    kwargs.set_item("coords", Manager::from_core(py, patch.coords)?)?;
    if let Some(dims) = &patch.dims {
        kwargs.set_item("dims", PyTuple::new(py, dims)?)?;
    }
    kwargs.set_item("dtype", &patch.dtype)?;
    if let Some(source) = source(py, file, &patch.source)? {
        kwargs.set_item("source", source)?;
    }
    python!(py, "dasrust.core.patch", "PatchMeta")?.call((), Some(&kwargs))
}

/// The `ArraySource` a reader names a patch's data with.
fn source<'py>(py: Python<'py>, file: &File, named: &Named) -> PyResult<Option<Bound<'py, PyAny>>> {
    let class = python!(py, "dascore.io", "ArraySource")?;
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

/// Python's iteration order of a set of names (`SetOrder`).
fn set_order(py: Python<'_>, set: NameSet) -> PyResult<Vec<String>> {
    let out = match set {
        NameSet::TdmsAttrs => python!(py, "dasrust._borrowed", "TDMS_ATTR_NAMES")?.clone(),
    };
    out.try_iter()?.map(|x| x?.extract()).collect()
}

/// A callback's result, None where it raised an exception dascore's reader
/// would raise too; an interrupt or exit is kept in `stopped` and declines
/// the parse.
fn stopping<T>(
    py: Python<'_>,
    stopped: &std::cell::Cell<Option<PyErr>>,
    made: PyResult<T>,
) -> Result<Option<T>, Decline> {
    passed(py, made).map_err(|e| {
        stopped.set(Some(e));
        Decline::new("an interrupt")
    })
}

/// The configured `max_shift`, and its text.
pub fn max_shift(py: Python<'_>) -> PyResult<(f64, String)> {
    let shift = python!(py, "dascore", "get_config")?
        .call0()?
        .getattr("max_shift")?;
    Ok((shift.extract()?, shift.str()?.to_string()))
}

/// A kernel's parsed patches of the file at `place` made into payloads, or
/// None where dascore's reader would raise on them.
fn kernel_made<'py>(
    py: Python<'py>,
    cache: &mut Cache,
    place: &str,
    found: found::Found,
    (kept, warned): (Vec<(String, String)>, Vec<Warned>),
    drops_unheld: bool,
) -> PyResult<Option<(Vec<Found<'py>>, Warnings)>> {
    let mut held: Warnings = vec![];
    let made = (|| -> PyResult<Option<Vec<Found<'py>>>> {
        let Some(mut shared) = dict_of(py, cache, &found.shared)? else {
            return Ok(None);
        };
        if drops_unheld {
            let (dropped, warned) = holding(py, || {
                let drop = python!(py, "dasrust._borrowed", "drop_unheld_attrs")?;
                Ok(drop.call1((&shared,))?.cast_into::<PyDict>()?)
            })?;
            shared = dropped;
            held.extend(warned);
        }
        for then in &found.then {
            cache.convert(&shared, then, &mut held)?;
        }
        for warned in &warned {
            let user = python!(py, "builtins", "UserWarning")?;
            let (category, msg) = match warned {
                Warned::Said(msg) => (user, msg.clone()),
                Warned::Unrated(msg) => {
                    let category = python!(py, "dascore.warnings", "DASCoreWarning")?;
                    (category, msg.clone())
                }
                Warned::Undecoded(msg) => (user, format!("{place}: {msg}")),
            };
            let msg = PyString::new(py, &msg).into_any().unbind();
            held.push((category.clone().unbind(), msg));
        }
        if !kept.is_empty() {
            let category = python!(py, "dascore.warnings", "SnapWarning")?;
            for (name, why) in &kept {
                let msg = format!(
                    "{place}: the stored {name} labels {why}, so they are kept as stored; \
                     Patch.snap_coords puts them on a grid."
                );
                let msg = PyString::new(py, &msg).into_any().unbind();
                held.push((category.clone().unbind(), msg));
            }
        }
        let mut out = vec![];
        for patch in found.patches {
            let attrs = shared.copy()?;
            if !fill(py, cache, &attrs, &patch.attrs.fields)? {
                return Ok(None);
            }
            let class = match patch.attrs.make {
                Make::Dict => python!(py, "dascore", "PatchAttrs")?.clone(),
                _ => cache.tagged(py, Some(&patch.attrs.class), false)?,
            };
            let payload = if patch.attrs.known {
                let names = cache.names(&class)?;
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
            out.push(Found {
                class,
                make: patch.attrs.make,
                payload,
                coords: patch.coords,
                dims: None,
                dtype: patch.dtype,
                source: patch.source,
                converted: found.then.iter().map(|t| t.name).collect(),
                drops_unheld,
            });
        }
        Ok(Some(out))
    })();
    // dascore's reader raises on what does not convert: its error is its
    // own; an interrupt is no failure to convert, and is raised
    match passed(py, made)? {
        Some(Some(out)) => Ok(Some((out, held))),
        _ => Ok(None),
    }
}

/// A Python dict of fields, as the reader builds it; None where a value is
/// not one h5py gives as this does.
fn dict_of<'py>(
    py: Python<'py>,
    cache: &mut Cache,
    fields: &Fields,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let out = PyDict::new(py);
    Ok(fill(py, cache, &out, fields)?.then_some(out))
}

fn fill<'py>(
    py: Python<'py>,
    cache: &mut Cache,
    out: &Bound<'py, PyDict>,
    fields: &Fields,
) -> PyResult<bool> {
    for (name, field) in &fields.0 {
        let value = match field {
            Field::Attr(v, unpacked) => match attr_value(py, v, *unpacked)? {
                Some(v) => v,
                None => return Ok(false),
            },
            Field::Text(t) => PyString::new(py, t).into_any(),
            Field::Float(x) => x.into_pyobject(py)?.into_any(),
            Field::Int(x) => x.into_pyobject(py)?.into_any(),
            Field::Bool(x) => pyo3::types::PyBool::new(py, *x).to_owned().into_any(),
            Field::None => none(py),
            Field::Texts(t) => PyTuple::new(py, t)?.into_any(),
            Field::List(t) => PyList::new(py, t)?.into_any(),
            Field::Quantity(t) => cache.quantity(py, t)?,
            Field::Unit(t) => python!(py, "dascore.units", "get_unit")?.call1((t,))?,
            // the text where it reads as units, else the other where that
            // does, else nothing (`parse_units`)
            Field::Units(text, other) => {
                let mut found = cache.parses(py, text)?.then_some(text.as_str());
                if found.is_none_or(str::is_empty)
                    && let Some(other) = other
                {
                    found = cache.parses(py, other)?.then_some(other.as_str());
                }
                match found {
                    Some(t) => PyString::new(py, t).into_any(),
                    None => {
                        if out.contains(name)? {
                            out.del_item(name)?;
                        }
                        continue;
                    }
                }
            }
        };
        out.set_item(name, value)?;
    }
    Ok(true)
}

/// An attribute's value as the reader reads it: as h5py gives it,
/// `unbyte`d, its one element taken where `unpacked`; None where it is not
/// one this gives as h5py does.
fn attr_value<'py>(
    py: Python<'py>,
    value: &Value,
    unpacked: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    // text unbytes, and unpacks, to itself
    if let Some(text) = value.text() {
        return Ok(Some(PyString::new(py, &text).into_any()));
    }
    let Some(v) = value_out(py, value)? else {
        return Ok(None);
    };
    let v = crate::helpers::unbyte(&v)?;
    Ok(Some(if unpacked {
        python!(py, "dasrust._borrowed", "_maybe_unpack")?.call1((v,))?
    } else {
        v
    }))
}

const ATTR_PREFIX: &str = "_attrs_";
const TYPE_PREFIX: &str = "_attr_type_";
/// The attr a DASDAE payload states its snapped dims in, which a read's
/// stamp drops, as it does `STORED_ORIGIN_ID`.
pub const SNAPPED_DIMS: &str = "_snapped_dims";

/// How a read or scan's `snap` reads for the DASDAE kernel, None where
/// declined.
fn dasdae_snap(snap: &Bound<'_, PyAny>) -> PyResult<Option<dasdae::Snap>> {
    if snap.is_none() {
        return Ok(Some(dasdae::Snap::Default));
    }
    if snap.is_instance_of::<pyo3::types::PyBool>() && !snap.is_truthy()? {
        return Ok(Some(dasdae::Snap::Off));
    }
    Ok(None)
}

/// One group's attrs payload, as `_get_metadata_from_group` decodes it.
fn dasdae_group<'py>(
    py: Python<'py>,
    cache: &mut Cache,
    group: dasdae::Group,
) -> PyResult<Option<Found<'py>>> {
    // h5py reads every attribute of the group
    if group
        .attrs
        .values()
        .any(|v| matches!(v, Value::Unsupported))
    {
        return Ok(None);
    }
    let info = PyDict::new(py);
    for (name, value) in &group.attrs {
        let Some(key) = name.strip_prefix(ATTR_PREFIX) else {
            continue;
        };
        let stated = group.attrs.get(&format!("{TYPE_PREFIX}{key}"));
        let Some(decoded) = dasdae_value(py, key, value, stated)? else {
            return Ok(None);
        };
        info.set_item(key, decoded)?;
    }
    info.set_item(SNAPPED_DIMS, group.snapped.join(","))?;
    if let Some(stored) = info.get_item("origin_id")?
        && stored.is_truthy()?
    {
        info.set_item(STORED_ORIGIN_ID, &stored)?;
    }
    let tag = match group.attrs.get("__attrs_class__").map(Value::text) {
        None => None,
        Some(Some(text)) => Some(text).filter(|t| !t.is_empty()),
        Some(None) => return Ok(None),
    };
    Ok(Some(Found {
        class: cache.tagged(py, tag.as_deref(), true)?,
        make: Make::FromDict,
        payload: info,
        coords: group.coords,
        dims: Some(group.dims),
        dtype: group.dtype,
        source: Named::Dataset(group.key, group.plain),
        converted: vec![],
        drops_unheld: false,
    }))
}

/// One stored attr value decoded (`_decode_attr_value`, then `unbyte`):
/// text as itself, numbers as h5py gives them, and the types stated that
/// need more by dascore's own decoder; None where a value is not one this
/// gives as h5py does, or dascore's decoding raises.
fn dasdae_value<'py>(
    py: Python<'py>,
    key: &str,
    value: &Value,
    stated: Option<&Value>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let stated = match stated.map(Value::text) {
        None => None,
        Some(Some(t)) => Some(t),
        Some(None) => return Ok(None),
    };
    if stated.as_deref() == Some("none") {
        return Ok(Some(none(py)));
    }
    let plain = stated.as_deref().is_none_or(|t| {
        !(t.starts_with("datetime64")
            || t.starts_with("timedelta64")
            || matches!(t, "quantity" | "unit" | "history_json"))
    });
    if plain {
        match value {
            Value::Text(t) => return Ok(Some(PyString::new(py, t).into_any())),
            // bytes of a stated type are `unbyte`d, which raises on non UTF-8
            Value::Bytes(b) if stated.is_some() => {
                let text = String::from_utf8(b.clone()).ok();
                return Ok(text.map(|t| PyString::new(py, &t).into_any()));
            }
            Value::Number(_) => return value_out(py, value),
            _ => {}
        }
    }
    let Some(v) = value_out(py, value)? else {
        return Ok(None);
    };
    let attrs = PyDict::new(py);
    if let Some(t) = &stated {
        attrs.set_item(format!("{TYPE_PREFIX}{key}"), t)?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("legacy", false)?;
    let decode = python!(py, "dasrust._borrowed", "_decode_attr_value")?;
    let Some(mut decoded) = passed(py, decode.call((&attrs, key, v), Some(&kwargs)))? else {
        return Ok(None);
    };
    let np = crate::convert::numpy(py)?;
    if decoded.is_instance(&np.getattr("ndarray")?)? && decoded.getattr("shape")?.len()? == 0 {
        decoded = np.getattr("atleast_1d")?.call1((decoded,))?.get_item(0)?;
    }
    passed(py, crate::helpers::unbyte(&decoded))
}
