//! An index update's records: each unit a native kernel reads made into
//! its records natively (coordinates from the engine's own definitions,
//! ids stamped by the engine, attrs validated by their classes in batches,
//! one pydantic call per class, and typed here), every other unit scanned
//! by dascore and made into records by its `summaries_to_records`; then
//! each source's path made relative to the root and its hive attrs
//! applied, as `summaries_to_records` applies them, over all of them.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use daso3_core::coords::Coord as Held;
use daso3_core::ids::read::{Ids, Origin, SnapNames, read_operation, stamp};
use daso3_core::index::host::Scan;
use daso3_core::index::records::{Attr, Coord, Patch, Source as Record, Value as AttrValue};
use daso3_core::io::h5::File;
use daso3_core::io::kernels::found::{Make, Named};
use daso3_core::relation::defs::Def as Defined;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use super::attrs::{Classes, Warnings, give};
use super::format::{Detected, Orders, open};
use super::{kernel_io, meta};
use crate::spool::host::record;

/// The records of some units, in unit order, their paths relative to `root`.
pub fn records<'py>(
    py: Python<'py>,
    root: &Path,
    units: &[Scan],
    scan: &dyn Fn(&Bound<'py, PyList>) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<Record>> {
    let mut native: Vec<Option<Record>> = vec![None; units.len()];
    if super::switch::enabled(py)? {
        let mut ingest = Ingest::new(py)?;
        let mut read = vec![];
        for unit in units {
            // a unit the engine cannot settle is dascore's to scan and report
            read.push(match ingest.unit(unit) {
                Ok(made) => made,
                Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => None,
                Err(e) => return Err(e),
            });
        }
        native = ingest.records(read)?;
    }
    let others: Vec<&Scan> = units
        .iter()
        .zip(&native)
        .filter(|(_, made)| made.is_none())
        .map(|(unit, _)| unit)
        .collect();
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
    let mut ingest = Ingest::new(py)?;
    let Some(file) = open(py, local) else {
        return Ok(None);
    };
    let reload = python!(py, "dascore.io.core", "_get_reloadable_source_path")?.call1((path,))?;
    let shown: String = python!(py, "builtins", "str")?
        .call1((reload,))?
        .extract()?;
    let shown = shown.replace(std::path::MAIN_SEPARATOR, "/");
    let read = ingest.read(file, format, version, &shown, None)?;
    Ok(ingest.records(vec![read])?.pop().flatten())
}

fn posix(path: &Path) -> String {
    path.to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/")
}

/// A reader of the detection order, and what the engine makes of it.
struct Reader<'py> {
    io: Bound<'py, PyAny>,
    native: bool,
    /// Whether a scan's next file tries it first (not a catch-all).
    hints: bool,
    input_type: Bound<'py, PyAny>,
}

/// An attrs class, the way it is made, and the payloads of it, as (unit,
/// patch).
type Group<'py> = (Bound<'py, PyAny>, Make, Vec<(usize, usize)>);

/// One unit a kernel read, its attrs payloads not validated yet.
struct Unit<'py> {
    record: Record,
    file: Arc<File>,
    patches: Vec<meta::Found<'py>>,
    held: Warnings,
    /// What the format's default snap names.
    snap: SnapNames,
}

/// An update's native reads: what they ask Python, asked once.
struct Ingest<'py> {
    py: Python<'py>,
    cache: meta::Cache,
    classes: Classes,
    orders: Orders,
    readers: HashMap<(String, String), Reader<'py>>,
    hint: Bound<'py, PyDict>,
    /// Whether ids are kept (`ids_enabled`), and the `max_shift` a decode
    /// names.
    ids: bool,
    max_shift: f64,
    limit: usize,
}

impl<'py> Ingest<'py> {
    fn new(py: Python<'py>) -> PyResult<Ingest<'py>> {
        let config = python!(py, "dascore", "get_config")?.call0()?;
        let provenance: String = config.getattr("patch_provenance")?.extract()?;
        Ok(Ingest {
            py,
            cache: meta::Cache::default(),
            classes: Classes::new(py)?,
            orders: Orders::default(),
            readers: HashMap::new(),
            hint: PyDict::new(py),
            ids: provenance != "disabled",
            max_shift: config.getattr("max_shift")?.extract()?,
            limit: crate::py::max_index_runs(py)?,
        })
    }

    /// dascore's reader of a format and version, judged once.
    fn reader(&mut self, format: &str, version: &str) -> PyResult<&Reader<'py>> {
        let key = (format.to_string(), version.to_string());
        if !self.readers.contains_key(&key) {
            let io = super::fiberio(self.py, format, version)?;
            let reader = Reader {
                native: kernel_io(&io)?,
                hints: !io.getattr("fallback")?.is_truthy()?,
                input_type: io.getattr("input_type")?,
                io,
            };
            self.readers.insert(key.clone(), reader);
        }
        Ok(&self.readers[&key])
    }

    /// A walked unit read natively, or None where it is dascore's to scan.
    fn unit(&mut self, unit: &Scan) -> PyResult<Option<Unit<'py>>> {
        if !unit.abs.is_file() {
            return Ok(None);
        }
        let Some(file) = open(self.py, &unit.abs) else {
            return Ok(None);
        };
        let detected = self.orders.detect(self.py, &file, &unit.abs, &self.hint)?;
        let Detected::Format(format, version) = detected else {
            return Ok(None);
        };
        let reader = self.reader(&format, &version)?;
        let hinted = reader
            .hints
            .then(|| (reader.input_type.clone(), reader.io.clone()));
        if let Some((input_type, io)) = hinted {
            self.hint.set_item(input_type, io)?;
        }
        let stat = Some((unit.mtime_ns, unit.size_bytes));
        self.read(file, &format, &version, &posix(&unit.abs), stat)
    }

    /// A file a kernel reads, read under its format's default snap, or None
    /// where the kernel declines it or it holds no patch.
    fn read(
        &mut self,
        file: Arc<File>,
        format: &str,
        version: &str,
        shown: &str,
        stat: Option<(i64, i64)>,
    ) -> PyResult<Option<Unit<'py>>> {
        let py = self.py;
        let reader = self.reader(format, version)?;
        if !reader.native {
            return Ok(None);
        }
        let snap = super::eligible::default_snap(&reader.io.clone())?;
        let found = meta::found(py, &mut self.cache, (format, version), &file, None, &snap)?;
        let Some((patches, held)) = found else {
            return Ok(None);
        };
        // a name the default snap gives that a patch cannot snap is dascore's
        // error to raise
        if !patches.iter().all(|p| snaps(p, &snap).unwrap_or(false)) || patches.is_empty() {
            return Ok(None);
        }
        let record = Record {
            path: shown.to_string(),
            format: format.to_string(),
            version: version.to_string(),
            mtime_ns: stat.map(|s| s.0),
            size_bytes: stat.map(|s| s.1),
            path_attrs: None,
            patches: vec![],
        };
        Ok(Some(Unit {
            record,
            file,
            patches,
            held,
            snap: snap_names(&snap)?,
        }))
    }

    /// The units' records, their attrs validated a class at a time; None for
    /// a unit whose attrs do not all validate, which is dascore's to scan.
    fn records(&mut self, mut units: Vec<Option<Unit<'py>>>) -> PyResult<Vec<Option<Record>>> {
        // every payload, by class, as (unit, patch)
        let mut by_class: Vec<Group<'py>> = vec![];
        for (u, unit) in units.iter().enumerate() {
            for (p, patch) in unit.iter().flat_map(|x| x.patches.iter().enumerate()) {
                let same = |(c, m, _): &&mut Group<'py>| c.is(&patch.class) && *m == patch.make;
                match by_class.iter_mut().find(same) {
                    Some((_, _, at)) => at.push((u, p)),
                    None => by_class.push((patch.class.clone(), patch.make, vec![(u, p)])),
                }
            }
        }
        let mut dumps: HashMap<(usize, usize), (Bound<'py, PyDict>, Warnings)> = HashMap::new();
        for (class, make, at) in &by_class {
            // a unit another class's payload failed in is dascore's already
            let live: Vec<(usize, usize)> = at
                .iter()
                .copied()
                .filter(|(u, _)| units[*u].is_some())
                .collect();
            let payloads: Vec<_> = live
                .iter()
                .map(|(u, p)| {
                    units[*u].as_ref().expect("live").patches[*p]
                        .payload
                        .clone()
                })
                .collect();
            let validated = self.classes.validate(class, *make, &payloads)?;
            for (place, dump) in live.iter().zip(validated) {
                match dump {
                    Some(d) => {
                        dumps.insert(*place, d);
                    }
                    // dascore's reader raises on what does not validate
                    None => units[place.0] = None,
                }
            }
        }
        let mut out = vec![];
        for (u, unit) in units.into_iter().enumerate() {
            let Some(unit) = unit else {
                out.push(None);
                continue;
            };
            give(self.py, &unit.held)?;
            let count = unit.patches.len();
            let mut record = unit.record.clone();
            for (p, patch) in unit.patches.iter().enumerate() {
                let (dump, held) = dumps.remove(&(u, p)).expect("validated");
                give(self.py, &held)?;
                let made = self.patch(&record, &unit, patch, &dump, p, count)?;
                record.patches.push(made);
            }
            out.push(Some(record));
        }
        Ok(out)
    }

    /// One patch's record (`patch_record`), its ids stamped as a scan
    /// stamps them and its validated attrs typed.
    fn patch(
        &mut self,
        record: &Record,
        unit: &Unit<'py>,
        patch: &meta::Found<'py>,
        dump: &Bound<'py, PyDict>,
        ordinal: usize,
        count: usize,
    ) -> PyResult<Patch> {
        let py = self.py;
        let to_py = |e| crate::errors::to_py(py, e, None);
        let dims = patch
            .dims
            .clone()
            .unwrap_or_else(|| patch.coords.dims.clone());
        let shape: Vec<i64> = patch
            .coords
            .shape()
            .map_err(to_py)?
            .iter()
            .map(|&x| x as i64)
            .collect();
        let key = patch.source.key().to_string();
        let (mut data_offsets, mut data_chunk_rows) = (None, None);
        // byte offsets are kept only where they describe the whole stored array
        if let Named::Dataset(_, Some((layout, extent))) = &patch.source
            && !layout.offsets.is_empty()
            && extent.iter().map(|&x| x as i64).eq(shape.iter().copied())
        {
            let text: Vec<String> = layout.offsets.iter().map(|x| x.to_string()).collect();
            data_offsets = Some(text.join(" "));
            data_chunk_rows = (layout.chunk_rows != 0).then_some(layout.chunk_rows);
        }
        let mut coords = vec![];
        for entry in &patch.coords.entries {
            let def = match &entry.coord {
                Held::Numeric(c) => Defined::of_numeric(c, self.limit).map_err(to_py)?,
                Held::Text(t) => Defined::of_text(t, &t.store.descr()),
            };
            if def.run_count.unwrap_or(0) > 1 && def.runs.is_empty() {
                let count = def.run_count.unwrap_or(0);
                unstored(py, &record.path, &entry.name, count, self.limit)?;
            }
            coords.push(Coord {
                name: entry.name.clone(),
                dims: entry.dims.join(","),
                dtype: def.dtype.as_deref().unwrap_or("").to_string(),
                def,
            });
        }
        let ids = if self.ids {
            let stated = match dump.get_item("data_id")? {
                Some(v) if v.is_truthy()? => v.str()?.to_string(),
                _ => String::new(),
            };
            let reader = (record.format.as_str(), record.version.as_str());
            let at = (ordinal, &unit.snap, self.max_shift);
            Some(ids(&unit.file, reader, patch, &stated, at))
        } else {
            None
        };
        let (attrs, complete, dtypes, defaults) =
            self.classes.typed(&patch.class, dump, ids.as_ref())?;
        let key = if count == 1 && !key.is_empty() && !key.starts_with('/') {
            String::new()
        } else if key.is_empty() && count > 1 {
            ordinal.to_string()
        } else {
            key
        };
        Ok(Patch {
            key,
            dims: dims.join(","),
            dtype: patch.dtype.clone(),
            data_size: Some(shape.iter().product()),
            attrs,
            coords,
            attrs_complete: complete,
            attr_dtypes: dtypes,
            attr_defaults: defaults,
            data_offsets,
            data_chunk_rows,
        })
    }
}

/// A patch's ids as `_stamp_source_ids` stamps them, read at an ordinal
/// under the format's default snap and a `max_shift`: an origin id its file
/// stores and the data id `stated` beside it win; the decode derives the
/// data id: the one its file records it was snapped under, else the
/// default snap under a `max_shift` not the default.
pub(super) fn ids(
    file: &File,
    reader: (&str, &str),
    patch: &meta::Found<'_>,
    stated: &str,
    (ordinal, snap, max_shift): (usize, &SnapNames, f64),
) -> Ids {
    let decode = match &patch.snapped {
        Some(names) => {
            let names = names.iter().filter(|x| !x.is_empty()).cloned();
            read_operation(&SnapNames::of(names), &SnapNames::of([]), max_shift)
        }
        None => read_operation(snap, snap, max_shift),
    };
    let origin = Origin {
        format: reader.0,
        version: reader.1,
        path: &file.canonical(),
        key: patch.source.key(),
        ordinal,
        size_bytes: Some(file.stat.size as i64),
        mtime_ns: Some(file.stat.mtime_ns),
    };
    stamp(&origin, &patch.stored, stated, decode.as_deref())
}

/// What a snap option names (`_snap_names`).
pub(super) fn snap_names(snap: &Bound<'_, PyAny>) -> PyResult<SnapNames> {
    if snap.is_none() || snap.is_instance_of::<pyo3::types::PyBool>() && snap.is_truthy()? {
        return Ok(SnapNames::All);
    }
    if snap.is_instance_of::<pyo3::types::PyBool>() {
        return Ok(SnapNames::of([]));
    }
    Ok(match snap.cast::<PyString>() {
        Ok(name) => SnapNames::of([name.to_string()]),
        Err(_) => SnapNames::of(snap.extract::<Vec<String>>()?),
    })
}

/// Whether every name a snap gives is a dimension of the patch holding
/// numbers or times (`_check_snap_names`).
pub(super) fn snaps(patch: &meta::Found<'_>, snap: &Bound<'_, PyAny>) -> PyResult<bool> {
    if snap.is_none() || snap.is_instance_of::<pyo3::types::PyBool>() {
        return Ok(true);
    }
    let names: Vec<String> = match snap.cast::<PyString>() {
        Ok(s) => vec![s.to_string()],
        Err(_) => snap.extract()?,
    };
    let dims = patch.dims.as_ref().unwrap_or(&patch.coords.dims);
    Ok(names.iter().all(|name| {
        dims.contains(name) && patch.coords.entries.iter().any(|e| {
            e.name == *name
                && matches!(&e.coord, Held::Numeric(c) if "iufmM".contains(c.dtype.dtype.kind()))
        })
    }))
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
/// states (`summaries_to_records` with `relative_to`). A path whose folders
/// name no `key=value` pair states none, asked of nobody.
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
        record.path = store.clone();
        let folders = store.rsplit_once('/').map_or("", |x| x.0);
        let pairs: Vec<(String, String)> = if folders.contains('=') {
            hive.call1((&store,))?
                .cast::<PyDict>()?
                .iter()
                .map(|(k, v)| Ok((k.extract()?, v.extract()?)))
                .collect::<PyResult<_>>()?
        } else {
            vec![]
        };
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
