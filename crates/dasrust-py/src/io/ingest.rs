//! An index update's records: each unit a native kernel reads made into
//! its records natively (coordinates from the engine's own definitions,
//! ids stamped by the engine, attrs validated by their classes in batches,
//! one pydantic call per class, and typed here), every other unit scanned
//! by dascore and made into records by its `summaries_to_records`; then
//! each source's path made relative to the root and its hive attrs
//! applied, as `summaries_to_records` applies them, over all of them. The
//! files are opened, detected and parsed on the pool, the interpreter
//! released, and their payloads made after on the calling thread.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use dasrust_core::coords::Coord as Held;
use dasrust_core::error::{Warning, take_warnings, warn};
use dasrust_core::index::host::Scan;
use dasrust_core::index::records::{Attr, Coord, Patch, Source as Record, Value as AttrValue};
use dasrust_core::io::h5::{Decline, File};
use dasrust_core::io::kernels::found::{Make, NameSet, Named};
use dasrust_core::io::kernels::own_keys;
use dasrust_core::path::{native, posix};
use dasrust_core::relation::defs::Def as Defined;
use dasrust_core::values::ids::read::SnapNames;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList, PyString};

use dasrust_core::io::detect::steps::Step;
use dasrust_core::pool;

use super::attrs::{Classes, Warnings, give, passed};
use super::format::{Detected, Orders, extension, open, walked};
use super::{kernel_io, meta, stamp};
use crate::errors::Raised;
use crate::spool::host::record;
use crate::typed::states_something_else;

/// A delegated scan's steps (`_iter_scan_steps`, as `dc.scan` iterates
/// them), optionally advancing the update's shared progress bar.
type ScanCall<'a, 'py> =
    dyn Fn(&Bound<'py, PyList>, Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> + 'a;

/// What an update keeps of its batches' scans for its end, and what the
/// last of them met.
#[derive(Default)]
pub struct Kept {
    /// The attrs the update's hive paths override, each with the first
    /// path naming it, for one warning once its batches are written
    /// (`warn_overridden`).
    pub overridden: Vec<(String, String)>,
    /// The missing-dependency errors of the scans that found no patch,
    /// judged once the update's batches are all scanned.
    pub missing: Vec<PyErr>,
    /// Whether the last scan, where it failed, had met a patch first: one
    /// of a unit walked before the one dascore's scan stopped at, or any of
    /// the batch's once that scan had walked all its inputs.
    pub met: bool,
}

/// The records of some units, in unit order, their paths relative to `root`.
pub fn records<'py>(
    py: Python<'py>,
    root: &Path,
    units: &[Scan],
    native: bool,
    steps: Option<&Bound<'py, PyIterator>>,
    scan: &ScanCall<'_, 'py>,
    kept: &mut Kept,
) -> PyResult<Vec<Record>> {
    kept.met = false;
    let mut ingest = match native && super::switch::enabled(py)? {
        true => Some(Ingest::new(py)?),
        false => None,
    };
    let mut native = vec![None; units.len()];
    if let Some(ingest) = &mut ingest {
        // Bound the time between progress updates while keeping pooled
        // reads and attrs validation in batches. Reader caches span batches.
        let size = if steps.is_some() {
            128
        } else {
            units.len().max(1)
        };
        for (batch, output) in units.chunks(size).zip(native.chunks_mut(size)) {
            let read = ingest.units(batch)?;
            let made = ingest.records(read)?;
            if let Some(steps) = steps {
                advance(steps, made.iter().filter(|x| x.is_some()).count())?;
            }
            for (slot, made) in output.iter_mut().zip(made) {
                *slot = made;
            }
        }
    }
    let mut out = delegated(py, units, native, steps, scan, kept)?;
    relative(py, root, &mut out, &mut kept.overridden)?;
    Ok(out)
}

/// Record completed sources, including skipped ones, on a shared tracker.
pub(crate) fn advance(steps: &Bound<'_, PyIterator>, count: usize) -> PyResult<()> {
    for _ in 0..count {
        steps.clone().next().transpose()?;
    }
    Ok(())
}

/// Scan every remaining source together so reader hints and aggregate warnings
/// span the core batch, independently of native progress batches. A
/// missing-dependency error, raised where the scan found no patch, is kept
/// for the update's end; where the scan fails, `kept.met` says whether it
/// met a patch first: one it gave, or a native read's walked before the
/// input it had reached; once it has walked them all, any of the batch's.
fn delegated<'py>(
    py: Python<'py>,
    units: &[Scan],
    native: Vec<Option<Record>>,
    steps: Option<&Bound<'py, PyIterator>>,
    scan: &ScanCall<'_, 'py>,
    kept: &mut Kept,
) -> PyResult<Vec<Record>> {
    let others: Vec<usize> = (0..units.len()).filter(|&k| native[k].is_none()).collect();
    // a failure once the batch is scanned comes after all its patches
    kept.met = native.iter().flatten().any(|r| !r.patches.is_empty());
    let text = python!(py, "builtins", "str")?;
    let mut scanned: HashMap<String, Record> = HashMap::new();
    if !others.is_empty() {
        let paths = PyList::new(py, others.iter().map(|&k| units[k].abs.as_os_str()))?;
        // The delegated scanner suppresses bars for fewer than twenty files.
        let proxy = steps
            .filter(|_| paths.len() >= 20)
            .map(super::progress::proxy)
            .transpose()?;
        let summaries = PyList::empty(py);
        let walked = scan(&paths, proxy.as_ref())
            .map_err(|e| (e, None))
            .and_then(|scanning| summarized(&scanning, &paths, &summaries));
        let missing = python!(py, "dascore.exceptions", "MissingOptionalDependencyError")?;
        let walked = match walked {
            Err((e, _)) if e.is_instance(py, missing) => {
                kept.missing.push(e);
                Ok(())
            }
            Err((e, reached)) => {
                let before = &native[..others[reached.unwrap_or(0)]];
                kept.met =
                    !summaries.is_empty() || before.iter().flatten().any(|r| !r.patches.is_empty());
                Err(e)
            }
            Ok(()) => Ok(()),
        };
        kept.met |= !summaries.is_empty();
        if let Some(steps) = steps.filter(|_| paths.len() < 20 && walked.is_ok()) {
            advance(steps, paths.len())?;
        }
        walked?;
        let (mtimes, sizes) = (PyDict::new(py), PyDict::new(py));
        for (unit, path) in others.iter().map(|&k| &units[k]).zip(paths.iter()) {
            let key = text.call1((path,))?;
            mtimes.set_item(&key, unit.mtime_ns)?;
            sizes.set_item(&key, unit.size_bytes)?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("mtimes_ns", mtimes)?;
        kwargs.set_item("sizes_bytes", sizes)?;
        let found = python!(py, "dasrust._borrowed", "summaries_to_records")?
            .call((summaries,), Some(&kwargs))?;
        for r in found.try_iter()? {
            let r = record(&r?)?;
            scanned.insert(r.path.clone(), r);
        }
    }
    let mut out = vec![];
    for (unit, made) in units.iter().zip(native) {
        out.extend(made.or_else(|| scanned.remove(&posix(&unit.abs))));
    }
    Ok(out)
}

/// The summaries of a delegated scan's patches added to `out`, as `dc.scan`
/// collects them from its steps; where the scan fails, its error and the
/// input of `paths` it had reached, as dascore's indexer places it.
fn summarized<'py>(
    scanning: &Bound<'py, PyAny>,
    paths: &Bound<'py, PyList>,
    out: &Bound<'py, PyList>,
) -> Result<(), (PyErr, Option<usize>)> {
    let mut reached = None;
    let walked = (|| {
        let text = python!(scanning.py(), "builtins", "str")?;
        let position = PyDict::new(scanning.py());
        for (k, path) in paths.iter().enumerate() {
            position.set_item(text.call1((path,))?, k)?;
        }
        for step in scanning.try_iter()? {
            let (patch, input): (Bound<'py, PyAny>, Bound<'py, PyAny>) = step?.extract()?;
            if !patch.is_none() {
                out.append(patch.getattr("summary")?)?;
            } else if let Some(k) = position.get_item(text.call1((input,))?)? {
                reached = Some(k.extract()?);
            }
        }
        Ok(())
    })();
    walked.map_err(|e| (e, reached))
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
    let reload = python!(py, "dasrust._borrowed", "_get_reloadable_source_path")?.call1((path,))?;
    let shown: String = python!(py, "builtins", "str")?
        .call1((reload,))?
        .extract()?;
    let shown = shown.replace(std::path::MAIN_SEPARATOR, "/");
    let read = ingest.read(file, format, version, &shown, None)?;
    Ok(ingest.records(vec![read])?.pop().flatten())
}

/// A walked unit's stat.
fn stat(unit: &Scan) -> Option<(i64, i64)> {
    Some((unit.mtime_ns, unit.size_bytes))
}

/// A unit opened, detected under `orders` (by extension) and parsed by the
/// kernel of a reader `readers` judged, as `Ingest::unit` reads it, with no
/// call of Python: None where its parse asks a unit spelling or set order
/// the cache does not hold.
fn ahead(
    unit: &Scan,
    orders: &HashMap<Option<String>, Option<Vec<Step>>>,
    readers: &HashMap<(String, String), Option<meta::Under>>,
    cache: &meta::Cache,
) -> Option<Ahead> {
    if !unit.abs.is_file() {
        return Some(Ahead::Dascore);
    }
    let Ok(Some(file)) = File::open(&unit.abs) else {
        return Some(Ahead::Dascore);
    };
    let Some(steps) = orders.get(&extension(&unit.abs))?.as_deref() else {
        return Some(Ahead::Dascore);
    };
    let Detected::Format(format, version) = walked(&file, steps) else {
        return Some(Ahead::Dascore);
    };
    let mut warned = vec![];
    let read = match readers.get(&(format.clone(), version.clone())) {
        None => Read::Unjudged,
        Some(None) => Read::Declined,
        Some(Some(under)) => {
            // the warnings the parse holds, apart from any this thread held
            let held = take_warnings();
            let asked = std::cell::Cell::new(false);
            let mut units = |text: &str| {
                cache.spelled_before(text).unwrap_or_else(|| {
                    asked.set(true);
                    Err(Decline::new("units not spelled yet"))
                })
            };
            let mut sets = |set: NameSet| {
                cache.ordered_before(set).ok_or_else(|| {
                    asked.set(true);
                    Decline::new("a set not ordered yet")
                })
            };
            let parsed = meta::parse(&file, None, under, &mut units, &mut sets);
            warned = take_warnings();
            held.into_iter().for_each(warn);
            if asked.get() {
                return None;
            }
            match parsed {
                Some(parsed) => Read::Parsed(stamp::Place::of(&file), Box::new(parsed)),
                None => Read::Declined,
            }
        }
    };
    Some(Ahead::Claimed(format, version, read, warned))
}

/// A reader of the detection order, and what the engine makes of it.
struct Reader<'py> {
    io: Bound<'py, PyAny>,
    native: bool,
    /// Whether a scan's next file tries it first (not a catch-all).
    hints: bool,
    input_type: Bound<'py, PyAny>,
}

/// A unit as the pool read it ahead, under the reader hint a scan held
/// when it started.
enum Ahead {
    /// Not a file a kernel's reader claims: dascore's to scan.
    Dascore,
    /// The format and version a reader claims it as, what the pool made of
    /// it, and the engine's warnings its parse held.
    Claimed(String, String, Read, Vec<Warning>),
}

/// What the pool made of a unit a reader claims.
enum Read {
    /// Its reader not judged yet, so it is read on the calling thread.
    Unjudged,
    /// Its reader or kernel declines it: dascore's to scan.
    Declined,
    /// Its kernel's parse, and where the file is.
    Parsed(stamp::Place, Box<meta::Parsed>),
}

/// An attrs class, the way it is made, and the payloads of it, as (unit,
/// patch).
type Group<'py> = (Bound<'py, PyAny>, Make, Vec<(usize, usize)>);

/// One unit a kernel read, its attrs payloads not validated yet; its file
/// is not held, only what its ids are derived from.
struct Unit<'py> {
    record: Record,
    place: stamp::Place,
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

    /// The walked units read natively, in order, each None where it is
    /// dascore's to scan: those up to the first a kernel reads on this
    /// thread, the rest read ahead on the pool under the reader hint it
    /// left. One after a unit that chose another reader is read ahead all
    /// the same where the hint now held detects the reader it was read by.
    fn units(&mut self, units: &[Scan]) -> PyResult<Vec<Option<Unit<'py>>>> {
        let mut out = vec![];
        let mut rest = units;
        while let Some((unit, tail)) = rest.split_first() {
            let made = self.settled(unit)?;
            let read = made.is_some();
            out.push(made);
            rest = tail;
            if read {
                break;
            }
        }
        let hinted = self.hint.get_item("file")?;
        let same = |ingest: &Self| -> PyResult<bool> {
            Ok(match (ingest.hint.get_item("file")?, &hinted) {
                (None, None) => true,
                (Some(a), Some(b)) => a.is(b),
                _ => false,
            })
        };
        let ahead = match rest.is_empty() {
            true => vec![],
            false => self.ahead(rest)?,
        };
        let mut held = true;
        for (unit, ahead) in rest.iter().zip(ahead) {
            let made = match ahead {
                Some(ahead) if held || self.detected_as(unit, &ahead)? => self.claimed(unit, ahead),
                _ => self.settled(unit),
            }?;
            held = held && same(self)?;
            out.push(made);
        }
        Ok(out)
    }

    /// Whether the reader hint held now detects a unit as the format and
    /// version the pool parsed it as.
    fn detected_as(&mut self, unit: &Scan, ahead: &Ahead) -> PyResult<bool> {
        let Ahead::Claimed(format, version, Read::Parsed(..), _) = ahead else {
            return Ok(false);
        };
        let Some(file) = open(self.py, &unit.abs) else {
            return Ok(false);
        };
        let detected = self.orders.detect(self.py, &file, &unit.abs, &self.hint);
        Ok(match passed(self.py, detected)? {
            Some(Detected::Format(f, v)) => (&f, &v) == (format, version),
            _ => false,
        })
    }

    /// A unit read on this thread; one the engine cannot settle is
    /// dascore's to scan and report.
    fn settled(&mut self, unit: &Scan) -> PyResult<Option<Unit<'py>>> {
        Ok(passed(self.py, self.unit(unit))?.flatten())
    }

    /// Each unit opened, detected and parsed on the pool, the interpreter
    /// released, under the reader hint held now: None for one whose parse
    /// asks Python what it has not answered yet.
    fn ahead(&mut self, units: &[Scan]) -> PyResult<Vec<Option<Ahead>>> {
        let py = self.py;
        // what raises here is left to each unit's read on this thread
        let mut orders: HashMap<Option<String>, Option<Vec<Step>>> = HashMap::new();
        for unit in units {
            let ext = extension(&unit.abs);
            if !orders.contains_key(&ext)
                && let Some(steps) = passed(py, self.orders.steps(py, ext.clone(), &self.hint))?
            {
                orders.insert(ext, steps.map(<[Step]>::to_vec));
            }
        }
        let mut readers: HashMap<(String, String), Option<meta::Under>> = HashMap::new();
        for ((format, version), reader) in &self.readers {
            let under = match reader.native {
                true => passed(py, {
                    let snap = super::eligible::default_snap(&reader.io);
                    snap.and_then(|snap| meta::Under::of(py, (format, version), &snap))
                })?,
                false => Some(None),
            };
            if let Some(under) = under {
                readers.insert((format.clone(), version.clone()), under);
            }
        }
        let cache = &self.cache;
        let read = |i: usize| ahead(&units[i], &orders, &readers, cache);
        Ok(py.detach(|| pool::each(units.len(), read)))
    }

    /// A unit the pool read ahead, made into its unit as `unit` makes it,
    /// or None where it is dascore's to scan.
    fn claimed(&mut self, unit: &Scan, ahead: Ahead) -> PyResult<Option<Unit<'py>>> {
        let Ahead::Claimed(format, version, read, warned) = ahead else {
            return Ok(None);
        };
        let py = self.py;
        let made = (|| -> PyResult<Option<Unit<'py>>> {
            self.hinted(&format, &version)?;
            // held here, as a parse on this thread holds them
            warned.into_iter().for_each(warn);
            match read {
                Read::Unjudged => match open(self.py, &unit.abs) {
                    Some(file) => self.read(file, &format, &version, &posix(&unit.abs), stat(unit)),
                    None => Ok(None),
                },
                Read::Declined => Ok(None),
                Read::Parsed(place, parsed) => {
                    let opened = unit.abs.to_string_lossy();
                    let found = meta::payloads(self.py, &mut self.cache, &opened, *parsed)?;
                    let at = (posix(&unit.abs), stat(unit));
                    self.made(found, (&format, &version), place, (&at.0, at.1))
                }
            }
        })();
        Ok(passed(py, made)?.flatten())
    }

    /// The reader a unit's detection chose, hinted to the next files.
    fn hinted(&mut self, format: &str, version: &str) -> PyResult<()> {
        let reader = self.reader(format, version)?;
        let hinted = reader
            .hints
            .then(|| (reader.input_type.clone(), reader.io.clone()));
        if let Some((input_type, io)) = hinted {
            self.hint.set_item(input_type, io)?;
        }
        Ok(())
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
        self.hinted(&format, &version)?;
        self.read(file, &format, &version, &posix(&unit.abs), stat(unit))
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
        let at = (shown, stat);
        self.made(found, (format, version), stamp::Place::of(&file), at)
    }

    /// The unit of a file a kernel read, at `place`, shown and of the stat
    /// given; None where it is dascore's to scan.
    fn made(
        &mut self,
        found: Option<(Vec<meta::Found<'py>>, Warnings)>,
        (format, version): (&str, &str),
        place: stamp::Place,
        (shown, stat): (&str, Option<(i64, i64)>),
    ) -> PyResult<Option<Unit<'py>>> {
        let Some((patches, held)) = found else {
            return Ok(None);
        };
        let snap = super::eligible::default_snap(&self.reader(format, version)?.io.clone())?;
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
            place,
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
        let dims = patch
            .dims
            .clone()
            .unwrap_or_else(|| patch.coords.dims.clone());
        let shape: Vec<i64> = patch
            .coords
            .shape()
            .raised(py)?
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
                Held::Numeric(c) => Defined::of_numeric(c, self.limit).raised(py)?,
                Held::Text(t) => Defined::of_text(t, &t.store().descr()),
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
            let held = |name: &str| Ok(dump.get_item(name)?.filter(|v| !v.is_none()));
            let stated = stamp::Stated::read(held)?;
            let reader = (record.format.as_str(), record.version.as_str());
            let at = (ordinal, (&unit.snap, &unit.snap), self.max_shift);
            Some(stamp::ids(
                &unit.place,
                reader,
                patch.source.key(),
                &stated,
                at,
            ))
        } else {
            None
        };
        let (attrs, complete, dtypes, defaults) =
            self.classes.typed(&patch.class, dump, ids.as_ref())?;
        let own = own_keys(&record.format, &record.version);
        let key = if count == 1 && !own && !key.starts_with('/') {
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

/// What a snap option names (`_snap_names`).
pub(crate) fn snap_names(snap: &Bound<'_, PyAny>) -> PyResult<SnapNames> {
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
        "{}: coordinate '{name}' holds {count} runs, more than \
         dascore.config.max_index_runs ({limit}). The index stores its envelope, so \
         reports and plans read the coordinate from the file each time they need its \
         runs. Raise max_index_runs (dc.set_config) or split the file at its holes \
         (Patch.split_gaps) to index every run.",
        native(path).display()
    );
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 3)
}

/// Each source's path relative to the root and its hive attrs over the
/// files', those that override what a file states added to `overridden`,
/// each with the first path naming it (`summaries_to_records` with
/// `relative_to`). A path whose folders name no `key=value` pair states
/// none, asked of nobody.
fn relative(
    py: Python<'_>,
    root: &Path,
    records: &mut [Record],
    overridden: &mut Vec<(String, String)>,
) -> PyResult<()> {
    let prefix = posix(root).trim_end_matches('/').to_string();
    let hive = python!(py, "dasrust._borrowed", "hive_path_attrs")?;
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
                    let stated = states_something_else(py, existing.kind, &existing.value, value)?;
                    if stated && !overridden.iter().any(|(n, _)| n == name) {
                        overridden.push((name.clone(), store.clone()));
                    }
                }
                let hived = Attr {
                    name: name.clone(),
                    kind: dasrust_core::relation::Kind::Str,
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
    Ok(())
}

/// dascore's one warning of an update for the attrs hive paths override,
/// if any (`warn_path_overrides`).
pub fn warn_overridden(py: Python<'_>, mut overridden: Vec<(String, String)>) -> PyResult<()> {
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
