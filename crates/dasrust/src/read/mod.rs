//! Reading files into patches with no Python: a file's format found as
//! dascore's `get_format` finds it, then its kernel's patches under the
//! format's default snap, their attrs and ids as a read gives them, and
//! their data lazy, read by the kernel when first viewed. Moves to the
//! core's `io::native` once the core's features land.

mod attrs;
pub mod detect;
pub(crate) mod load;

use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use dasrust_core::io::decline::Decline;
use dasrust_core::io::file::File;
use dasrust_core::io::kernels::found::{self, Constant, Ctx, NameSet, Named, Snap, Warned};
use dasrust_core::io::kernels::{self, Kernel};
use dasrust_core::lazy::recipe::Recipe;
use dasrust_core::lazy::source::{OnChange, Source, Stat, Stored};
use dasrust_core::units::{self, registry::Reads};
use dasrust_core::values::ids::read::{Ids, Origin, SnapNames, read_operation, stamp};
use dasrust_core::values::tolerance::MAX_SHIFT;
use dasrust_core::values::{CoordDType, DType, Opaque};

use crate::coords::MAX_INDEX_RUNS;
use crate::data::Data;
use crate::error::{Error, Result, at};
use crate::patch::Patch;
use detect::{Snapped, detect, reader_of};

pub(crate) use load::fill;

/// The DASDAE kernel's name: its files are read by their own decoder,
/// which reads do not run yet.
const DASDAE: &str = "dasdae";

/// A `max_shift` a read snaps labels under, and its text as Python's
/// `repr` gives it, which a kernel's warnings name.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Shift {
    pub value: f64,
    pub text: String,
}

impl Shift {
    #[cfg(feature = "index")]
    pub fn of(value: f64) -> Shift {
        Shift {
            value,
            text: dasrust_core::values::text::py_float(value),
        }
    }
}

impl Default for Shift {
    fn default() -> Shift {
        Shift {
            value: MAX_SHIFT.0,
            text: MAX_SHIFT.1.into(),
        }
    }
}

/// The patches of a file, their data lazy: read by its kernel when first
/// viewed or loaded, from the file this holds open, so every patch of it
/// reuses one parse (`read`).
///
/// Unsupported where no native reader reads the file (no detector claims
/// it, its format has no kernel here, or it is a DASDAE file, whose
/// decoder this does not run yet); declined where its kernel refuses it;
/// undecided where a detector cannot tell its format without dascore.
///
/// A miniSEED file's channels in an encoding that is not read (Steim-3, say)
/// are left out without a word, as its records at 0 Hz are; `Spool::read`
/// gives the same patches and names them (`Spool::skipped`).
pub fn read(path: impl AsRef<Path>) -> Result<Vec<Patch>> {
    Ok(file(path.as_ref(), true, &Shift::default())?.patches())
}

/// The patches of a file as `read` gives them, its file not held: their
/// data is read from the file opened again if it is ever loaded, which a
/// scan never does, and never from one an earlier read held at its path
/// that has been replaced since (`scan`).
pub fn scan(path: impl AsRef<Path>) -> Result<Vec<Patch>> {
    Ok(file(path.as_ref(), false, &Shift::default())?.patches())
}

/// The patches of a file whose bytes are in memory, as `read` gives those of
/// a file on disk that holds them, but with their samples loaded, so one that
/// does not decode is an error here. The bytes are not copied, and are let go
/// once read; no file is opened or written.
///
/// `name` is the file's name, or empty: as `read` does, this tries the readers
/// that prefer its extension first, and it names the file in errors. Nothing
/// is looked up under it. The patches' ids are made of it and the size, in
/// place of a path, a size and a time.
///
/// ```no_run
/// # fn dropped() -> Vec<u8> { vec![] }
/// // the bytes of a file dropped on a web page
/// let patches = dasrust::read_bytes("day.mseed", dropped())?;
/// # Ok::<(), dasrust::Error>(())
/// ```
pub fn read_bytes(name: &str, bytes: Vec<u8>) -> Result<Vec<Patch>> {
    let path = Path::new(name);
    let file = File::of_bytes(name, bytes).map_err(|why| declined(path, why))?;
    let file = Arc::new(file.ok_or_else(|| after_userblock(path))?);
    Ok(read_as(path, &file, &Shift::default(), None)?.patches())
}

/// A file's format and version, as dascore's `get_format` names them; None
/// where no native detector claims the file (`get_format`).
pub fn get_format(path: impl AsRef<Path>) -> Result<Option<(String, String)>> {
    let path = path.as_ref();
    let file = open(path)?;
    let found = detect(&file, path)?;
    Ok(found.map(|(name, version)| (name.to_string(), version)))
}

/// A file opened natively, by its absolute path, so its patches load from
/// it wherever the working directory is then.
fn open(path: &Path) -> Result<File> {
    let absolute = std::path::absolute(path)?;
    match File::open(&absolute).map_err(|why| declined(path, why))? {
        Some(file) => Ok(file),
        None => {
            // the file's own error, else an HDF5 file past a userblock
            std::fs::File::open(&absolute).map_err(|e| at(path, e))?;
            Err(after_userblock(path))
        }
    }
}

fn after_userblock(path: &Path) -> Error {
    unsupported(path, "an HDF5 file after a userblock".into())
}

fn declined(path: &Path, why: Decline) -> Error {
    Error::Declined {
        path: path.to_path_buf(),
        why: why.0,
        undecoded: false,
    }
}

fn unsupported(path: &Path, why: String) -> Error {
    Error::Unsupported {
        path: path.to_path_buf(),
        why,
    }
}

/// What a read finds in a file: the format and version it was read as,
/// its patches, what of the file no patch holds and whether waveforms in an
/// encoding that is not read are among it, and whether it kept a unit
/// string as stated, which the units core leaves to pint, so dascore may
/// spell it otherwise.
#[cfg_attr(not(feature = "index"), allow(dead_code))]
pub(crate) struct Read {
    pub format: &'static str,
    pub version: String,
    pub found: Vec<Found>,
    pub left_out: Option<String>,
    pub undecoded: bool,
    pub unproven: bool,
}

/// A patch a read found, with what its kernel states of it beside: the
/// dtype it names, its stored array's key and where plain reads find that
/// array's rows, and the numpy dtypes of its attrs' numbers, which an index
/// records.
#[cfg_attr(not(feature = "index"), allow(dead_code))]
pub(crate) struct Found {
    pub patch: Patch,
    pub dtype: String,
    pub source: Named,
    pub attr_dtypes: attrs::Dtypes,
}

impl Read {
    pub fn patches(self) -> Vec<Patch> {
        self.found.into_iter().map(|f| f.patch).collect()
    }
}

/// The formats and versions whose files a read reads with a native kernel:
/// every reader's but DASDAE's and those with no kernel here.
#[cfg(feature = "index")]
pub(crate) fn readable() -> Vec<(String, String)> {
    use detect::{READERS, Reader};
    let read = |r: &&Reader| kernels::kernel(r.name, r.version).is_some_and(|k| k.name() != DASDAE);
    (READERS.iter().filter(read))
        .map(|r| (r.name.to_string(), r.version.to_string()))
        .collect()
}

/// Whether a format is one of HDF5 files, other than DASDAE, which no build
/// reads, in a build without the `hdf5` feature.
#[cfg(feature = "index")]
pub(crate) fn unbuilt_hdf5(name: &str, version: &str) -> bool {
    let hdf5 = |r: &detect::Reader| r.extensions.iter().any(|e| *e == "h5" || *e == "hdf5");
    !cfg!(feature = "hdf5")
        && name != "DASDAE"
        && (detect::READERS.iter()).any(|r| r.name == name && r.version == version && hdf5(r))
}

/// A file read under each format's default snap and `shift`, its file held
/// for its patches' reads or not.
pub(crate) fn file(path: &Path, hold: bool, shift: &Shift) -> Result<Read> {
    let file = Arc::new(open(path)?);
    let read = read_as(path, &file, shift, None)?;
    match hold {
        true => load::NATIVES.hold(file),
        false => load::NATIVES.forget_replaced(&file.path, file.stat),
    }
    Ok(read)
}

/// A file an index recorded, read for a member of it and held: of the
/// format `recorded` names, by its reader of the version beside it, whatever
/// version it states now, as dascore reads a file under the format and
/// version its index recorded. Held already and unchanged since, it is not
/// opened or parsed again, so the many windows cut from one file scan it
/// once.
#[cfg(feature = "index")]
pub(crate) fn member(path: &Path, shift: &Shift, recorded: (&str, &str)) -> Result<Read> {
    let file = load::NATIVES.reopened(&std::path::absolute(path)?, || open(path))?;
    let read = read_as(path, &file, shift, Some(recorded));
    if read.is_err() {
        load::NATIVES.let_go(&file);
    }
    read
}

/// Why a file no detector claims is not read.
const UNKNOWN: &str =
    "no reader of dasrust's Rust API knows its format. DASCore reads more formats";

/// The patches of an open file, read by the reader of the format it is
/// found to be, of the version `recorded` states where it names that format:
/// their data lazy, or loaded where the file is in memory.
fn read_as(
    path: &Path,
    file: &Arc<File>,
    shift: &Shift,
    recorded: Option<(&str, &str)>,
) -> Result<Read> {
    // a stored array names its file in text, which loads open
    if file.path.to_str().is_none() {
        return Err(unsupported(path, "a path that is not UTF-8".into()));
    }
    let Some((name, version)) = detect(file, path)? else {
        return Err(unsupported(path, UNKNOWN.into()));
    };
    let version = match recorded {
        Some((format, version)) if format == name => version.to_string(),
        _ => version,
    };
    let kernel = kernels::kernel(name, &version)
        .ok_or_else(|| unsupported(path, format!("{name} {version} has no native reader")))?;
    if kernel.name() == DASDAE {
        let why = "DASDAE files are read by their own decoder, which this does not run yet";
        return Err(unsupported(path, why.into()));
    }
    let reader = reader_of(name, &version)
        .ok_or_else(|| unsupported(path, format!("{name} {version} is no reader dascore has")))?;
    let (unproven, undecoded) = (Cell::new(false), Cell::new(false));
    let default = reader_snap(reader.snap);
    let (found, warned) = found_in(kernel, file, reader.snap, shift, (&unproven, &undecoded))
        .map_err(|why| Error::Declined {
            path: path.to_path_buf(),
            why: why.0,
            undecoded: undecoded.get(),
        })?;
    let left_out: Vec<_> = (warned.into_iter())
        .filter_map(|(why, left_out)| left_out.then_some(why))
        .collect();
    let reader = (name, version.as_str());
    let count = found.patches.len();
    // a file in memory is not among the process's, which it finds by path
    let own = file.on_disk().is_none().then(|| Arc::new(load::natives()));
    if let Some(own) = &own {
        own.hold(file.clone());
    }
    let mut out = Vec::with_capacity(count);
    for (index, patch) in found.patches.into_iter().enumerate() {
        let origin = Origin {
            format: name,
            version: &version,
            path: file.canonical(),
            key: patch.source.key(),
            ordinal: index,
            size_bytes: Some(file.stat.size as i64),
            mtime_ns: file.on_disk().map(|stat| stat.mtime_ns),
        };
        let (attrs, ids, dtypes) =
            attrs::attrs(&found.shared, &found.then, &patch.attrs, |stated| {
                stamped(&origin, stated, &default, shift.value)
            })
            .map_err(|why| declined(path, Decline(why)))?;
        let stored =
            stored(file, reader, &patch, (index, count), &ids.data_id).ok_or_else(|| {
                let why = format!("data of dtype {}, which is not read here", patch.dtype);
                declined(path, Decline(why))
            })?;
        let (shape, extent) = (patch.coords.shape()?, patch.source.extent());
        let data = match &own {
            None => data(stored, &shape, extent)?,
            Some(own) => Data::read_by(recipe(stored, &shape, extent), own.clone())?.detached()?,
        };
        let key = Arc::from(patch.source.key());
        out.push(Found {
            patch: Patch::read(data, patch.coords, attrs, key)?,
            dtype: patch.dtype,
            source: patch.source,
            attr_dtypes: dtypes,
        });
    }
    Ok(Read {
        format: name,
        version,
        found: out,
        left_out: (!left_out.is_empty()).then(|| left_out.join("; ")),
        undecoded: undecoded.get(),
        unproven: unproven.get(),
    })
}

/// The ids a read of `origin` under `shift` gives, where its file states
/// none of its own; None where no reader reads its format.
#[cfg(feature = "index")]
pub(crate) fn ids(origin: &Origin<'_>, shift: &Shift) -> Option<Ids> {
    let snap = reader_snap(reader_of(origin.format, origin.version)?.snap);
    let stated = attrs::Stated::default();
    Some(stamped(origin, &stated, &snap, shift.value))
}

/// A patch's ids, as `_stamp_source_ids` stamps them: an origin id its file
/// stores, and the data id beside it, win; the decode derives the data id
/// of labels its attrs say were snapped, else the read's own, which runs
/// under the format's default snap (`snap`), where `max_shift` is not the
/// default. A data id dascore mints is the attrs' to leave out.
fn stamped(origin: &Origin<'_>, stated: &attrs::Stated, snap: &SnapNames, max_shift: f64) -> Ids {
    let decode = match stated.snapped.as_deref() {
        Some(text) => read_operation(&SnapNames::listed(text), &SnapNames::of([]), max_shift),
        None => read_operation(snap, snap, max_shift),
    };
    let given = stated.given.as_deref().unwrap_or_default();
    stamp(origin, &stated.stored, given, decode.as_deref())
}

/// A format's default snap, as `_snap_names` names it.
fn reader_snap(snap: Snapped) -> SnapNames {
    match snap {
        Snapped::All | Snapped::Unstated => SnapNames::All,
        Snapped::Names(names) => SnapNames::of(names.iter().map(|n| n.to_string())),
    }
}

/// What a kernel finds in a file under a snap and a `max_shift`, with
/// dascore's default `max_index_runs`, unit text spelled as dascore spells it
/// (`get_quantity_str`) and TDMS's names in the order dascore states them.
/// Text the units core leaves to pint, or whose quantity pint may not hash,
/// is kept as stated, and `unproven` set; `undecoded` is set where the file,
/// read or declined, holds waveforms in an encoding that is not read. Beside
/// it the warnings dascore's reader or dasrust's Python gives.
fn found_in(
    kernel: &dyn Kernel,
    file: &File,
    snap: Snapped,
    shift: &Shift,
    (unproven, undecoded): (&Cell<bool>, &Cell<bool>),
) -> std::result::Result<(found::Found, Warned), Decline> {
    let mut reads = Reads::default();
    let mut units = |text: &str| {
        let spelled = match units::spelling(text, &mut reads) {
            Some(Some(found)) if found.hashes => Some(Arc::from(found.shown)),
            Some(None) => None,
            Some(Some(found)) => {
                unproven.set(true);
                Some(Arc::from(found.shown))
            }
            None => {
                unproven.set(true);
                Some(text.trim()).filter(|t| !t.is_empty()).map(Arc::from)
            }
        };
        Ok::<_, Decline>(spelled)
    };
    let mut sets = |set: NameSet| match set {
        NameSet::TdmsAttrs => Ok::<_, Decline>(stated_names("tdms.attr_names")),
    };
    let snap = match snap {
        Snapped::All | Snapped::Unstated => Snap::All(true),
        Snapped::Names(names) => Snap::Names(names.iter().map(|n| n.to_string()).collect()),
    };
    let mut ctx = Ctx {
        snap,
        max_shift: shift.value,
        max_shift_text: shift.text.clone(),
        limit: MAX_INDEX_RUNS,
        units: &mut units,
        sets: &mut sets,
        kept: vec![],
        warned: vec![],
        undecoded: false,
        held: false,
    };
    let found = kernels::found(kernel, file, &mut ctx);
    undecoded.set(ctx.undecoded);
    Ok((found?, ctx.warned))
}

/// The names of a dascore constant a kernel holds a copy of.
fn stated_names(name: &str) -> Vec<String> {
    let names = kernels::constants().find_map(|(n, c)| match c {
        Constant::Names(names) if *n == name => Some(*names),
        _ => None,
    });
    names
        .unwrap_or_default()
        .iter()
        .map(|n| n.to_string())
        .collect()
}

/// The dtype `str(np.dtype(..))` names, a stored array's byte order kept;
/// bytes as numpy's `|S<n>`. None for any other.
fn dtype_named(name: &str) -> Option<CoordDType> {
    if let Some((dtype, big_endian)) = DType::parse(name) {
        return Some(CoordDType { dtype, big_endian });
    }
    if let Some(width) = name.strip_prefix("|S").and_then(|w| w.parse().ok()) {
        let opaque = Opaque {
            descr: name.into(),
            name: name.into(),
            itemsize: width,
            kind: 'S',
        };
        return Some(CoordDType::native(DType::Opaque(opaque)));
    }
    DType::named(name).map(CoordDType::native)
}

/// The stored array a patch's data is, keyed by its ordinal among several
/// where its file names no key, read from the file as it was found.
fn stored(
    file: &File,
    reader: (&str, &str),
    patch: &found::Patch,
    (index, count): (usize, usize),
    data_id: &str,
) -> Option<Stored> {
    let key = match patch.source.key() {
        "" if count > 1 => index.to_string(),
        key => key.to_string(),
    };
    let array = array(&file.path, file.stat, reader, &key, (&patch.dtype, data_id))?;
    Some(Stored {
        stat: file.on_disk(),
        ..array
    })
}

/// The array under `key` in the file at `path`, as the file was when its
/// stat was `stat`, of the dtype and data id given; None for a dtype not
/// read here.
pub(crate) fn array(
    path: &Path,
    stat: Stat,
    (format, version): (&str, &str),
    key: &str,
    (dtype, data_id): (&str, &str),
) -> Option<Stored> {
    Some(Stored {
        path: path.to_string_lossy().as_ref().into(),
        format: format.into(),
        version: version.into(),
        key: key.into(),
        origin_id: data_id.into(),
        dtype: dtype_named(dtype)?,
        layout: None,
        stat: Some(stat),
        on_change: OnChange::Refuse,
        plain: None,
    })
}

/// The data of a whole stored array, read when first viewed or loaded; its
/// `extent` where the array is stored larger than the patch.
pub(crate) fn data(stored: Stored, shape: &[usize], extent: Option<&[u64]>) -> Result<Data> {
    let recipe = recipe(stored, shape, extent);
    Data::read_by(recipe, load::NATIVES.clone())
}

fn recipe(stored: Stored, shape: &[usize], extent: Option<&[u64]>) -> Recipe {
    let shape: Vec<i64> = shape.iter().map(|&n| n as i64).collect();
    let extent = match extent {
        Some(extent) => extent.iter().map(|&n| n as i64).collect(),
        None => shape.clone(),
    };
    let starts = vec![0; shape.len()];
    Recipe::of_source(Source::Stored(stored), shape, starts, extent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtypes_are_read_as_numpy_names_them() {
        let f4 = CoordDType::native(DType::named("float32").unwrap());
        assert_eq!(dtype_named("float32"), Some(f4.clone()));
        let big = dtype_named(">f4").unwrap();
        assert!(big.big_endian && big.dtype == f4.dtype);
        let text = dtype_named("|S1").unwrap();
        assert_eq!(text.name(), "|S1");
        assert_eq!(dtype_named("object"), None);
    }

    #[test]
    fn tdms_names_are_dascores() {
        assert!(stated_names("tdms.attr_names").contains(&"data_type".to_string()));
        assert!(stated_names("no such constant").is_empty());
    }

    /// A miniSEED 2 record of 512 bytes holding text, one sample a byte,
    /// at 1 Hz from 2024-001.
    fn text_record(text: &[u8]) -> Vec<u8> {
        let mut record = vec![0u8; 512];
        record[..20].copy_from_slice(b"000001D STA  00LOGXX");
        record[20..22].copy_from_slice(&2024u16.to_be_bytes());
        record[22..24].copy_from_slice(&1u16.to_be_bytes());
        record[30..32].copy_from_slice(&(text.len() as u16).to_be_bytes());
        record[32..36].copy_from_slice(&[0, 1, 0, 1]);
        record[39] = 1;
        record[44..48].copy_from_slice(&[0, 64, 0, 48]);
        // blockette 1000: text, big-endian, records of 2^9 bytes
        record[48..56].copy_from_slice(&[0x03, 0xe8, 0, 0, 0, 1, 9, 0]);
        record[64..64 + text.len()].copy_from_slice(text);
        record
    }

    #[test]
    fn text_samples_load_as_the_bytes_stored() {
        let dir = std::env::temp_dir().join(format!("dasrust-text-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("log.mseed");
        let text = b"a log line, then another";
        std::fs::write(&path, text_record(text)).unwrap();
        let read = &scan(&path).unwrap()[0];
        assert_eq!(
            (read.data().dtype().name(), read.data().shape()),
            ("|S1".into(), &[1, 24][..])
        );
        // the samples a read's data loads, which no `Element` views
        let file = open(&path).unwrap();
        let (name, version) = detect(&file, &path).unwrap().unwrap();
        let kernel = kernels::kernel(name, &version).unwrap();
        let snap = reader_of(name, &version).unwrap().snap;
        let told = (&Cell::new(false), &Cell::new(false));
        let (found, _) = found_in(kernel, &file, snap, &Shift::default(), told).unwrap();
        let patch = &found.patches[0];
        let stored = stored(&file, (name, &version), patch, (0, 1), "").unwrap();
        let recipe = recipe(stored, &patch.coords.shape().unwrap(), None);
        let dense = fill(&recipe, &load::NATIVES).unwrap();
        assert_eq!(dense.bytes(), Some(&text[..]));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
