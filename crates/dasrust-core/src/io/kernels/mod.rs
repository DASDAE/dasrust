//! The native kernels: formats whose metadata and data the engine reads
//! itself, and the reader the lazy fill asks for stored members of them.

pub mod ap_sensing;
pub mod dasdae;
pub mod dashdf5;
pub mod febus;
pub mod found;
pub mod gdr;
pub mod h5simple;
pub mod header;
pub mod mseed;
pub mod neubrex;
pub mod nokia;
pub mod odh4;
pub mod optodas;
pub mod prodml;
pub mod sac;
pub mod segy;
pub mod silixa;
pub mod tdms;
pub mod terra15;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::coords::Coord;
use crate::coords::string::StringCoord;
use crate::io::file::read_exact_at;
use crate::io::h5::{self, Decline, Elem, File, Obj, Result, declined, read};
use crate::lazy::fill::Readers;
use crate::lazy::source::{Identity, Layout, Stat, Stored, identity_of_open, stat_of_open};
use crate::manager::CoordManager;
use crate::manager::build;
use crate::pool::locked;
use crate::values::{CoordDType, Store};
use found::{Ctx, Found};

/// A format the engine reads natively.
pub trait Kernel: Sync {
    /// The kernel's name.
    fn name(&self) -> &'static str;
    /// The dascore (format, version) pairs the kernel stands for.
    fn stands_for(&self) -> &'static [(&'static str, &'static str)];
    /// The patches of a file, as the reader's `get_metadata` describes them;
    /// DASDAE's own groups are decoded by `dasdae::metadata`.
    fn found(&self, _file: &File, _ctx: &mut Ctx<'_>) -> Result<Found> {
        Err(Decline::new("a kernel read by its own decoder"))
    }
    /// Read a window (half-open per stored axis) of the array a key names,
    /// stored as `dtype`, into `out` as stored, its byte order kept.
    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()>;
}

static READS: AtomicUsize = AtomicUsize::new(0);
static FOUND: AtomicUsize = AtomicUsize::new(0);

/// How many windows native kernels have read so far.
pub fn reads() -> usize {
    READS.load(Ordering::Relaxed)
}

/// How many files native kernels have decoded so far.
pub fn decoded() -> usize {
    dasdae::decoded() + FOUND.load(Ordering::Relaxed)
}

/// A kernel's patches of a file, counted where it decodes them.
pub fn found(kernel: &dyn Kernel, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let out = kernel.found(file, ctx)?;
    FOUND.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

/// Where plain reads find a dataset's rows, with its shape, as
/// `_dataset_source` states them.
pub fn layout_of(obj: &Obj) -> Option<(Layout, Vec<u64>)> {
    let info = obj.info()?;
    Some((info.layout.clone()?, info.shape.clone()))
}

/// Every dascore constant the kernels hold copies of.
pub fn constants() -> impl Iterator<Item = &'static (&'static str, found::Constant)> {
    prodml::CONSTANTS
        .iter()
        .chain(febus::CONSTANTS)
        .chain(silixa::CONSTANTS)
        .chain(tdms::CONSTANTS)
        .chain(segy::CONSTANTS)
        .chain(gdr::CONSTANTS)
        .chain(odh4::CONSTANTS)
        .chain(h5simple::CONSTANTS)
        .chain(dashdf5::CONSTANTS)
}

/// A group's members, as (name, is a group).
pub fn members(obj: &Obj) -> Result<Vec<(String, bool)>> {
    match obj.listed()? {
        Some(m) => Ok(m.to_vec()),
        None => declined("a dataset where a group belongs"),
    }
}

/// A group's member, declined where it has none of the name.
pub fn child(file: &File, obj: &Obj, name: &str) -> Result<Arc<Obj>> {
    file.obj(&format!("{}/{name}", obj.path.trim_end_matches('/')))?
        .ok_or_else(|| Decline::new("a member not found"))
}

/// The dtype a dataset of numbers is stored as.
pub fn dtype_of(obj: &Obj) -> Result<CoordDType> {
    let Some(Elem::Num(num, big)) = obj.info().map(|i| i.elem) else {
        return declined("data of a type not read natively");
    };
    Ok(CoordDType {
        dtype: num.dtype(),
        big_endian: big,
    })
}

/// A patch's coordinates, each on the dimension it names (on its own name
/// where none), the dims in order.
pub fn manager(
    coords: Vec<(&str, Option<&str>, Coord)>,
    dims: &[impl AsRef<str>],
    limit: usize,
) -> Result<CoordManager> {
    Ok(build::of_coords(coords, dims, limit)?)
}

/// Text labels as numpy holds a tuple of them, as a coordinate.
pub fn text_coord(labels: &[String]) -> Result<Coord> {
    Ok(Coord::Text(Arc::new(StringCoord::of_labels(labels)?)))
}

/// Every value of a dataset of numbers, in C order.
pub fn read_numbers(obj: &Obj) -> Result<crate::values::Column> {
    let (ds, info) = obj.dataset().ok_or_else(|| Decline::new("a group"))?;
    let Elem::Num(num, big) = info.elem else {
        return Err(Decline::new("values of a type not read natively"));
    };
    let shape = h5::sizes(&info.shape)?;
    h5::bytes_of(&info.shape, num.size())?;
    let store = Store::new(num.dtype(), big, shape, ds.read_raw_bytes()?);
    store
        .column()
        .cloned()
        .ok_or_else(|| Decline::new("values not read"))
}

/// Declined where a dataset states more samples than its file could hold
/// (an unwritten or corrupt array's shape), so a reader making labels
/// from its shape makes no more than the file holds values.
pub fn holds(file: &File, data: &Obj) -> Result<()> {
    let info = data.info().ok_or_else(|| Decline::new("a group"))?;
    let samples = info.shape.iter().try_fold(1u64, |n, &k| n.checked_mul(k));
    let item = match info.elem {
        Elem::Num(num, _) => num.size() as u64,
        _ => 1,
    };
    h5::held(file.stat.size, samples.unwrap_or(u64::MAX), item).map(|_| ())
}

/// Declined where a patch's coordinates do not shape its stored data, as
/// dascore's read of it then raises.
pub fn fits(coords: &CoordManager, data: &Obj) -> Result<()> {
    let shape = coords.shape()?;
    let stored = data.info().map(|i| &i.shape[..]).unwrap_or_default();
    if shape.len() != stored.len() || shape.iter().zip(stored).any(|(a, b)| *a as u64 != *b) {
        return declined("coordinates of another shape than the data");
    }
    Ok(())
}

/// A window of the dataset a key names, or of `default` where the key is
/// empty, read as stored (`H5ArrayMixin.read_array`).
pub fn keyed_window(
    file: &File,
    key: &str,
    default: &str,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let path = if key.is_empty() { default } else { key };
    let data = file
        .obj(path)?
        .ok_or_else(|| Decline::new("no dataset at the key"))?;
    if dtype_of(&data)? != *dtype {
        return declined("data of another dtype");
    }
    let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
    read::stored_window(file, ds, info, windows, out)
}

/// Every kernel.
pub const KERNELS: &[&dyn Kernel] = &[
    &dasdae::DASDAE,
    &prodml::PRODML,
    &prodml::PRODML_FLAT,
    &febus::FEBUS,
    &febus::FEBUS_BSL,
    &febus::FEBUS_MTX,
    &febus::FEBUS_T1,
    &terra15::TERRA15,
    &optodas::OPTODAS,
    &silixa::SILIXA_H5,
    &silixa::SILIXA_CARINA,
    &silixa::SILIXA_IDAS2,
    &sac::SAC,
    &mseed::MSEED,
    &tdms::TDMS,
    &segy::SEGY,
    &ap_sensing::AP_SENSING,
    &neubrex::NEUBREX_DAS,
    &neubrex::NEUBREX_RFS,
    &gdr::GDR,
    &odh4::ODH4,
    &nokia::NOKIA_H5,
    &h5simple::H5SIMPLE,
    &dashdf5::DASHDF5,
];

/// The kernel standing for a dascore format and version.
pub fn kernel(format: &str, version: &str) -> Option<&'static dyn Kernel> {
    KERNELS.iter().copied().find(|k| {
        k.stands_for()
            .iter()
            .any(|(f, v)| f.eq_ignore_ascii_case(format) && *v == version)
    })
}

/// A file a fill reads, opened at most once each way while it is held: as
/// bytes, for plain reads by the offsets its sources record, with its stat
/// then; and parsed, for its kernel, once it parses. And why its kernel's
/// last read of it failed, until asked.
#[derive(Default)]
struct Opened {
    plain: OnceLock<Option<(std::fs::File, Stat, Option<Identity>)>>,
    parsed: OnceLock<Arc<File>>,
    failed: Mutex<Option<Failure>>,
}

/// Why a kernel did not read a stored array: its file could not be opened,
/// or the kernel declined it.
#[derive(Debug)]
pub enum Failure {
    Io(std::io::Error),
    Declined(String),
}

/// The most files a fill holds open; the one used longest ago is let go
/// for another, and opened again if it is read again.
const HELD_FILES: usize = 64;

/// The files a fill holds, each with when it was last asked for.
#[derive(Default)]
struct Held {
    files: HashMap<PathBuf, (Arc<Opened>, u64)>,
    clock: u64,
}

impl Held {
    /// The file at a path, held from now on, opened or not.
    fn get(&mut self, path: &Path) -> Arc<Opened> {
        self.clock += 1;
        let now = self.clock;
        if let Some((found, used)) = self.files.get_mut(path) {
            *used = now;
            return found.clone();
        }
        let made = Arc::new(Opened::default());
        self.put(path, made.clone());
        made
    }

    /// Hold a file at a path, in place of any held there; the one used
    /// longest ago is let go where as many as may be are held.
    fn put(&mut self, path: &Path, opened: Arc<Opened>) {
        self.clock += 1;
        if !self.files.contains_key(path) && self.files.len() >= HELD_FILES {
            let oldest = self.files.iter().min_by_key(|(_, (_, used))| *used);
            if let Some(path) = oldest.map(|(p, _)| p.clone()) {
                self.files.remove(&path);
            }
        }
        self.files.insert(path.to_path_buf(), (opened, self.clock));
    }
}

/// The kernels a fill may read stored members with, and the files they
/// opened.
#[derive(Default)]
pub struct Natives {
    /// The (format, version) pairs read natively, uppercased formats.
    pub formats: Vec<(String, String)>,
    held: Mutex<Held>,
}

impl Natives {
    pub fn new(formats: Vec<(String, String)>) -> Natives {
        Natives {
            formats,
            held: Mutex::default(),
        }
    }

    /// Hold an open file, so a read reuses it: in place of any held at its
    /// path, which may be older.
    pub fn hold(&self, file: Arc<File>) {
        let opened = Opened::default();
        opened.parsed.get_or_init(|| file.clone());
        locked(&self.held).put(&file.path, Arc::new(opened));
    }

    /// Why the last read of a stored array at a path failed, if it did and
    /// the file is still held; asked once.
    pub fn failure(&self, path: &Path) -> Option<Failure> {
        let opened = locked(&self.held).files.get(path)?.0.clone();
        locked(&opened.failed).take()
    }

    /// The fill's file at a path, opened or not.
    fn opened(&self, path: &Path) -> Arc<Opened> {
        locked(&self.held).get(path)
    }

    /// The file parsed: opened again where it failed to open or parse
    /// before, as that may pass (a descriptor limit, a file being written).
    fn file(&self, path: &Path) -> std::result::Result<Arc<File>, Failure> {
        let opened = self.opened(path);
        if let Some(file) = opened.parsed.get() {
            return Ok(file.clone());
        }
        let file = match File::open(path) {
            Ok(Some(file)) => file,
            Ok(None) => match std::fs::File::open(path) {
                Err(error) => return Err(Failure::Io(error)),
                Ok(_) => return Err(Failure::Declined("dascore's to open".into())),
            },
            Err(why) => return Err(Failure::Declined(why.0)),
        };
        Ok(opened.parsed.get_or_init(|| Arc::new(file)).clone())
    }

    /// Read a window by the byte offsets its source records, or the engine
    /// found where it records none, with no parse: false where there are
    /// none, or the file is not the one they were recorded in, before the
    /// reads or after (nothing locks the file).
    fn plain(
        &self,
        stored: &Stored,
        windows: &[(u64, u64)],
        extent: &[u64],
        out: &mut [u8],
    ) -> bool {
        let (layout, stat, identity) = match (&stored.layout, stored.stat, &stored.plain) {
            (Some(layout), Some(stat), _) => (layout, stat, None),
            (None, _, Some(found)) => (&found.layout, found.stat, Some(found.identity)),
            _ => return false,
        };
        let path = Path::new(&*stored.path);
        let opened = self.opened(path);
        let held = opened.plain.get_or_init(|| {
            let raw = std::fs::File::open(path).ok()?;
            let (found, identity) = (stat_of_open(&raw)?, identity_of_open(&raw));
            Some((raw, found, identity))
        });
        let Some((raw, found, held_identity)) = held else {
            return false;
        };
        let same = |now: Option<Stat>, now_identity: Option<Identity>| {
            now == Some(stat) && identity.is_none_or(|i| now_identity == Some(i))
        };
        let item = stored.dtype.dtype.itemsize();
        let read_at = |buf: &mut [u8], at: u64| read_exact_at(raw, buf, at);
        same(Some(*found), *held_identity)
            && read::by_offsets(read_at, layout, extent, windows, item, out).is_ok()
            && same(stat_of_open(raw), identity_of_open(raw))
    }

    fn kernel_of(&self, stored: &Stored) -> Option<&'static dyn Kernel> {
        let format = stored.format.to_uppercase();
        let ours = self
            .formats
            .iter()
            .any(|(f, v)| *f == format && **v == *stored.version);
        ours.then(|| kernel(&format, &stored.version)).flatten()
    }
}

impl Readers for Natives {
    fn claims(&self, stored: &Stored) -> bool {
        self.kernel_of(stored).is_some()
    }

    fn read(
        &self,
        stored: &Stored,
        windows: &[(i64, i64)],
        extent: &[i64],
        out: &mut [u8],
    ) -> bool {
        let Some(kernel) = self.kernel_of(stored) else {
            return false;
        };
        let windows: Vec<(u64, u64)> = windows
            .iter()
            .map(|(a, z)| (*a as u64, *z as u64))
            .collect();
        let extent: Vec<u64> = extent.iter().map(|&n| n as u64).collect();
        let path = Path::new(&*stored.path);
        let parsed = |out: &mut [u8]| -> std::result::Result<(), Failure> {
            let file = self.file(path)?;
            // the file a patch's metadata were read from, or none
            if stored.stat.is_some_and(|s| s != file.stat) {
                return Err(Failure::Declined("a file changed since it was read".into()));
            }
            let read = kernel.read(&file, &stored.key, &windows, &stored.dtype, out);
            read.map_err(|why| Failure::Declined(why.0))
        };
        let done = self.plain(stored, &windows, &extent, out) || {
            let failed = parsed(out).err();
            let read = failed.is_none();
            *locked(&self.opened(path).failed) = failed;
            read
        };
        if done {
            READS.fetch_add(1, Ordering::Relaxed);
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime};

    use super::*;
    use crate::lazy::source::{OnChange, stat_of};
    use crate::values::DType;

    #[test]
    fn kernel_selection_matches_both_format_and_version() {
        for (format, version, name) in [
            ("sEgY", "2.1", "segy"),
            ("DaSdAe", "1", "dasdae"),
            ("DASDAE", "2", "dasdae"),
        ] {
            assert_eq!(kernel(format, version).unwrap().name(), name);
        }
        assert!(kernel("segy", "unsupported").is_none());
        assert!(kernel("unknown", "2.1").is_none());
        assert!(kernel("segy", "2.1 ").is_none());
    }

    #[test]
    fn readers_reuse_parsed_and_explicitly_held_files() {
        let held = Arc::new(h5::layout_fixture());
        let path = &held.path;
        let readers = Natives::default();
        let file = readers.file(path).unwrap();
        assert!(Arc::ptr_eq(&file, &readers.file(path).unwrap()));

        let readers = Natives::default();
        readers.hold(held.clone());
        assert!(Arc::ptr_eq(&held, &readers.file(path).unwrap()));
    }

    #[test]
    fn parsed_reads_require_supported_formats_and_matching_stats() {
        let file = h5::layout_fixture();
        let data = file.obj("/rows").unwrap().unwrap();
        let mut stored = Stored {
            path: file.path.to_str().unwrap().into(),
            format: "H5Simple".into(),
            version: "1".into(),
            key: "/rows".into(),
            origin_id: "".into(),
            dtype: dtype_of(&data).unwrap(),
            layout: None,
            stat: Some(file.stat),
            on_change: OnChange::Refuse,
            plain: None,
        };
        for formats in [
            vec![],
            vec![("SEGY".into(), "1".into())],
            vec![("H5SIMPLE".into(), "2".into())],
        ] {
            assert!(!Natives::new(formats).claims(&stored));
        }
        let readers = Natives::new(vec![("H5SIMPLE".into(), "1".into())]);
        assert!(readers.claims(&stored));
        let mut out = [0u8; 4];
        assert!(readers.read(&stored, &[(1, 2), (1, 3)], &[4, 5], &mut out));
        assert_eq!(out, [6, 0, 7, 0]);

        stored.stat.as_mut().unwrap().size += 1;
        out.fill(0xbb);
        assert!(!readers.read(&stored, &[(1, 2), (1, 3)], &[4, 5], &mut out));
        assert_eq!(out, [0xbb; 4]);
        // why, asked once
        let path = Path::new(&*stored.path);
        let why = "a file changed since it was read";
        assert!(matches!(readers.failure(path), Some(Failure::Declined(w)) if w == why));
        assert!(readers.failure(path).is_none());
        // a file that is not there, whose error is kept
        stored.path = format!("{}.missing", stored.path).into();
        assert!(!readers.read(&stored, &[(1, 2), (1, 3)], &[4, 5], &mut out));
        let missing = readers.failure(Path::new(&*stored.path));
        assert!(
            matches!(missing, Some(Failure::Io(e)) if e.kind() == std::io::ErrorKind::NotFound)
        );
    }

    #[test]
    fn a_file_held_replaces_one_held_at_its_path() {
        let first = Arc::new(h5::layout_fixture());
        let readers = Natives::default();
        readers.hold(first.clone());
        let second = Arc::new(File::open(&first.path).unwrap().unwrap());
        readers.hold(second.clone());
        assert!(Arc::ptr_eq(&second, &readers.file(&first.path).unwrap()));
    }

    #[test]
    fn held_files_let_the_oldest_go() {
        let mut held = Held::default();
        let path = |i: usize| PathBuf::from(format!("f{i}"));
        let first = held.get(&path(0));
        for i in 1..HELD_FILES {
            held.get(&path(i));
        }
        // asked again, the first is the newest
        assert!(Arc::ptr_eq(&first, &held.get(&path(0))));
        held.get(&path(HELD_FILES));
        assert_eq!(held.files.len(), HELD_FILES);
        assert!(!held.files.contains_key(&path(1)));
        assert!(Arc::ptr_eq(&first, &held.get(&path(0))));
        // one let go is opened again
        let again = held.get(&path(1));
        assert!(!Arc::ptr_eq(&again, &held.get(&path(0))));
        assert_eq!(held.files.len(), HELD_FILES);
    }

    #[test]
    fn plain_reads_need_the_stat_their_source_records() {
        // A file of three rows of two u32 that is not HDF5, so only reads by
        // the offsets its source records find them.
        let dir = std::env::temp_dir().join(format!("dasrust-plain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.bin");
        let rows: Vec<u8> = (0..24).collect();
        std::fs::write(&path, [vec![0xee; 10], rows.clone()].concat()).unwrap();
        let (dtype, big_endian) = DType::parse("<u4").unwrap();
        let stored = Stored {
            path: path.to_str().unwrap().into(),
            format: "PRODML".into(),
            version: "2.1".into(),
            key: "".into(),
            origin_id: "".into(),
            dtype: CoordDType { dtype, big_endian },
            layout: Some(Layout {
                offsets: vec![10],
                chunk_rows: 3,
            }),
            stat: stat_of(&path),
            on_change: OnChange::Refuse,
            plain: None,
        };
        let natives = Natives::new(vec![("PRODML".into(), "2.1".into())]);
        let read = |natives: &Natives| {
            let mut out = vec![0u8; 8];
            natives
                .read(&stored, &[(1, 2), (0, 2)], &[3, 2], &mut out)
                .then_some(out)
        };
        assert_eq!(read(&natives).as_deref(), Some(&rows[8..16]));
        // rewritten in place: the fill holding it open, and the next one,
        // find another stat and read nothing stale
        std::fs::write(&path, vec![0u8; 34]).unwrap();
        let later = SystemTime::UNIX_EPOCH + Duration::from_secs(1);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(later).unwrap();
        assert_eq!(read(&natives), None);
        assert_eq!(read(&Natives::new(natives.formats.clone())), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(
        miri,
        ignore = "Miri's stat states no inode, which tells the files apart"
    )]
    fn found_rows_need_the_file_they_were_found_in() {
        // Rows the engine found are read only from the very file it found
        // them in: another file of the same size and time, or the same file
        // written again with its time put back, is not read by them.
        let dir = std::env::temp_dir().join(format!("dasrust-found-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.bin");
        let rows: Vec<u8> = (0..24).collect();
        std::fs::write(&path, [vec![0xee; 10], rows.clone()].concat()).unwrap();
        let opened = || std::fs::File::open(&path).unwrap();
        let (dtype, big_endian) = DType::parse("<u4").unwrap();
        let stat = stat_of(&path).unwrap();
        let stored = Stored {
            path: path.to_str().unwrap().into(),
            format: "PRODML".into(),
            version: "2.1".into(),
            key: "".into(),
            origin_id: "".into(),
            dtype: CoordDType { dtype, big_endian },
            layout: None,
            stat: None,
            on_change: OnChange::Refuse,
            plain: Some(crate::lazy::source::Plain {
                layout: Layout {
                    offsets: vec![10],
                    chunk_rows: 3,
                },
                stat,
                identity: identity_of_open(&opened()).unwrap(),
            }),
        };
        let formats = vec![("PRODML".to_string(), "2.1".to_string())];
        let read = || {
            let mut out = vec![0u8; 8];
            Natives::new(formats.clone())
                .read(&stored, &[(1, 2), (0, 2)], &[3, 2], &mut out)
                .then_some(out)
        };
        assert_eq!(read().as_deref(), Some(&rows[8..16]));
        let as_found = |file: &std::fs::File| {
            let at = SystemTime::UNIX_EPOCH + Duration::from_nanos(stat.mtime_ns as u64);
            file.set_modified(at).unwrap();
            assert_eq!(stat_of(&path), Some(stat));
        };
        // the same file written in place, its time put back
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        std::io::Write::write_all(&mut &file, &[0x11; 34]).unwrap();
        as_found(&file);
        assert_eq!(read(), None);
        // another file put in its place, at the same size and time
        let other = dir.join("other.bin");
        std::fs::write(&other, [vec![0xee; 10], rows.clone()].concat()).unwrap();
        std::fs::rename(&other, &path).unwrap();
        as_found(&opened());
        assert_eq!(read(), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
