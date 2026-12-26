//! The native kernels: formats whose metadata and data the engine reads
//! itself, and the reader the lazy fill asks for stored members of them.

pub mod arrow;
pub mod found;
#[cfg(feature = "hdf5")]
pub mod hdf5;
pub mod mseed;
pub mod sac;
pub mod segy;
pub mod tdms;

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use arrow_buffer::Buffer;

use crate::coords::Coord;
use crate::coords::string::StringCoord;
use crate::io::decline::{Decline, Result};
use crate::io::file::{File, read_exact_at};
use crate::io::held::{Held, Parses};
use crate::io::plain;
use crate::lazy::fill::Readers;
use crate::lazy::source::{
    Identity, Stat, Stored, changed, identity_from, identity_of_open, stat_from, stat_of_open,
};
use crate::manager::CoordManager;
use crate::manager::build;
use crate::pool::locked;
use crate::values::CoordDType;
use found::{Ctx, Found};

/// A format the engine reads natively.
pub trait Kernel: Sync {
    /// The kernel's name.
    fn name(&self) -> &'static str;
    /// The dascore (format, version) pairs the kernel stands for.
    fn stands_for(&self) -> &'static [(&'static str, &'static str)];
    /// Whether its patches have keys of its own, as it makes other patches
    /// of a file than dascore's reader, which finds none of them by those.
    fn own_keys(&self) -> bool {
        false
    }
    /// Whether rows of its arrays cost no more read apart than together, as
    /// where a file's parse is kept and its samples are read from there.
    fn rows_apart(&self) -> bool {
        false
    }
    /// Whether records are added to its files as they are read, which leave
    /// the patches there as they are, by the keys they had.
    fn grows(&self) -> bool {
        false
    }
    /// What tells a file's one patch, of these coordinates, from that of
    /// another file of the same size and time, where its key does not: given
    /// as the key to `read`, which declines a file it is not true of.
    fn told_by(&self, _coords: &CoordManager) -> Option<String> {
        None
    }
    /// The patches of a file, as the reader's `get_metadata` describes them;
    /// DASDAE's own groups are decoded by `dasdae::metadata`.
    fn found(&self, _file: &File, _ctx: &mut Ctx<'_>) -> Result<Found> {
        Err(Decline::new("a kernel read by its own decoder"))
    }
    /// The whole array a key names, where a file in memory holds it in one
    /// stretch, as numbers are held in memory: its samples need no copy.
    fn viewed(&self, _file: &File, _key: &str) -> Option<Buffer> {
        None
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
static DECODED: AtomicUsize = AtomicUsize::new(0);

/// How many windows native kernels have read so far.
pub fn reads() -> usize {
    READS.load(Ordering::Relaxed)
}

/// How many files native kernels have decoded so far.
pub fn decoded() -> usize {
    DECODED.load(Ordering::Relaxed)
}

/// Count a file a kernel decoded.
fn count_decoded() {
    DECODED.fetch_add(1, Ordering::Relaxed);
}

/// A kernel's patches of a file, counted where it decodes them.
pub fn found(kernel: &dyn Kernel, file: &File, ctx: &mut Ctx<'_>) -> Result<Found> {
    let out = kernel.found(file, ctx)?;
    count_decoded();
    Ok(out)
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

/// Every kernel.
pub const KERNELS: &[&dyn Kernel] = &[
    #[cfg(feature = "hdf5")]
    &hdf5::dasdae::DASDAE,
    #[cfg(feature = "hdf5")]
    &hdf5::prodml::PRODML,
    #[cfg(feature = "hdf5")]
    &hdf5::prodml::PRODML_FLAT,
    #[cfg(feature = "hdf5")]
    &hdf5::febus::FEBUS,
    #[cfg(feature = "hdf5")]
    &hdf5::febus::FEBUS_BSL,
    #[cfg(feature = "hdf5")]
    &hdf5::febus::FEBUS_MTX,
    #[cfg(feature = "hdf5")]
    &hdf5::febus::FEBUS_T1,
    #[cfg(feature = "hdf5")]
    &hdf5::terra15::TERRA15,
    #[cfg(feature = "hdf5")]
    &hdf5::optodas::OPTODAS,
    #[cfg(feature = "hdf5")]
    &hdf5::silixa::SILIXA_H5,
    #[cfg(feature = "hdf5")]
    &hdf5::silixa::SILIXA_CARINA,
    #[cfg(feature = "hdf5")]
    &hdf5::silixa::SILIXA_IDAS2,
    &arrow::DASARROW,
    &sac::SAC,
    &mseed::MSEED,
    &tdms::TDMS,
    &segy::SEGY,
    #[cfg(feature = "hdf5")]
    &hdf5::ap_sensing::AP_SENSING,
    #[cfg(feature = "hdf5")]
    &hdf5::neubrex::NEUBREX_DAS,
    #[cfg(feature = "hdf5")]
    &hdf5::neubrex::NEUBREX_RFS,
    #[cfg(feature = "hdf5")]
    &hdf5::gdr::GDR,
    #[cfg(feature = "hdf5")]
    &hdf5::odh4::ODH4,
    #[cfg(feature = "hdf5")]
    &hdf5::nokia::NOKIA_H5,
    #[cfg(feature = "hdf5")]
    &hdf5::h5simple::H5SIMPLE,
    #[cfg(feature = "hdf5")]
    &hdf5::dashdf5::DASHDF5,
];

/// Every dascore constant the kernels hold copies of.
pub fn constants() -> impl Iterator<Item = &'static (&'static str, found::Constant)> {
    const BY_KERNEL: &[&[(&str, found::Constant)]] = &[
        #[cfg(feature = "hdf5")]
        hdf5::prodml::CONSTANTS,
        #[cfg(feature = "hdf5")]
        hdf5::febus::CONSTANTS,
        #[cfg(feature = "hdf5")]
        hdf5::silixa::CONSTANTS,
        tdms::CONSTANTS,
        segy::CONSTANTS,
        #[cfg(feature = "hdf5")]
        hdf5::gdr::CONSTANTS,
        #[cfg(feature = "hdf5")]
        hdf5::odh4::CONSTANTS,
        #[cfg(feature = "hdf5")]
        hdf5::h5simple::CONSTANTS,
        #[cfg(feature = "hdf5")]
        hdf5::dashdf5::CONSTANTS,
    ];
    BY_KERNEL.iter().flat_map(|c| c.iter())
}

/// The kernel standing for a dascore format and version.
pub fn kernel(format: &str, version: &str) -> Option<&'static dyn Kernel> {
    KERNELS.iter().copied().find(|k| {
        k.stands_for()
            .iter()
            .any(|(f, v)| f.eq_ignore_ascii_case(format) && *v == version)
    })
}

/// Whether the kernel of a dascore format and version gives patches keys of
/// its own (`Kernel::own_keys`).
pub fn own_keys(format: &str, version: &str) -> bool {
    kernel(format, version).is_some_and(|k| k.own_keys())
}

/// Whether a file of this format, of the stat `then` when it was read, may
/// only have grown since (`Kernel::grows`): its patches are looked for by
/// their keys.
pub fn grown(format: &str, version: &str, then: Stat, now: Stat) -> bool {
    now.size > then.size && kernel(format, version).is_some_and(|k| k.grows())
}

/// A file a fill reads, opened at most once each way while it is held: as
/// bytes, for plain reads by the offsets its sources record, with its stat
/// then; and parsed, for its kernel, once it parses.
#[derive(Default)]
struct Opened {
    plain: OnceLock<Option<(std::fs::File, Stat, Option<Identity>)>>,
    parsed: OnceLock<Arc<File>>,
}

impl Opened {
    /// A file opened already.
    fn of(file: Arc<File>) -> Arc<Opened> {
        Arc::new(Opened {
            plain: OnceLock::new(),
            parsed: file.into(),
        })
    }
}

/// The decline of a file of another stat than its patch's.
const CHANGED: &str = "a file changed since it was read; read the patch again, one of a spool after \
                       the spool's `update()`";

/// Of a file that holds another patch than the one its index row or its
/// patch was made of, its stat alike.
const SWAPPED: &str = "though its size and time are the same, so a spool's `update()` does not \
                       find it changed; set its time to now, then update the spool";

/// Why a kernel did not read a stored array: its file could not be opened,
/// has grown and holds it no longer, or the kernel declined it.
#[derive(Debug)]
pub enum Failure {
    Io(std::io::Error),
    Changed(crate::error::Error),
    Declined(String),
}

/// The files read last, held open with what their kernels parsed, past the
/// reads and fills that opened them. One that is not the file at its path as
/// it is now is not given; nor is one held that was changed so lately that
/// a write since may not show (`File::settled`).
#[derive(Default)]
pub struct Files(Mutex<Held<Arc<File>>>);

impl Files {
    /// Hold an open file, in place of any held at its path.
    pub fn hold(&self, file: Arc<File>) {
        // one let go is closed, and its parse freed, past the lock
        let _gone = put(&mut locked(&self.0), file);
    }

    /// The file held at a path, while it is still the file there, unchanged;
    /// one in memory always is, its name no path.
    fn held(&self, path: &Path) -> Option<Arc<File>> {
        let file = locked(&self.0).peek(path)?.clone();
        let same = file.on_disk().is_none() || told_at(path) == Some((file.stat, file.identity));
        same.then(|| {
            locked(&self.0).get(path);
            file
        })
    }

    /// The file at a path for one more read of it: the one held there, else
    /// one `open` opens, held from now on. Those asking at once share one,
    /// so it is parsed once.
    pub fn reopened<E>(
        &self,
        path: &Path,
        open: impl FnOnce() -> std::result::Result<File, E>,
    ) -> std::result::Result<Arc<File>, E> {
        if let Some(file) = self.held(path) {
            return Ok(file);
        }
        let file = Arc::new(open()?);
        let mut held = locked(&self.0);
        // one another thread opened meanwhile
        let same =
            |theirs: &&Arc<File>| (theirs.stat, theirs.identity) == (file.stat, file.identity);
        if let Some(theirs) = held.get(path).filter(same) {
            return Ok(theirs.clone());
        }
        let gone = put(&mut held, file.clone());
        drop(held);
        drop(gone);
        Ok(file)
    }

    /// Let go of a file that failed to read, which the next read opens
    /// again, as that may pass.
    pub fn let_go(&self, file: &Arc<File>) {
        let mut held = locked(&self.0);
        if (held.peek(&file.path)).is_some_and(|held| Arc::ptr_eq(held, file)) {
            // (the caller's own keeps it past the lock)
            held.remove(&file.path);
        }
    }
}

/// Hold a file where it is settled, in place of any at its path; what is let
/// go for it.
fn put(held: &mut Held<Arc<File>>, file: Arc<File>) -> Option<Arc<File>> {
    let path = file.path.clone();
    match file.settled {
        true => held.put(&path, file),
        false => held.remove(&path),
    }
}

/// The stat and identity of the file at a path now.
fn told_at(path: &Path) -> Option<(Stat, Option<Identity>)> {
    let meta = std::fs::metadata(path).ok()?;
    let identity = identity_from(&meta);
    Some((stat_from(meta)?, identity))
}

/// The kernels a fill may read stored members with, and the files they
/// opened.
#[derive(Default)]
pub struct Natives {
    /// The (format, version) pairs read natively, uppercased formats.
    pub formats: Vec<(String, String)>,
    held: Mutex<Held<Arc<Opened>>>,
    /// Where the parses of its files are held past it.
    parses: Option<&'static Parses>,
    /// Where its files are.
    files: Option<Arc<Files>>,
}

impl Natives {
    pub fn new(formats: Vec<(String, String)>) -> Natives {
        Natives {
            formats,
            ..Natives::default()
        }
    }

    /// The kernels of one fill of many, which share what they parse of a
    /// file through `parses`.
    pub fn sharing(formats: Vec<(String, String)>, parses: &'static Parses) -> Natives {
        Natives {
            parses: Some(parses),
            ..Natives::new(formats)
        }
    }

    /// The kernels of one fill, which takes the files held in `files`, and
    /// holds there those it opens.
    pub fn over(formats: Vec<(String, String)>, files: Arc<Files>) -> Natives {
        Natives {
            files: Some(files),
            ..Natives::new(formats)
        }
    }

    /// Hold an open file, so a read reuses it: in place of any held at its
    /// path, which may be older.
    pub fn hold(&self, file: Arc<File>) {
        locked(&self.held).put(&file.path.clone(), Opened::of(file));
    }

    /// The fill's file at a path, opened or not.
    fn opened(&self, path: &Path) -> Arc<Opened> {
        let mut held = locked(&self.held);
        if let Some(found) = held.get(path) {
            return found.clone();
        }
        let made = Arc::new(Opened::default());
        held.put(path, made.clone());
        made
    }

    /// The file parsed: opened again where it failed to open or parse
    /// before, as that may pass (a descriptor limit, a file being written).
    fn file(&self, path: &Path) -> std::result::Result<Arc<File>, Failure> {
        let opened = self.opened(path);
        if let Some(file) = opened.parsed.get() {
            return Ok(file.clone());
        }
        let open = || {
            let file = match self.parses {
                Some(parses) => parses.open(path),
                None => File::open(path),
            };
            match file {
                Ok(Some(file)) => Ok(file),
                Ok(None) => match std::fs::File::open(path) {
                    Err(error) => Err(Failure::Io(error)),
                    Ok(_) => Err(Failure::Declined("dascore's to open".into())),
                },
                Err(why) => Err(Failure::Declined(why.0)),
            }
        };
        let file = match &self.files {
            Some(files) => files.reopened(path, open)?,
            None => Arc::new(open()?),
        };
        Ok(opened.parsed.get_or_init(|| file).clone())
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
            && plain::by_offsets(read_at, layout, extent, windows, item, out).is_ok()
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

    /// `Readers::read`, or why it read nothing.
    pub fn attempt(
        &self,
        stored: &Stored,
        windows: &[(i64, i64)],
        extent: &[i64],
        out: &mut [u8],
    ) -> std::result::Result<(), Failure> {
        let Some(kernel) = self.kernel_of(stored) else {
            return Err(Failure::Declined("no native reader reads it".into()));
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
            let (format, version) = (&stored.format, &stored.version);
            let since = stored.stat.filter(|&then| then != file.stat);
            if since.is_some_and(|then| !grown(format, version, then, file.stat)) {
                return Err(Failure::Declined(CHANGED.into()));
            }
            let read = kernel.read(&file, &stored.key, &windows, &stored.dtype, out);
            read.map_err(|why| {
                if let Some(parses) = self.parses {
                    parses.forget(path);
                }
                if let Some(files) = &self.files {
                    files.let_go(&file);
                }
                match since {
                    Some(_) => Failure::Changed(changed(path.display(), Some(file.stat))),
                    None => Failure::Declined(why.0),
                }
            })
        };
        if !self.plain(stored, &windows, &extent, out) {
            parsed(out)?;
        }
        READS.fetch_add(1, Ordering::Relaxed);
        Ok(())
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
        self.attempt(stored, windows, extent, out).is_ok()
    }

    fn rows_apart(&self, stored: &Stored) -> bool {
        self.kernel_of(stored).is_some_and(|k| k.rows_apart())
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime};

    use super::*;

    #[test]
    fn kernel_selection_matches_both_format_and_version() {
        assert_eq!(kernel("sEgY", "2.1").unwrap().name(), "segy");
        assert!(kernel("segy", "unsupported").is_none());
        assert!(kernel("unknown", "2.1").is_none());
        assert!(kernel("segy", "2.1 ").is_none());
    }

    /// The file at a path, opened a minute from now: no test sets when a
    /// file last changed.
    fn opened_later(path: &Path) -> File {
        let later = SystemTime::now() + Duration::from_secs(60);
        File::open_at(path, || later).unwrap().unwrap()
    }

    #[test]
    fn a_file_just_written_is_held_for_one_fill() {
        let dir = crate::tempdir::Dir::new("written");
        let path = dir.path().join("rows.bin");
        std::fs::write(&path, [1u8; 8]).unwrap();
        let files = Arc::new(Files::default());
        let fill = || Natives::over(vec![], files.clone());
        let (one, next) = (fill(), fill());
        let first = one.file(&path).unwrap();
        // a write in the same tick of the clock would not show, so the next
        // fill opens it again; this one goes on with its own
        assert!(!Arc::ptr_eq(&first, &next.file(&path).unwrap()));
        assert!(Arc::ptr_eq(&first, &one.file(&path).unwrap()));
        // one changed long before is held on, till it is another
        let settled = Arc::new(opened_later(&path));
        files.hold(settled.clone());
        assert!(Arc::ptr_eq(&settled, &fill().file(&path).unwrap()));
        std::fs::write(&path, [2u8; 16]).unwrap();
        assert_eq!(fill().file(&path).unwrap().stat.size, 16);
        // nor does one read before take the place of the file there now
        files.hold(settled);
        assert_eq!(fill().file(&path).unwrap().stat.size, 16);
        files.hold(first);
        assert!(locked(&files.0).peek(&path).is_none());
    }

    #[test]
    fn a_file_unchanged_is_opened_once() {
        let dir = crate::tempdir::Dir::new("reopened");
        let path = dir.path().join("rows.bin");
        std::fs::write(&path, [1u8; 8]).unwrap();
        let readers = Files::default();
        let open = || Ok::<_, ()>(opened_later(&path));
        let first = std::thread::scope(|s| {
            let asked: Vec<_> = (0..8)
                .map(|_| s.spawn(|| readers.reopened(&path, open).unwrap()))
                .collect();
            let files: Vec<_> = asked.into_iter().map(|t| t.join().unwrap()).collect();
            assert!(files.iter().all(|file| Arc::ptr_eq(file, &files[0])));
            files[0].clone()
        });
        let unopened = || Err("opened again");
        let again = readers.reopened(&path, unopened).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        // one that failed to read, or changed, is
        readers.let_go(&first);
        let second = readers.reopened(&path, open).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        readers.let_go(&first);
        assert!(readers.reopened(&path, unopened).is_ok());
        std::fs::write(&path, [2u8; 16]).unwrap();
        assert!(readers.reopened(&path, unopened).is_err());
        let third = readers.reopened(&path, open).unwrap();
        assert_eq!(third.stat.size, 16);
    }

    #[test]
    fn kernels_keep_their_order() {
        const BYTES: [&str; 5] = ["arrow", "sac", "mseed", "tdms", "segy"];
        let present = |name: &&str| cfg!(feature = "hdf5") || BYTES.contains(name);
        let kernels = [
            "dasdae",
            "prodml",
            "prodml_flat",
            "febus",
            "febus_bsl_h5",
            "febus_mtx_h5",
            "febus_t1",
            "terra15",
            "optodas",
            "silixa_h5",
            "silixa_carina",
            "silixa_idas2",
            "arrow",
            "sac",
            "mseed",
            "tdms",
            "segy",
            "ap_sensing",
            "neubrex_das",
            "neubrex_rfs",
            "gdr",
            "odh4",
            "nokia_h5",
            "h5simple",
            "dashdf5",
        ];
        let listed: Vec<_> = KERNELS.iter().map(|k| k.name()).collect();
        assert_eq!(
            listed,
            kernels.into_iter().filter(present).collect::<Vec<_>>()
        );
        let groups = [
            "prodml", "febus", "silixa", "tdms", "segy", "gdr", "odh4", "h5simple", "dashdf5",
        ];
        let mut held: Vec<_> = constants()
            .map(|(name, _)| name.split('.').next().unwrap())
            .collect();
        held.dedup();
        assert_eq!(held, groups.into_iter().filter(present).collect::<Vec<_>>());
    }
}
