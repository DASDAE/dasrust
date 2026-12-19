//! The native kernels: formats whose metadata and data the engine reads
//! itself, and the reader the lazy fill asks for stored members of them.

pub mod found;
#[cfg(feature = "hdf5")]
pub mod hdf5;
pub mod mseed;
pub mod sac;
pub mod segy;
pub mod tdms;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::coords::Coord;
use crate::coords::string::StringCoord;
use crate::io::decline::{Decline, Result};
use crate::io::file::{File, read_exact_at};
use crate::io::plain;
use crate::lazy::fill::Readers;
use crate::lazy::source::{Identity, Stat, Stored, identity_of_open, stat_of_open};
use crate::manager::CoordManager;
use crate::manager::build::{Form, Input, get_coord_manager};
use crate::pool::locked;
use crate::values::{CoordDType, DType, Store};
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
    let inputs: Vec<Input> = coords
        .into_iter()
        .map(|(name, on, made)| {
            let coord = made;
            let form = match on {
                None => Form::Simple,
                Some(dim) => Form::Nested {
                    dims: vec![dim.into()],
                    shape: coord.shape().to_vec(),
                },
            };
            Input {
                name: name.into(),
                form,
                coord: Some(coord),
            }
        })
        .collect();
    let dims = dims.iter().map(|d| d.as_ref().to_string()).collect();
    Ok(get_coord_manager(&inputs, Some(dims), None, &[], limit)?)
}

/// Text labels as numpy holds a tuple of them (`<U{n}`, at least one
/// character wide), as a coordinate.
pub fn text_coord(labels: &[String]) -> Result<Coord> {
    let width = labels
        .iter()
        .map(|l| l.chars().count())
        .max()
        .unwrap_or(0)
        .max(1);
    let mut bytes = Vec::with_capacity(labels.len() * width * 4);
    for label in labels {
        let mut count = 0;
        for c in label.chars() {
            bytes.extend_from_slice(&u32::from(c).to_le_bytes());
            count += 1;
        }
        bytes.extend(std::iter::repeat_n(0u8, (width - count) * 4));
    }
    let store = Store::new(DType::Str(width), false, vec![labels.len()], bytes);
    Ok(Coord::Text(Arc::new(StringCoord::new(Arc::new(store))?)))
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

/// A file a fill reads, opened at most once each way while it is held: as
/// bytes, for plain reads by the offsets its sources record, with its stat
/// then; and parsed, for its kernel.
#[derive(Default)]
struct Opened {
    plain: OnceLock<Option<(std::fs::File, Stat, Option<Identity>)>>,
    parsed: OnceLock<Result<Arc<File>>>,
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
        if self.files.len() >= HELD_FILES {
            let oldest = self.files.iter().min_by_key(|(_, (_, used))| *used);
            if let Some(path) = oldest.map(|(p, _)| p.clone()) {
                self.files.remove(&path);
            }
        }
        let made = Arc::new(Opened::default());
        self.files.insert(path.to_path_buf(), (made.clone(), now));
        made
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

    /// Hold an open file, so a read reuses it.
    pub fn hold(&self, file: Arc<File>) {
        let path = file.path.clone();
        self.opened(&path).parsed.get_or_init(|| Ok(file));
    }

    /// The fill's file at a path, opened or not.
    fn opened(&self, path: &Path) -> Arc<Opened> {
        locked(&self.held).get(path)
    }

    fn file(&self, path: &Path) -> Result<Arc<File>> {
        let parse = || {
            let file = File::open(path)?.ok_or_else(|| Decline::new("dascore's to open"))?;
            Ok(Arc::new(file))
        };
        self.opened(path).parsed.get_or_init(parse).clone()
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
        let parsed = |out: &mut [u8]| -> Result<()> {
            let file = self.file(Path::new(&*stored.path))?;
            // the file a patch's metadata were read from, or none
            if stored.stat.is_some_and(|s| s != file.stat) {
                return Err(Decline::new("a file changed since it was read"));
            }
            kernel.read(&file, &stored.key, &windows, &stored.dtype, out)
        };
        let done = self.plain(stored, &windows, &extent, out) || parsed(out).is_ok();
        if done {
            READS.fetch_add(1, Ordering::Relaxed);
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_selection_matches_both_format_and_version() {
        assert_eq!(kernel("sEgY", "2.1").unwrap().name(), "segy");
        assert!(kernel("segy", "unsupported").is_none());
        assert!(kernel("unknown", "2.1").is_none());
        assert!(kernel("segy", "2.1 ").is_none());
    }

    #[test]
    fn kernels_keep_their_order() {
        const BYTES: [&str; 4] = ["sac", "mseed", "tdms", "segy"];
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
}
