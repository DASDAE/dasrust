//! A file the native readers read: its bytes and its stat when opened,
//! where it is an HDF5 file its structure as h5py shows it, and what a
//! kernel parsed of it, kept while the file is held.
//!
//! A build without the `hdf5` feature reads no file as HDF5: one starting
//! with the signature is declined at open, so it is dascore's.

use std::any::{Any, TypeId};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use arrow_buffer::Buffer;

use super::decline::{Decline, Result};
#[cfg(feature = "hdf5")]
use super::h5::open::Structure;
use super::held::{Parses, settled};
use crate::lazy::source::{Identity, Stat, identity_of_open, stat_of};

/// The bytes every HDF5 file starts with, at offset 0 or past a userblock.
pub const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// Where a file's bytes are.
pub(super) enum Raw {
    Disk(std::fs::File),
    Memory(Buffer),
}

impl Raw {
    /// Read exactly `buf.len()` bytes at `offset`.
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        match self {
            Raw::Disk(raw) => read_exact_at(raw, buf, offset),
            Raw::Memory(bytes) => {
                let from = usize::try_from(offset).map_or(bytes.len(), |at| at.min(bytes.len()));
                (&bytes[from..]).read_exact(buf)
            }
        }
    }
}

/// Where libhdf5 finds the signature in a file of `size` bytes: at offset
/// 0, or at the first power of two from 512 on that holds it; None where
/// no place does.
fn signed_at(raw: &Raw, size: u64) -> Option<u64> {
    let places = std::iter::once(0).chain((9..64).map(|n| 1u64 << n));
    places
        .take_while(|at| at.saturating_add(SIGNATURE.len() as u64) <= size)
        .find(|&at| {
            let mut head = [0u8; 8];
            raw.read_at(&mut head, at).is_ok() && &head == SIGNATURE
        })
}

/// What a kernel parsed of a file, by its type.
type Made = Arc<dyn Any + Send + Sync>;

/// What a kernel parsed of a file, of the type it parsed to, as `Parses`
/// holds it.
pub(super) type Parse = (TypeId, Made);

static PARSES: AtomicUsize = AtomicUsize::new(0);

/// How many times kernels have parsed a file through `File::parsed`.
pub fn parses() -> usize {
    PARSES.load(Ordering::Relaxed)
}

/// An open file, its HDF5 structure where it is HDF5, and the one parse a
/// kernel keeps of it.
pub struct File {
    pub path: PathBuf,
    pub stat: Stat,
    /// The file opened, told from another of its stat; None where the
    /// platform states none.
    pub identity: Option<Identity>,
    /// Whether a write since it was opened shows by its time (`settled`).
    pub(super) settled: bool,
    raw: Raw,
    pub(super) h5: Option<Structure>,
    canonical: OnceLock<String>,
    parsed: OnceLock<(TypeId, Result<Made>)>,
    /// What holds the parse once it is made.
    parses: Option<&'static Parses>,
}

impl File {
    /// Open a file: as HDF5 where it starts with the signature (declined
    /// where libhdf5 would refuse it, this cannot be sure it reads what
    /// libhdf5 would, or the build reads no HDF5), as bytes where libhdf5
    /// finds no signature at all.
    /// None where it finds one past a userblock (h5py opens that file, so
    /// it is dascore's), or the file cannot be opened.
    pub fn open(path: &Path) -> Result<Option<File>> {
        File::open_at(path, SystemTime::now)
    }

    /// `open`, at this time by the system's clock, asked once there is a
    /// file: WebAssembly in a browser has neither. A file written to while it
    /// is opened is opened once more.
    pub(super) fn open_at(path: &Path, now: impl Fn() -> SystemTime) -> Result<Option<File>> {
        let mut again = true;
        loop {
            let before = stat_of(path);
            let Ok(raw) = std::fs::File::open(path) else {
                return Ok(None);
            };
            let now = now();
            let stat = before.unwrap_or_default();
            let identity = identity_of_open(&raw);
            let file = File::of(path, Raw::Disk(raw), stat, identity)?;
            if file.is_none() || (before.is_some() && before == stat_of(path)) {
                return Ok(file.map(|file| File {
                    settled: settled(stat, identity, now),
                    ..file
                }));
            }
            if !std::mem::take(&mut again) {
                return Err(Decline::new("changed while opened"));
            }
        }
    }

    /// The file these bytes are, under a name that is no path to it: opened
    /// as `open` opens one on disk, the bytes not copied.
    pub fn of_bytes(name: &str, bytes: Vec<u8>) -> Result<Option<File>> {
        let stat = Stat {
            size: bytes.len() as u64,
            ..Stat::default()
        };
        let raw = Raw::Memory(Buffer::from_vec(bytes));
        File::of(Path::new(name), raw, stat, None)
    }

    fn of(path: &Path, raw: Raw, stat: Stat, identity: Option<Identity>) -> Result<Option<File>> {
        let h5 = match signed_at(&raw, stat.size) {
            None => None,
            Some(0) => Some(Structure::open(path, &raw, stat.size)?),
            Some(_) => return Ok(None),
        };
        Ok(Some(File {
            path: path.to_path_buf(),
            stat,
            identity,
            settled: true,
            raw,
            h5,
            canonical: OnceLock::new(),
            parsed: OnceLock::new(),
            parses: None,
        }))
    }

    /// The file with what a kernel parsed of it before.
    pub(super) fn with_parse(self, (kind, made): Parse) -> File {
        File {
            parsed: (kind, Ok(made)).into(),
            ..self
        }
    }

    /// The file, whose parse is held by `parses` once a kernel makes it.
    pub(super) fn kept_by(self, parses: &'static Parses) -> File {
        File {
            parses: Some(parses),
            ..self
        }
    }

    /// The file's stat on disk; None for one in memory, which has none.
    pub fn on_disk(&self) -> Option<Stat> {
        matches!(self.raw, Raw::Disk(_)).then_some(self.stat)
    }

    /// What tells the file from every other, and from what it was before a
    /// change; None where the platform does not.
    pub(super) fn told(&self) -> Option<(Stat, Identity)> {
        Some((self.stat, self.identity?))
    }

    /// The one spelling of the file's path its ids are derived from
    /// (`_canonical_path`): absolute, with every link resolved; of a file
    /// in memory, its name.
    pub fn canonical(&self) -> &str {
        self.canonical.get_or_init(|| {
            (self.on_disk())
                .and_then(|_| crate::path::canonical(&self.path).ok())
                .unwrap_or_else(|| self.path.clone())
                .to_string_lossy()
                .into_owned()
        })
    }

    /// Whether the file is HDF5.
    pub fn is_hdf5(&self) -> bool {
        self.h5.is_some()
    }

    /// What `parse` makes of the file, made once while the file is held
    /// and shared by a kernel's scan and its reads, a decline kept too
    /// (reads on other threads wait for it); made afresh each time where
    /// the file holds what another parse made.
    pub fn parsed<T: Any + Send + Sync>(
        &self,
        parse: impl FnOnce(&File) -> Result<T>,
    ) -> Result<Arc<T>> {
        let mut parse = Some(parse);
        let mut run = |file: &File| {
            PARSES.fetch_add(1, Ordering::Relaxed);
            let parse = parse
                .take()
                .expect("run once: into the slot, or for another type");
            parse(file)
        };
        let (kind, held) = self.parsed.get_or_init(|| {
            let made = run(self).map(|t| Arc::new(t) as Made);
            if let (Some(parses), Ok(made)) = (self.parses, &made) {
                parses.keep(self, (TypeId::of::<T>(), made.clone()));
            }
            (TypeId::of::<T>(), made)
        });
        if *kind != TypeId::of::<T>() {
            return run(self).map(Arc::new);
        }
        match held {
            Ok(any) => Ok(any.clone().downcast().expect("the type its id names")),
            Err(e) => Err(e.clone()),
        }
    }

    /// Read exactly `buf.len()` bytes at `offset`.
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        #[cfg(test)]
        tests::note_read_size(buf.len());
        self.raw.read_at(buf, offset)
    }

    /// `len` bytes at `offset` of a file in memory, not copied; None of one
    /// on disk, or past the file's end.
    pub fn viewed(&self, offset: u64, len: u64) -> Option<Buffer> {
        let Raw::Memory(bytes) = &self.raw else {
            return None;
        };
        let (from, len) = (usize::try_from(offset).ok()?, usize::try_from(len).ok()?);
        let inside = from.checked_add(len)? <= bytes.len();
        inside.then(|| bytes.slice_with_length(from, len))
    }
}

/// No file is read as HDF5 in a build without the `hdf5` feature.
#[cfg(not(feature = "hdf5"))]
pub(super) enum Structure {}

#[cfg(not(feature = "hdf5"))]
impl Structure {
    fn open(_path: &Path, _raw: &Raw, _size: u64) -> Result<Structure> {
        Err(Decline::new("an HDF5 file, in a build that reads no HDF5"))
    }
}

/// Read exactly `buf.len()` bytes of a file at `offset`.
pub fn read_exact_at(raw: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        raw.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            match raw.seek_read(&mut buf[done..], offset + done as u64)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                n => done += n,
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut raw = raw;
        raw.seek(SeekFrom::Start(offset))?;
        raw.read_exact(buf)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static MAX_READ_SIZE: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn note_read_size(size: usize) {
        MAX_READ_SIZE.with(|max| max.set(max.get().max(size)));
    }

    /// The largest requested read on this thread while a synchronous read runs.
    pub(crate) fn max_read_size<T>(read: impl FnOnce() -> T) -> (T, usize) {
        MAX_READ_SIZE.with(|max| max.set(0));
        let result = read();
        (result, MAX_READ_SIZE.with(Cell::get))
    }

    #[test]
    fn signatures_require_a_complete_signature_at_an_allowed_offset() {
        let dir = crate::tempdir::Dir::new("h5-signature");
        let path = dir.path().join("signature.h5");
        for (offset, expected) in [
            (0, Some(0)),
            (512, Some(512)),
            (768, None),
            (1024, Some(1024)),
        ] {
            let mut bytes = vec![0; offset + SIGNATURE.len()];
            bytes[offset..].copy_from_slice(SIGNATURE);
            std::fs::write(&path, &bytes).unwrap();
            let raw = Raw::Disk(std::fs::File::open(&path).unwrap());
            assert_eq!(signed_at(&raw, bytes.len() as u64), expected);
            assert_eq!(signed_at(&raw, bytes.len() as u64 - 1), None);
        }
    }

    #[test]
    fn a_file_written_to_while_it_is_opened_is_opened_once_more() {
        let dir = crate::tempdir::Dir::new("written-to");
        let path = dir.path().join("rows.bin");
        let opened = |writes: usize| {
            std::fs::write(&path, [1; 8]).unwrap();
            let calls = Cell::new(0);
            File::open_at(&path, || {
                calls.set(calls.get() + 1);
                if calls.get() <= writes {
                    std::fs::write(&path, vec![1; 8 + calls.get()]).unwrap();
                }
                SystemTime::now()
            })
        };
        assert_eq!(opened(0).unwrap().unwrap().stat.size, 8);
        assert_eq!(opened(1).unwrap().unwrap().stat.size, 9);
        assert!(opened(2).is_err());
    }

    #[test]
    fn bytes_in_memory_are_read_as_a_files_are() {
        let dir = crate::tempdir::Dir::new("in-memory");
        let path = dir.path().join("bytes");
        std::fs::write(&path, b"abcdef").unwrap();
        let disk = File::open(&path).unwrap().unwrap();
        let memory = File::of_bytes("bytes", b"abcdef".to_vec());
        let memory = memory.unwrap().unwrap();
        for (offset, len) in [(0, 6), (2, 3), (6, 0), (4, 3), (6, 1), (1 << 40, 1)] {
            let read = |file: &File| {
                let mut out = vec![0; len];
                let read = file.read_at(&mut out, offset);
                read.map(|()| out).map_err(|why| why.kind())
            };
            assert_eq!(read(&memory), read(&disk), "{len} at {offset}");
        }
    }

    #[cfg(not(feature = "hdf5"))]
    #[test]
    fn hdf5_files_are_declined_without_the_hdf5_feature() {
        let dir = crate::tempdir::Dir::new("h5-unread");
        let path = dir.path().join("signed.h5");
        std::fs::write(&path, SIGNATURE).unwrap();
        assert!(File::open(&path).is_err());
    }

    #[test]
    fn a_parse_is_made_once_and_kept() {
        let dir = crate::tempdir::Dir::new("parsed-once");
        let path = dir.path().join("bytes");
        std::fs::write(&path, b"bytes").unwrap();
        let opened = || File::open(&path).unwrap().unwrap();
        let made = AtomicUsize::new(0);
        let count = || made.fetch_add(1, Ordering::Relaxed);
        // threads asking at once wait for the one parse, and share it
        let file = opened();
        let shared: Vec<Arc<u32>> = std::thread::scope(|s| {
            let ask = || {
                file.parsed(|_| {
                    count();
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    Ok(7u32)
                })
            };
            let asked: Vec<_> = (0..8).map(|_| s.spawn(ask)).collect();
            asked
                .into_iter()
                .map(|a| a.join().unwrap().unwrap())
                .collect()
        });
        assert_eq!(made.load(Ordering::Relaxed), 1);
        assert!(
            shared
                .iter()
                .all(|p| Arc::ptr_eq(p, &shared[0]) && **p == 7)
        );
        // another type is parsed afresh each time, and the kept one stays
        for _ in 0..2 {
            let other = file.parsed(|_| {
                count();
                Ok(String::from("other"))
            });
            assert_eq!(*other.unwrap(), "other");
        }
        assert_eq!(made.load(Ordering::Relaxed), 3);
        let kept = file.parsed(|_| -> Result<u32> { unreachable!("kept") });
        assert!(Arc::ptr_eq(&kept.unwrap(), &shared[0]));
        // a decline is kept as a parse is
        let file = opened();
        for _ in 0..2 {
            let declined = file.parsed(|_| -> Result<u32> {
                count();
                Err(Decline::new("refused"))
            });
            assert_eq!(declined.err().map(|d| d.0).as_deref(), Some("refused"));
        }
        assert_eq!(made.load(Ordering::Relaxed), 4);
    }
}
