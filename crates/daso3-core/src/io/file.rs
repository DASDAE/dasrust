//! A file the native readers read: its bytes and its stat when opened, and,
//! where it is an HDF5 file, its structure as h5py shows it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use hdf5_reader::Hdf5File;

use super::h5::tree::Obj;
use super::h5::{Decline, Result, open};
use crate::lazy::source::{Stat, stat_of};

/// The largest file read whole when opened, its structure parsed from
/// memory rather than by a read per object.
const WHOLE_BYTES: u64 = 1 << 18;

/// An open file, and the HDF5 objects parsed from it so far.
pub struct File {
    pub path: PathBuf,
    pub stat: Stat,
    raw: std::fs::File,
    h5: Option<Hdf5File>,
    pub(crate) objs: Mutex<HashMap<String, Arc<Obj>>>,
    canonical: OnceLock<String>,
}

impl File {
    /// Open a file: as HDF5 where it starts with the signature (declined
    /// where libhdf5 would refuse it or this cannot be sure it reads what
    /// libhdf5 would), as bytes where libhdf5 finds no signature at all.
    /// None where it finds one past a userblock (h5py opens that file, so
    /// it is dascore's), or the file cannot be opened.
    pub fn open(path: &Path) -> Result<Option<File>> {
        let before = stat_of(path);
        let Ok(raw) = std::fs::File::open(path) else {
            return Ok(None);
        };
        let size = before.map_or(0, |s| s.size);
        let whole = match size <= WHOLE_BYTES {
            true => {
                let mut bytes = vec![0; size as usize];
                read_exact_at(&raw, &mut bytes, 0).ok().map(|()| bytes)
            }
            false => None,
        };
        let signed = match &whole {
            Some(bytes) => open::signed_at(|buf, at| read_slice(bytes, buf, at), size),
            None => open::signed_at(|buf, at| read_exact_at(&raw, buf, at), size),
        };
        let h5 = match signed {
            None => None,
            Some(0) => Some(open::opened(path, size, whole)?),
            Some(_) => return Ok(None),
        };
        let Some(stat) = before.filter(|s| Some(*s) == stat_of(path)) else {
            return Err(Decline::new("changed while opened"));
        };
        Ok(Some(File {
            path: path.to_path_buf(),
            stat,
            raw,
            h5,
            objs: Mutex::new(HashMap::new()),
            canonical: OnceLock::new(),
        }))
    }

    /// The one spelling of the file's path its ids are derived from
    /// (`_canonical_path`): absolute, with every link resolved.
    pub fn canonical(&self) -> &str {
        self.canonical.get_or_init(|| {
            std::fs::canonicalize(&self.path)
                .unwrap_or_else(|_| self.path.clone())
                .to_string_lossy()
                .into_owned()
        })
    }

    /// Whether the file is HDF5.
    pub fn is_hdf5(&self) -> bool {
        self.h5.is_some()
    }

    /// The parsed HDF5 file, declined for any other file.
    pub fn hdf5(&self) -> Result<&Hdf5File> {
        self.h5.as_ref().ok_or_else(|| Decline::new("not HDF5"))
    }

    /// Read exactly `buf.len()` bytes at `offset`.
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        read_exact_at(&self.raw, buf, offset)
    }
}

/// Read exactly `buf.len()` bytes of a file read whole at `offset`.
fn read_slice(bytes: &[u8], buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    let start = usize::try_from(offset).unwrap_or(usize::MAX);
    let found = bytes
        .get(start..start.saturating_add(buf.len()))
        .ok_or(std::io::ErrorKind::UnexpectedEof)?;
    buf.copy_from_slice(found);
    Ok(())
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
