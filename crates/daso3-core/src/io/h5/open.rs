//! An HDF5 file opened as libhdf5 would open it, or declined where it
//! would not, and the objects parsed from it so far.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hdf5_reader::Hdf5File;

use super::tree::Obj;
use super::{Decline, Result};
use crate::lazy::source::{Stat, stat_of};

/// The bytes every HDF5 file this reads starts with.
pub const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// The most chunks a plain layout lists (`dascore.utils.hdf5.MAX_LAYOUT_CHUNKS`).
pub const MAX_LAYOUT_CHUNKS: u64 = 1024;

/// An open file: the parsed file, the same file for plain reads of what its
/// layouts locate, its stat when opened, and its objects parsed so far.
pub struct File {
    pub path: PathBuf,
    pub h5: Hdf5File,
    raw: std::fs::File,
    pub stat: Stat,
    pub(super) objs: Mutex<HashMap<String, Arc<Obj>>>,
}

/// Whether a file starts with the HDF5 signature.
pub fn is_hdf5(path: &Path) -> bool {
    let mut head = [0u8; 8];
    let read = std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head));
    read.is_ok() && &head == SIGNATURE
}

impl File {
    /// Open a file: None when it does not start with the HDF5 signature (a
    /// userblock moves it, and another format may own the start), declined
    /// where libhdf5 would refuse it or this cannot be sure it reads what
    /// libhdf5 would.
    pub fn open(path: &Path) -> Result<Option<File>> {
        let before = stat_of(path);
        if !is_hdf5(path) {
            return Ok(None);
        }
        let h5 = Hdf5File::open(path)?;
        let raw = std::fs::File::open(path).map_err(|e| Decline::new(e.to_string()))?;
        let sb = h5.superblock();
        let size = before.map_or(0, |s| s.size);
        if size < sb.base_address.saturating_add(sb.eof_address) {
            return Err(Decline::new("truncated"));
        }
        // the flags a writer sets are read from version 2 on
        if sb.version >= 2 && sb.consistency_flags != 0 {
            return Err(Decline::new("marked open by a writer"));
        }
        if sb.base_address != 0 {
            return Err(Decline::new("a base address"));
        }
        let Some(stat) = before.filter(|s| Some(*s) == stat_of(path)) else {
            return Err(Decline::new("changed while opened"));
        };
        Ok(Some(File {
            path: path.to_path_buf(),
            h5,
            raw,
            stat,
            objs: Mutex::new(HashMap::new()),
        }))
    }

    /// The undefined address of this file's offset size.
    pub fn undefined(&self) -> u64 {
        let size = self.h5.superblock().offset_size as u32;
        if size >= 8 {
            u64::MAX
        } else {
            (1u64 << (8 * size)) - 1
        }
    }

    /// Read exactly `buf.len()` bytes at `offset`.
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.raw.read_exact_at(buf, offset)
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let mut done = 0;
            while done < buf.len() {
                match self.raw.seek_read(&mut buf[done..], offset + done as u64)? {
                    0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                    n => done += n,
                }
            }
            Ok(())
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Seek, SeekFrom};
            let mut raw = &self.raw;
            raw.seek(SeekFrom::Start(offset))?;
            raw.read_exact(buf)
        }
    }
}
