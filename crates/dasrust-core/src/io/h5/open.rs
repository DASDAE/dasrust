//! An HDF5 file opened as libhdf5 would open it, or declined where it
//! would not.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use arrow_buffer::Buffer;
use hdf5_reader::{Hdf5File, OpenOptions};

use super::{Decline, File, INFLATE, Obj, Result};
use crate::io::file::{Raw, read_exact_at};

/// The most chunks a plain layout lists (`dascore.utils.hdf5.MAX_LAYOUT_CHUNKS`).
pub const MAX_LAYOUT_CHUNKS: u64 = 1024;

/// The largest HDF5 file read whole when opened, its structure parsed from
/// memory rather than by a read per object.
const WHOLE_BYTES: u64 = 1 << 18;

/// An HDF5 file's structure: the file parsed, and its objects parsed so
/// far.
pub struct Structure {
    pub(super) h5: Hdf5File,
    pub(super) objs: Mutex<HashMap<String, Arc<Obj>>>,
}

impl Structure {
    /// The structure of a file of `size` bytes starting with the
    /// signature; declined as `opened` declines it.
    pub(in crate::io) fn open(path: &Path, raw: &Raw, size: u64) -> Result<Structure> {
        let whole = match raw {
            Raw::Disk(raw) => whole(raw, size).map(Buffer::from_vec),
            Raw::Memory(bytes) => Some(bytes.clone()),
        };
        Ok(Structure {
            h5: opened(path, size, whole)?,
            objs: Mutex::default(),
        })
    }
}

/// The bytes of a file small enough to read whole.
fn whole(raw: &std::fs::File, size: u64) -> Option<Vec<u8>> {
    if size > WHOLE_BYTES {
        return None;
    }
    let mut bytes = vec![0; size as usize];
    read_exact_at(raw, &mut bytes, 0).ok().map(|()| bytes)
}

/// The file parsed as HDF5, from its bytes where they are in memory, else
/// from the file; declined where libhdf5 would refuse it or this cannot be
/// sure it reads what libhdf5 would.
pub fn opened(path: &Path, size: u64, whole: Option<Buffer>) -> Result<Hdf5File> {
    // a whole dataset read past what the file could hold makes values it
    // does not hold (fill values of unwritten storage), and is declined
    let mut options = OpenOptions {
        max_read_bytes: usize::try_from(size.saturating_mul(INFLATE)).unwrap_or(usize::MAX),
        ..OpenOptions::default()
    };
    if size <= WHOLE_BYTES {
        // a file this small holds few chunks to keep decoded
        options.chunk_cache_slots = 16;
    }
    let h5 = match whole {
        Some(bytes) => Hdf5File::from_owner(bytes, options)?,
        None => Hdf5File::open_with_options(path, options)?,
    };
    let sb = h5.superblock();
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
    Ok(h5)
}

impl File {
    /// The file's HDF5 structure, declined for a file that is not HDF5.
    pub fn structure(&self) -> Result<&Structure> {
        self.h5.as_ref().ok_or_else(|| Decline::new("not HDF5"))
    }

    /// The parsed HDF5 file, declined for any other file.
    pub fn hdf5(&self) -> Result<&Hdf5File> {
        self.structure().map(|s| &s.h5)
    }

    /// The undefined address of this file's offset size.
    pub fn undefined(&self) -> u64 {
        let size = self
            .hdf5()
            .map_or(8, |h5| h5.superblock().offset_size as u32);
        if size >= 8 {
            u64::MAX
        } else {
            (1u64 << (8 * size)) - 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_files_allow_trailing_bytes_but_decline_truncation() {
        let source = super::super::layout_fixture();
        let original = std::fs::read(&source.path).unwrap();
        let dir = crate::tempdir::Dir::new("h5-length");
        let path = dir.path().join("length.h5");
        for delta in [-1, 0, 1] {
            let mut bytes = original.clone();
            if delta < 0 {
                bytes.pop();
            } else if delta > 0 {
                bytes.push(0);
            }
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(
                File::open(&path).is_ok_and(|file| file.is_some()),
                delta >= 0,
                "length change {delta}"
            );
        }
    }

    #[test]
    fn modern_superblocks_decline_active_writers() {
        let source = super::super::layout_fixture();
        let original = std::fs::read(&source.path).unwrap();
        assert!(original[8] >= 2);
        let checksum_at = 12 + 4 * usize::from(original[9]);
        let dir = crate::tempdir::Dir::new("h5-writer");
        let path = dir.path().join("writer.h5");
        for flags in [0, 1, 4, 5] {
            let mut bytes = original.clone();
            bytes[11] = flags;
            let checksum = hdf5_reader::checksum::jenkins_lookup3(&bytes[..checksum_at]);
            bytes[checksum_at..checksum_at + 4].copy_from_slice(&checksum.to_le_bytes());
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(
                File::open(&path).is_ok_and(|file| file.is_some()),
                flags == 0,
                "consistency flags {flags}"
            );
        }
    }

    #[test]
    fn large_files_stay_out_of_the_whole_file_buffer() {
        let dir = crate::tempdir::Dir::new("whole-file-limit");
        let raw = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(dir.path().join("large"))
            .unwrap();
        let size = 512 * 1024;
        raw.set_len(size).unwrap();
        assert!(whole(&raw, size).is_none());
    }
}
