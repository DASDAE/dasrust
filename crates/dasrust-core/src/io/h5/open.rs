//! An HDF5 file opened as libhdf5 would open it, or declined where it
//! would not.

use std::path::Path;

use hdf5_reader::{Hdf5File, OpenOptions};

use super::{Decline, File, INFLATE, Result};
use crate::io::file::read_exact_at;

/// The bytes every HDF5 file starts with, at offset 0 or past a userblock.
pub const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// The most chunks a plain layout lists (`dascore.utils.hdf5.MAX_LAYOUT_CHUNKS`).
pub const MAX_LAYOUT_CHUNKS: u64 = 1024;

/// Where libhdf5 finds the signature in a file of `size` bytes: at offset
/// 0, or at the first power of two from 512 on that holds it; None where
/// no place does.
pub fn signed_at(raw: &std::fs::File, size: u64) -> Option<u64> {
    let places = std::iter::once(0).chain((9..64).map(|n| 1u64 << n));
    places
        .take_while(|at| at.saturating_add(SIGNATURE.len() as u64) <= size)
        .find(|&at| {
            let mut head = [0u8; 8];
            read_exact_at(raw, &mut head, at).is_ok() && &head == SIGNATURE
        })
}

/// The file parsed as HDF5, from its bytes where it was read whole, else
/// from the file; declined where libhdf5 would refuse it or this cannot be
/// sure it reads what libhdf5 would.
pub fn opened(path: &Path, size: u64, whole: Option<Vec<u8>>) -> Result<Hdf5File> {
    // a whole dataset read past what the file could hold makes values it
    // does not hold (fill values of unwritten storage), and is declined
    let options = OpenOptions {
        max_read_bytes: usize::try_from(size.saturating_mul(INFLATE)).unwrap_or(usize::MAX),
        ..OpenOptions::default()
    };
    let h5 = match whole {
        // a file this small holds few chunks to keep decoded
        Some(bytes) => Hdf5File::from_vec_with_options(
            bytes,
            OpenOptions {
                chunk_cache_slots: 16,
                ..options
            },
        )?,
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
            let raw = std::fs::File::open(&path).unwrap();
            assert_eq!(signed_at(&raw, bytes.len() as u64), expected);
            assert_eq!(signed_at(&raw, bytes.len() as u64 - 1), None);
        }
    }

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
}
