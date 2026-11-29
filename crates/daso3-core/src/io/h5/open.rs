//! An HDF5 file opened as libhdf5 would open it, or declined where it
//! would not.

use std::path::Path;

use hdf5_reader::{Hdf5File, OpenOptions};

use super::{Decline, File, Result};
use crate::io::file::read_exact_at;

/// The bytes every HDF5 file starts with, at offset 0 or past a userblock.
pub const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// The most chunks a plain layout lists (`dascore.utils.hdf5.MAX_LAYOUT_CHUNKS`).
pub const MAX_LAYOUT_CHUNKS: u64 = 1024;

/// Deflate's greatest ratio of inflated to stored bytes. A read of a whole
/// dataset past this many times the file's size makes values the file does
/// not hold (fill values of unwritten storage), and is declined.
const INFLATE: u64 = 1032;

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
