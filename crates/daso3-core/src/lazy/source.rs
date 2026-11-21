//! Where a member's samples come from: an array stored in a resource, a
//! constant, or memory a live array holds.

use std::path::Path;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use super::error::{Error, Result};
use crate::coords::numeric::CoordDType;
use crate::values::Num;
use crate::values::store::Buffer;

/// A file's modification time and size, as `os.stat` gives them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stat {
    pub mtime_ns: i64,
    pub size: u64,
}

/// A file's stat now, as `os.stat` gives it, or None where it cannot be.
pub fn stat_of(path: &Path) -> Option<Stat> {
    let meta = std::fs::metadata(path).ok()?;
    let since = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(Stat {
        mtime_ns: i64::try_from(since.as_nanos()).ok()?,
        size: meta.len(),
    })
}

/// What a fill does when a stored source's file is not what its metadata
/// were read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnChange {
    /// A patch's own source: the patch no longer describes the file.
    Refuse,
    /// A spool row's member: the reader reads the file as it is now.
    Reread,
}

/// Byte offsets of the stored array's rows, `chunk_rows` rows at each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub offsets: Vec<i64>,
    pub chunk_rows: i64,
}

/// An array a reader reads, named as dascore's `ArraySource` names it.
#[derive(Clone, Debug)]
pub struct Stored {
    pub path: Arc<str>,
    pub format: Arc<str>,
    pub version: Arc<str>,
    pub key: Arc<str>,
    pub origin_id: Arc<str>,
    pub dtype: CoordDType,
    pub layout: Option<Layout>,
    pub stat: Option<Stat>,
    pub on_change: OnChange,
}

/// A constant array: `value`, the Python scalar dascore keeps, in `dtype`.
#[derive(Clone, Debug)]
pub struct Constant {
    pub value: Num,
    pub dtype: CoordDType,
}

/// An array in memory, read in place through its strides.
///
/// The buffer is what a live array holds: read-only there, though its
/// memory may also belong to a writable array elsewhere. A write to it
/// during a fill gives unspecified values in the output, which is numpy's
/// own contract for kernels that run without the interpreter.
#[derive(Clone)]
pub struct Memory {
    buffer: Buffer,
    offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
    pub dtype: CoordDType,
    /// The array's id; empty names it by its contents.
    pub origin_id: Arc<str>,
}

impl std::fmt::Debug for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Memory")
            .field("shape", &self.shape)
            .field("strides", &self.strides)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl Memory {
    /// The array whose first element is `offset` bytes into `buffer`, with
    /// these byte strides; refused where an element would fall outside it.
    pub fn new(
        buffer: Buffer,
        offset: usize,
        shape: Vec<usize>,
        strides: Vec<isize>,
        dtype: CoordDType,
        origin_id: Arc<str>,
    ) -> Result<Memory> {
        let item = dtype.dtype.itemsize() as i128;
        let fits = shape.len() == strides.len() && {
            let (mut low, mut high) = (offset as i128, offset as i128 + item);
            for (&n, &s) in shape.iter().zip(&strides) {
                let reach = (n as i128 - 1) * s as i128;
                if n == 0 {
                    (low, high) = (0, 0);
                    break;
                }
                low += reach.min(0);
                high += reach.max(0);
            }
            low >= 0 && high <= buffer.bytes().len() as i128
        };
        if !fits {
            return Err(Error::parameter(
                "An array in memory falls outside the buffer it is read from.",
            ));
        }
        Ok(Memory {
            buffer,
            offset,
            shape,
            strides,
            dtype,
            origin_id,
        })
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// The address of the element at `index`, which is inside the array.
    pub fn at(&self, index: &[i64]) -> *const u8 {
        let mut offset = self.offset as isize;
        for (i, s) in index.iter().zip(&self.strides) {
            offset += *i as isize * s;
        }
        // SAFETY: `new` checked that every element lies in the buffer.
        unsafe { self.buffer.bytes().as_ptr().offset(offset) }
    }
}

#[derive(Clone, Debug)]
pub enum Source {
    Stored(Stored),
    Constant(Constant),
    Memory(Memory),
}

impl Source {
    /// The dtype the samples are held in.
    pub fn dtype(&self) -> &CoordDType {
        match self {
            Source::Stored(s) => &s.dtype,
            Source::Constant(c) => &c.dtype,
            Source::Memory(m) => &m.dtype,
        }
    }

    pub fn is_constant(&self) -> bool {
        matches!(self, Source::Constant(_))
    }
}
