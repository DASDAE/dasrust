//! Where a member's samples come from: an array stored in a resource, a
//! constant, or memory a live array holds.

use std::any::Any;
use std::path::Path;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use crate::error::{Error, Kind, Result};
use crate::layout::{addressable, reach};
use crate::values::{CoordDType, Num};

/// A file's modification time and size, as `os.stat` gives them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stat {
    pub mtime_ns: i64,
    pub size: u64,
}

/// Whether records may be added to the file of a patch of this format and
/// key, which leave the patch there by that key: the MiniSEED kernel's keys
/// end in a digest, dascore's in the count of samples.
pub fn grows(format: &str, key: &str) -> bool {
    format.eq_ignore_ascii_case("MSEED")
        && key.rsplit(':').next().is_some_and(|end| end.len() == 16)
}

/// Whether such a patch's file, of the stat `then` when it was read, may
/// only have grown since: the patch is looked for by its key.
pub fn grown((format, key): (&str, &str), then: Stat, now: Stat) -> bool {
    now.size > then.size && grows(format, key)
}

/// The refusal of a file that is no longer what its patch was read from, or
/// made from an index's row of it: of another stat `now`, or gone.
pub fn changed(path: impl std::fmt::Display, now: Option<Stat>) -> Error {
    let msg = match now {
        Some(_) => format!(
            "{path} changed after the patch was read from it; read the patch again, one of a \
             spool after the spool's `update()`."
        ),
        None => format!(
            "{path} is gone since the patch was read from it; a spool leaves its patches out \
             after the spool's `update()`."
        ),
    };
    Error::text(Kind::Patch, msg)
}

/// A file's stat now, as `os.stat` gives it, or None where it cannot be.
pub fn stat_of(path: &Path) -> Option<Stat> {
    stat_from(std::fs::metadata(path).ok()?)
}

/// An open file's stat now, as `os.fstat` gives it, or None where it cannot be.
pub fn stat_of_open(file: &std::fs::File) -> Option<Stat> {
    stat_from(file.metadata().ok()?)
}

/// A file's stat from its metadata, as `os.stat` gives it.
pub fn stat_from(meta: std::fs::Metadata) -> Option<Stat> {
    // a time before the epoch is negative, as `st_mtime_ns` gives it
    let mtime_ns = match meta.modified().ok()?.duration_since(UNIX_EPOCH) {
        Ok(after) => i64::try_from(after.as_nanos()).ok()?,
        Err(before) => i64::try_from(before.duration().as_nanos())
            .ok()?
            .checked_neg()?,
    };
    Some(Stat {
        mtime_ns,
        size: meta.len(),
    })
}

/// What tells a file from another of the same size and modification
/// time: its inode, and when its status last changed, which every write
/// moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub ino: u64,
    pub ctime_ns: i64,
}

/// An open file's identity now; None where the platform states none.
pub fn identity_of_open(file: &std::fs::File) -> Option<Identity> {
    identity_from(&file.metadata().ok()?)
}

/// A file's identity from its metadata; None where the platform states none.
pub fn identity_from(meta: &std::fs::Metadata) -> Option<Identity> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(Identity {
            ino: meta.ino(),
            ctime_ns: meta.ctime().checked_mul(1_000_000_000)? + meta.ctime_nsec(),
        })
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        None
    }
}

/// Where the engine found a stored array's rows itself, its source stating
/// none, and the file as it was then: plain reads take them only while the
/// file is that same file, unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plain {
    pub layout: Layout,
    pub stat: Stat,
    pub identity: Identity,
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
    /// The rows the engine found where the source states no layout; never
    /// shown to dascore.
    pub plain: Option<Plain>,
}

/// A constant array: `value`, the Python scalar dascore keeps, in `dtype`.
#[derive(Clone, Debug)]
pub struct Constant {
    pub value: Num,
    pub dtype: CoordDType,
}

/// The memory an array in memory lies in, kept alive by what holds it.
///
/// # Safety
///
/// `start` and `size` name the same span on every call for as long as the
/// value lives, the span stays allocated and initialized, and nothing
/// writes it while a fill reads it: a write racing a read is undefined.
/// Between fills its bytes may change (another array sharing the memory),
/// so the engine reads them only through raw pointers, never as a slice,
/// and a region never becomes a `Column`.
///
/// A fill calls `start` and `size` while it fills, so they must not ask for
/// data whose fill reads this region: not on the calling thread, and not
/// by waiting on another thread that asks, which would wait on the fill
/// itself. The Rust API refuses such a request on the same thread; a wait
/// across threads never ends.
///
/// ```compile_fail
/// struct Mine;
/// impl dasrust_core::lazy::source::Region for Mine {
///     fn start(&self) -> *const u8 {
///         std::ptr::null()
///     }
///     fn size(&self) -> usize {
///         0
///     }
///     fn as_any(&self) -> &dyn std::any::Any {
///         self
///     }
/// }
/// ```
pub unsafe trait Region: Send + Sync + 'static {
    fn start(&self) -> *const u8;
    fn size(&self) -> usize;
    fn as_any(&self) -> &dyn Any;
}

// SAFETY: a shared Vec neither moves nor changes.
unsafe impl Region for Vec<u8> {
    fn start(&self) -> *const u8 {
        self.as_ptr()
    }

    fn size(&self) -> usize {
        self.len()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An array in memory, read in place through its strides. Its layout is
/// fixed once `new` has checked it, since unsafe reads rely on it.
#[derive(Clone)]
pub struct Memory {
    region: Arc<dyn Region>,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<isize>,
    dtype: CoordDType,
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
    /// The array whose first element is `offset` bytes into `region`, with
    /// these byte strides; refused where an element would fall outside it.
    pub fn new(
        region: Arc<dyn Region>,
        offset: usize,
        shape: Vec<usize>,
        strides: Vec<isize>,
        dtype: CoordDType,
        origin_id: Arc<str>,
    ) -> Result<Memory> {
        let item = dtype.dtype.itemsize();
        if !addressable(&shape, &strides, item) {
            return Err(Error::parameter(
                "An array in memory has more elements than can be addressed.",
            ));
        }
        let fits = shape.contains(&0)
            || reach(item, &shape, &strides).is_some_and(|(low, high)| {
                let at = offset as i128;
                at + low as i128 >= 0 && at + high as i128 <= region.size() as i128
            });
        if !fits {
            return Err(Error::parameter(
                "An array in memory falls outside the buffer it is read from.",
            ));
        }
        Ok(Memory {
            region,
            offset,
            shape,
            strides,
            dtype,
            origin_id,
        })
    }

    pub fn region(&self) -> &dyn Region {
        &*self.region
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    pub fn dtype(&self) -> &CoordDType {
        &self.dtype
    }

    /// The address of the element at `index`; an index outside the array
    /// is a bug, refused before any address is made.
    pub fn at(&self, index: &[i64]) -> *const u8 {
        let inside = index.len() == self.shape.len()
            && index
                .iter()
                .zip(&self.shape)
                .all(|(&i, &n)| (0..n as i64).contains(&i));
        assert!(
            inside,
            "index {index:?} outside an array of {:?}",
            self.shape
        );
        let mut offset = self.offset as isize;
        for (i, s) in index.iter().zip(&self.strides) {
            offset += *i as isize * s;
        }
        // SAFETY: `new` checked that every element lies in the region, and
        // the index names an element.
        unsafe { self.region.start().offset(offset) }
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
            Source::Memory(m) => m.dtype(),
        }
    }

    pub fn is_constant(&self) -> bool {
        matches!(self, Source::Constant(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_patch_under_the_kernels_key_outlasts_records_added() {
        let stat = |size| Stat { mtime_ns: 0, size };
        let ours = "v2:XX..HHZ:0:100:i@10000000/1:5b1c0e5b1c0e5b1c";
        let key = |key| grown(("MSEED", key), stat(1), stat(2));
        // dascore's count samples, so another patch may come to have one
        assert_eq!(
            [ours, "v2:XX.@0.HHZ:0:100:600", ""].map(key),
            [true, false, false]
        );
        assert!(!grown(("MSEED", ours), stat(2), stat(1)));
        assert!(!grown(("SAC", ours), stat(1), stat(2)));
    }
}
