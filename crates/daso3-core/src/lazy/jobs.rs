//! A checked block turned into work: what the engine fills itself, cut into
//! pieces the pool runs, and what the host reads, one resource at a time.

use super::block::Block;
use super::cast::{Plan, constant_bytes};
use super::source::Source;
use crate::coords::numeric::CoordDType;

/// Native pieces are cut to about this many bytes, so one large member
/// fills on several threads.
pub const PIECE_BYTES: i64 = 1 << 22;

/// How the engine fills one member itself.
#[derive(Clone, Debug)]
pub enum Native {
    /// A constant: the bytes of one output sample, repeated.
    Fill(Vec<u8>),
    /// Memory copied byte for byte.
    Copy,
    /// Memory converted sample by sample.
    Convert(Plan),
}

/// A box of one member the engine fills: the member, and the part of its
/// box (output axes) this piece covers.
#[derive(Clone, Debug)]
pub struct Piece {
    pub member: usize,
    pub start: Vec<i64>,
    pub stop: Vec<i64>,
}

/// One member the host reads: its source, the window on each source axis,
/// and the conversions to the output.
pub struct Read<'a> {
    pub member: usize,
    pub source: &'a Source,
    pub windows: Vec<(i64, i64)>,
    pub extent: Vec<i64>,
    pub via: Option<&'a CoordDType>,
    pub dtype: &'a CoordDType,
}

/// Members the host reads together: the stored members of one resource,
/// or one member the engine cannot convert.
pub struct Task<'a> {
    pub reads: Vec<Read<'a>>,
}

pub struct Work<'a> {
    pub natives: Vec<Option<Native>>,
    pub pieces: Vec<Piece>,
    pub tasks: Vec<Task<'a>>,
}

impl Work<'_> {
    /// The bytes the engine writes itself.
    pub fn native_bytes(&self, block: &Block) -> i64 {
        let item = block.dtype.dtype.itemsize() as i64;
        self.pieces
            .iter()
            .map(|p| volume(&p.start, &p.stop) * item)
            .sum()
    }
}

pub fn volume(start: &[i64], stop: &[i64]) -> i64 {
    start.iter().zip(stop).map(|(a, z)| z - a).product()
}

fn native(block: &Block, m: usize) -> Option<Native> {
    let (via, out) = (block.cast_of(m), &block.dtype);
    match block.source_of(m) {
        Source::Constant(c) => constant_bytes(c.value, &c.dtype, via, out).map(Native::Fill),
        Source::Memory(memory) if via.is_none() && memory.dtype == *out => Some(Native::Copy),
        Source::Memory(memory) => Plan::new(&memory.dtype, via, out).map(Native::Convert),
        Source::Stored(_) => None,
    }
}

/// The window each source axis of member `m` reads, and its extent.
pub fn source_windows(block: &Block, m: usize) -> (Vec<(i64, i64)>, Vec<i64>) {
    let (axes, start, stop) = (block.src_axis(m), block.out_start(m), block.out_stop(m));
    let (window, extent) = (block.src_start(m), block.src_extent(m));
    let stored = axes.iter().filter(|&&s| s >= 0).count();
    let mut windows = vec![(0, 0); stored];
    let mut extents = vec![0; stored];
    for a in 0..block.ndim() {
        if let Ok(s) = usize::try_from(axes[a]) {
            windows[s] = (window[a], window[a] + stop[a] - start[a]);
            extents[s] = extent[a];
        }
    }
    (windows, extents)
}

/// The work a valid block makes.
pub fn plan(block: &Block) -> Work<'_> {
    let natives: Vec<Option<Native>> = (0..block.len()).map(|m| native(block, m)).collect();
    let item = block.dtype.dtype.itemsize() as i64;
    let mut pieces = vec![];
    let mut tasks: Vec<Task<'_>> = vec![];
    // The task each resource's members join, by (path, format, version).
    let mut resources: Vec<(&str, &str, &str)> = vec![];
    let mut at: Vec<usize> = vec![];
    for (m, how) in natives.iter().enumerate() {
        if how.is_some() {
            pieces.extend(split(block, m, item));
            continue;
        }
        let (windows, extent) = source_windows(block, m);
        let source = block.source_of(m);
        let read = Read {
            member: m,
            source,
            windows,
            extent,
            via: block.cast_of(m),
            dtype: &block.dtype,
        };
        let Source::Stored(stored) = source else {
            tasks.push(Task { reads: vec![read] });
            continue;
        };
        let name = (&*stored.path, &*stored.format, &*stored.version);
        match resources.iter().position(|r| *r == name) {
            Some(i) => tasks[at[i]].reads.push(read),
            None => {
                resources.push(name);
                at.push(tasks.len());
                tasks.push(Task { reads: vec![read] });
            }
        }
    }
    Work {
        natives,
        pieces,
        tasks,
    }
}

/// A member's box cut into pieces of about `PIECE_BYTES`, along its first
/// axis long enough to give that many, else its longest.
fn split(block: &Block, m: usize, item: i64) -> Vec<Piece> {
    let (start, stop) = (block.out_start(m), block.out_stop(m));
    let whole = Piece {
        member: m,
        start: start.to_vec(),
        stop: stop.to_vec(),
    };
    let bytes = volume(start, stop) * item;
    if bytes <= PIECE_BYTES || start.is_empty() {
        return vec![whole];
    }
    let wanted = (bytes + PIECE_BYTES - 1) / PIECE_BYTES;
    let length = |a: usize| stop[a] - start[a];
    let longest = (0..start.len()).max_by_key(|&a| length(a)).unwrap_or(0);
    let axis = (0..start.len())
        .find(|&a| length(a) >= wanted)
        .unwrap_or(longest);
    let count = wanted.min(length(axis));
    let step = (length(axis) + count - 1) / count;
    (0..count)
        .map(|k| start[axis] + k * step)
        .filter(|&low| low < stop[axis])
        .map(|low| {
            let mut piece = whole.clone();
            piece.start[axis] = low;
            piece.stop[axis] = (low + step).min(stop[axis]);
            piece
        })
        .collect()
}
