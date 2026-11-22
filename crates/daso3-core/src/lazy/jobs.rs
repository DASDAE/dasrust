//! A checked block turned into work: what the engine fills itself, cut into
//! bands of the output the pool runs, and what the host reads, one
//! resource at a time.

use super::block::Block;
use super::cast::{Plan, constant_bytes};
use super::fill::Readers;
use super::source::Source;
use crate::coords::numeric::CoordDType;

/// The output is cut into bands of about this many bytes of native work,
/// so a large fill runs on several threads, each writing one stretch of
/// the output (threads first touching pages they share slow each other).
pub const BAND_BYTES: i64 = 1 << 22;

/// How the engine fills one member itself.
#[derive(Clone, Debug)]
pub enum Native {
    /// A constant: the bytes of one output sample, repeated.
    Fill(Vec<u8>),
    /// Memory copied byte for byte.
    Copy,
    /// Memory converted sample by sample.
    Convert(Plan),
    /// A stored array a native kernel reads, in its stored dtype, then
    /// converted where that is not the output's.
    Read(Option<Plan>),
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
    /// The native pieces of each band of the output.
    pub bands: Vec<Vec<Piece>>,
    pub tasks: Vec<Task<'a>>,
    /// The bytes the engine writes itself.
    pub native_bytes: i64,
}

pub fn volume(start: &[i64], stop: &[i64]) -> i64 {
    start.iter().zip(stop).map(|(a, z)| z - a).product()
}

/// Call `f` with the index of the first sample of each row (the last
/// axis) of the box `[start, stop)`, in C order; nothing for an empty box.
pub fn for_rows(start: &[i64], stop: &[i64], mut f: impl FnMut(&[i64])) {
    if volume(start, stop) == 0 {
        return;
    }
    let outer = start.len().saturating_sub(1);
    let mut index = start.to_vec();
    loop {
        f(&index);
        let mut axis = outer;
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            index[axis] += 1;
            if index[axis] < stop[axis] {
                break;
            }
            index[axis] = start[axis];
        }
    }
}

fn native(block: &Block, m: usize, readers: &dyn Readers) -> Option<Native> {
    let (via, out) = (block.cast_of(m), &block.dtype);
    match block.source_of(m) {
        Source::Constant(c) => constant_bytes(c.value, &c.dtype, via, out).map(Native::Fill),
        Source::Memory(memory) if via.is_none() && *memory.dtype() == *out => Some(Native::Copy),
        Source::Memory(memory) => Plan::new(memory.dtype(), via, out).map(Native::Convert),
        Source::Stored(stored) if readers.claims(stored) => {
            // a native read gives the samples as stored
            if via.is_none() && stored.dtype == *out {
                return Some(Native::Read(None));
            }
            Plan::new(&stored.dtype, via, out).map(|p| Native::Read(Some(p)))
        }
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

/// The work a valid block makes, stored members a reader claims among the
/// engine's.
pub fn plan<'a>(block: &'a Block, readers: &dyn Readers) -> Work<'a> {
    let natives: Vec<Option<Native>> = (0..block.len())
        .map(|m| native(block, m, readers))
        .collect();
    let mut work = tasked(block, natives, |_| true);
    let item = block.dtype.dtype.itemsize() as i64;
    work.native_bytes = (0..block.len())
        .filter(|&m| work.natives[m].is_some())
        .map(|m| volume(block.out_start(m), block.out_stop(m)) * item)
        .sum();
    let (axis, bounds) = bands(block, work.native_bytes);
    work.bands = vec![vec![]; bounds.len().saturating_sub(1).max(1)];
    for m in 0..block.len() {
        if work.natives[m].is_some() {
            cut(block, m, axis, &bounds, &mut work.bands);
        }
    }
    work
}

/// The host's tasks for the members `wanted` keeps of those no native work
/// fills: a resource's stored members together.
pub fn tasked<'a>(
    block: &'a Block,
    natives: Vec<Option<Native>>,
    wanted: impl Fn(usize) -> bool,
) -> Work<'a> {
    let mut tasks: Vec<Task<'_>> = vec![];
    // The task each resource's members join, by (path, format, version).
    let mut resources: Vec<(&str, &str, &str)> = vec![];
    let mut at: Vec<usize> = vec![];
    for (m, how) in natives.iter().enumerate() {
        if how.is_some() || !wanted(m) {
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
        bands: vec![],
        tasks,
        native_bytes: 0,
    }
}

/// The axis the output is cut along and the bounds of bands holding about
/// `BAND_BYTES` of native work each: the first axis long enough for that
/// many bands, so each band is one stretch of the output, else the longest.
fn bands(block: &Block, native_bytes: i64) -> (usize, Vec<i64>) {
    let wanted = ((native_bytes + BAND_BYTES - 1) / BAND_BYTES).max(1);
    let shape = &block.shape;
    let longest = (0..shape.len()).max_by_key(|&a| shape[a]).unwrap_or(0);
    let axis = (0..shape.len())
        .find(|&a| shape[a] >= wanted)
        .unwrap_or(longest);
    let length = shape.get(axis).copied().unwrap_or(1).max(1);
    let count = wanted.min(length);
    let step = (length + count - 1) / count;
    let mut bounds: Vec<i64> = (0..count)
        .map(|k| k * step)
        .filter(|&b| b < length)
        .collect();
    bounds.push(length);
    (axis, bounds)
}

/// A member's box cut at the bands' bounds along `axis`, each part added
/// to its band.
fn cut(block: &Block, m: usize, axis: usize, bounds: &[i64], bands: &mut [Vec<Piece>]) {
    let (start, stop) = (block.out_start(m), block.out_stop(m));
    if start.is_empty() {
        bands[0].push(Piece {
            member: m,
            start: vec![],
            stop: vec![],
        });
        return;
    }
    for (band, edge) in bounds.windows(2).enumerate() {
        let (low, high) = (start[axis].max(edge[0]), stop[axis].min(edge[1]));
        if low >= high {
            continue;
        }
        let mut piece = Piece {
            member: m,
            start: start.to_vec(),
            stop: stop.to_vec(),
        };
        (piece.start[axis], piece.stop[axis]) = (low, high);
        bands[band].push(piece);
    }
}
