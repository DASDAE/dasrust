//! A checked block turned into work: what the engine fills itself, cut into
//! bands of the output the pool runs, and what the host reads, one
//! resource at a time.

use std::collections::HashMap;

use super::block::Block;
use super::cast::{Plan, constant_bytes};
use super::fill::Readers;
use super::source::Source;
use crate::values::CoordDType;

/// The output is cut into bands of about this many bytes of native work,
/// so a large fill runs on several threads, each writing one stretch of
/// the output (threads first touching pages they share slow each other).
const BAND_BYTES: i64 = 1 << 22;

/// What a stored member's read costs beyond its samples, as bytes copied:
/// opening its file, and where nothing locates its rows, parsing it. Bands
/// count it, so many small members spread over the pool.
const PARSE_BYTES: i64 = 1 << 20;
const OPEN_BYTES: i64 = 1 << 16;

/// A plain stored array (one a layout locates) is read this many bytes at
/// a time at most, so each run of rows is still in cache when it is
/// placed; members no larger are banded whole. A thousandth under Miri,
/// so its tests read runs of arrays it can fill.
pub const RUN_BYTES: usize = if cfg!(miri) { 1 << 8 } else { 1 << 18 };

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

fn volume(start: &[i64], stop: &[i64]) -> i64 {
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

/// How the engine fills member `m` itself; None where the host reads it.
pub fn native(block: &Block, m: usize, readers: &dyn Readers) -> Option<Native> {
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

/// Whether the engine fills every member of a valid block itself, stored
/// members through `readers`.
pub fn engine_fills(block: &Block, readers: &dyn Readers) -> bool {
    (0..block.len()).all(|m| native(block, m, readers).is_some())
}

/// The window each source axis of member `m` reads, and its extent.
fn source_windows(block: &Block, m: usize) -> (Vec<(i64, i64)>, Vec<i64>) {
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
/// engine's, banded for a pool of `threads`.
pub fn plan<'a>(block: &'a Block, readers: &dyn Readers, threads: usize) -> Work<'a> {
    let natives: Vec<Option<Native>> = (0..block.len())
        .map(|m| native(block, m, readers))
        .collect();
    let mut work = tasked(block, natives, |_| true);
    let item = block.dtype.dtype.itemsize() as i64;
    work.native_bytes = (0..block.len())
        .filter(|&m| work.natives[m].is_some())
        .map(|m| volume(block.out_start(m), block.out_stop(m)) * item)
        .sum();
    let reads: i64 = (0..block.len())
        .filter(|&m| matches!(work.natives[m], Some(Native::Read(_))))
        .map(|m| match block.source_of(m) {
            Source::Stored(s) if s.layout.is_none() && s.plain.is_none() => PARSE_BYTES,
            _ => OPEN_BYTES,
        })
        .sum();
    // a lone thread copying memory gains nothing from bands, and copies a
    // member's rows at once; stored reads keep them, which bound what each
    // read holds
    let (axis, bounds) = match threads == 1 && reads == 0 {
        true => (0, vec![0, block.shape.first().map_or(1, |&n| n.max(1))]),
        false => bands(block, work.native_bytes, work.native_bytes + reads),
    };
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
    let mut resources: HashMap<(&str, &str, &str), usize> = HashMap::new();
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
        match resources.get(&name) {
            Some(&task) => tasks[task].reads.push(read),
            None => {
                resources.insert(name, tasks.len());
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
/// `BAND_BYTES` of native work each: `native_bytes` of samples, and where
/// bands keep small members whole, `work`, what their reads cost beside
/// them. The axis members are laid along where
/// they are no larger than a run, so each is read in one piece; else the
/// first axis long enough for that many bands, so each band is one stretch
/// of the output, else the longest. Along the axis members are laid along,
/// bands start at member starts, so a member no longer than a band is read
/// whole, by one thread.
fn bands(block: &Block, native_bytes: i64, work: i64) -> (usize, Vec<i64>) {
    let per_band = |bytes: i64| ((bytes + BAND_BYTES - 1) / BAND_BYTES).max(1);
    let wanted = per_band(native_bytes);
    let shape = &block.shape;
    let joined = block.concat_axis().filter(|_| block.len() > 1);
    let small = native_bytes <= RUN_BYTES as i64 * block.len() as i64;
    let longest = (0..shape.len()).max_by_key(|&a| shape[a]).unwrap_or(0);
    let axis = match joined {
        Some(axis) if small => axis,
        _ => (0..shape.len())
            .find(|&a| shape[a] >= wanted)
            .unwrap_or(longest),
    };
    // reads count only where bands keep members whole: a member cut across
    // bands is opened, and parsed, once for each
    let wanted = match small && joined == Some(axis) {
        true => per_band(work),
        false => wanted,
    };
    let length = shape.get(axis).copied().unwrap_or(1).max(1);
    let count = wanted.min(length);
    let step = (length + count - 1) / count;
    let mut bounds = vec![0];
    if joined == Some(axis) {
        for m in 0..block.len() {
            let (start, stop) = (block.out_start(m)[axis], block.out_stop(m)[axis]);
            // a member longer than a band is cut at whole bands from its start
            for at in (start..stop).step_by(step as usize) {
                if at - bounds[bounds.len() - 1] >= step {
                    bounds.push(at);
                }
            }
        }
    } else {
        bounds.extend((1..count).map(|k| k * step).take_while(|&b| b < length));
    }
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
    // the bounds ascend, so the member's bands follow one another
    let first = bounds.partition_point(|&b| b <= start[axis]) - 1;
    for (band, edge) in bounds.windows(2).enumerate().skip(first) {
        let (low, high) = (start[axis].max(edge[0]), stop[axis].min(edge[1]));
        if low >= high {
            break;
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::lazy::block::Member;
    use crate::lazy::cases::{dt, stored};
    use crate::lazy::source::{Memory, Stored};

    /// Members of one array in memory laid end to end along axis 1, each
    /// `widths` long, in an output of `rows` rows of 8-byte samples.
    fn laid(rows: i64, widths: &[i64]) -> Block {
        let widest = *widths.iter().max().unwrap();
        let bytes = Arc::new(vec![0u8; (rows * widest) as usize * 8]);
        let memory = Memory::new(
            bytes,
            0,
            vec![rows as usize, widest as usize],
            vec![widest as isize * 8, 8],
            dt("<i8"),
            "".into(),
        );
        let total = widths.iter().sum();
        let sources = Arc::from(vec![Source::Memory(memory.unwrap())]);
        let mut block = Block::empty(vec![rows, total], dt("<i8"), sources, Arc::from(vec![]));
        let mut at = 0;
        for &width in widths {
            block.push(Member {
                source: 0,
                cast: None,
                out_start: vec![0, at],
                out_stop: vec![rows, at + width],
                src_axis: vec![0, 1],
                src_start: vec![0, 0],
                src_extent: vec![rows, widest],
            });
            at += width;
        }
        block
    }

    /// Each member's pieces, as (start, stop) along axis 1.
    /// A native reader of every stored array, which reads nothing.
    struct Every;

    impl Readers for Every {
        fn claims(&self, _: &Stored) -> bool {
            true
        }

        fn read(&self, _: &Stored, _: &[(i64, i64)], _: &[i64], _: &mut [u8]) -> bool {
            false
        }
    }

    fn pieces(block: &Block, threads: usize) -> Vec<Vec<(i64, i64)>> {
        let work = plan(block, &Every, threads);
        let mut out = vec![vec![]; block.len()];
        for piece in work.bands.iter().flatten() {
            out[piece.member].push((piece.start[1], piece.stop[1]));
        }
        out.iter_mut().for_each(|p| p.sort_unstable());
        out
    }

    #[test]
    fn bands_along_the_joined_axis_keep_members_whole() {
        // 64 MB in members of 100,000 samples: bands of 250,000 samples
        let block = laid(2, &[100_000; 40]);
        for (m, found) in pieces(&block, 16).iter().enumerate() {
            let start = m as i64 * 100_000;
            assert_eq!(found, &[(start, start + 100_000)], "member {m}");
        }
        // a member longer than a band is cut at whole bands from its start
        let block = laid(2, &[100_000, 600_000, 100_000, 100_000, 100_000]);
        let found = pieces(&block, 16);
        assert_eq!(found[0], [(0, 100_000)]);
        let step = 1_000_000 / 4;
        assert_eq!(
            found[1],
            [
                (100_000, 100_000 + step),
                (100_000 + step, 100_000 + 2 * step),
                (100_000 + 2 * step, 700_000)
            ]
        );
        assert!(found[2..].iter().all(|p| p.len() == 1));
    }

    #[test]
    #[cfg_attr(miri, ignore = "its members are sized against the run outside Miri")]
    fn members_no_larger_than_a_run_are_banded_along_their_axis() {
        // 51 MB in 64 rows: thirteen bands, which rows could hold, but
        // members of 51 KB are each read in one piece
        let mut small = laid(64, &[100; 1_000]);
        assert!(pieces(&small, 16).iter().all(|p| p.len() == 1));
        assert_eq!(plan(&small, &Every, 16).bands.len(), 13);
        // stored, each also costs a parse: 1.1 GB of work in bands of four
        // members
        small.sources = Arc::from(vec![Source::Stored(stored("a"))]);
        assert_eq!(plan(&small, &Every, 16).bands.len(), 250);
        // members of 512 KB are cut into bands of rows, but for one thread
        let large = pieces(&laid(64, &[1_000; 100]), 16);
        assert!(large.iter().all(|p| p.len() == 13));
        let mut block = laid(64, &[1_000; 100]);
        assert!(pieces(&block, 1).iter().all(|p| p.len() == 1));
        // stored members read on one thread keep their bands
        block.sources = Arc::from(vec![Source::Stored(stored("a"))]);
        assert!(pieces(&block, 1).iter().all(|p| p.len() == 13));
    }
}
