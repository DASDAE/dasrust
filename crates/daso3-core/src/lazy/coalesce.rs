//! Abutting windows of one source read as one member, as dascore's
//! `_coalesced` merges them.

use super::block::Block;
use super::cast::smooth;

/// Merged reads are cut where a member starts this many bytes into its
/// run, so one holds at most this and one member more.
pub const RUN_BYTES: i64 = 1 << 24;

/// The block with neighbours merged where they read one stored source
/// through one cast and axis map, abut along one stored axis in both the
/// output and the source, and match on every other axis. Only conversions
/// that treat every sample alike merge; a run grows along one axis and is
/// cut every `RUN_BYTES` by where its members start.
pub fn coalesce(block: &Block) -> Option<Block> {
    let count = block.len();
    if count < 2 {
        return None;
    }
    let ndim = block.ndim();
    let target = &block.dtype;
    let alike = |m: usize| {
        let (a, b) = (m - 1, m);
        let source = block.source_of(b);
        let via = block.cast_of(b).unwrap_or(target);
        block.source[a] == block.source[b]
            && !source.is_constant()
            && block.cast[a] == block.cast[b]
            && smooth(source.dtype(), via)
            && smooth(via, target)
            && block.src_axis(a) == block.src_axis(b)
            && block.src_extent(a) == block.src_extent(b)
            && (0..ndim).all(|x| {
                block.out_start(a)[x] - block.src_start(a)[x]
                    == block.out_start(b)[x] - block.src_start(b)[x]
            })
    };
    // Where each neighbour pair meets: the one axis they differ on.
    let along: Vec<Option<usize>> = (1..count)
        .map(|m| {
            if !alike(m) {
                return None;
            }
            let differs: Vec<usize> = (0..ndim)
                .filter(|&x| {
                    block.out_start(m)[x] != block.out_start(m - 1)[x]
                        || block.out_stop(m)[x] != block.out_stop(m - 1)[x]
                })
                .collect();
            let [x] = differs[..] else { return None };
            let meets =
                block.src_axis(m)[x] >= 0 && block.out_start(m)[x] == block.out_stop(m - 1)[x];
            meets.then_some(x)
        })
        .collect();
    let mut joins: Vec<bool> = along.iter().map(Option::is_some).collect();
    // A run grows along one axis; turning to another starts a new one.
    for i in 1..joins.len() {
        if joins[i] && along[i - 1].is_some() && along[i - 1] != along[i] {
            joins[i] = false;
        }
    }
    let itemsize = (0..count)
        .flat_map(|m| {
            [
                block.source_of(m).dtype(),
                block.cast_of(m).unwrap_or(target),
            ]
        })
        .map(|d| d.dtype.itemsize())
        .chain([target.dtype.itemsize()])
        .max()
        .unwrap_or(1) as i64;
    let size = |m: usize| -> i64 {
        let (start, stop) = (block.out_start(m), block.out_stop(m));
        start.iter().zip(stop).map(|(a, z)| z - a).product::<i64>() * itemsize
    };
    // Where each member starts in its run, so a read holds at most the
    // budget and one member more.
    let mut offset = vec![0i64; count];
    for m in 1..count {
        offset[m] = if joins[m - 1] {
            offset[m - 1] + size(m - 1)
        } else {
            0
        };
        if offset[m] / RUN_BYTES != offset[m - 1] / RUN_BYTES {
            joins[m - 1] = false;
        }
    }
    if !joins.iter().any(|&j| j) {
        return None;
    }
    let mut out = Block::empty(
        block.shape.clone(),
        block.dtype.clone(),
        block.sources.clone(),
        block.casts.clone(),
    );
    let mut m = 0;
    while m < count {
        let mut last = m;
        while last + 1 < count && joins[last] {
            last += 1;
        }
        let mut member = block.member(m);
        member.out_stop = block.out_stop(last).to_vec();
        out.push(member);
        m = last + 1;
    }
    Some(out)
}
