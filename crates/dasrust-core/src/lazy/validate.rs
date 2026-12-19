//! The rules a block must keep before it is read, checked in dascore's
//! order and refused in its words: boxes inside the output, axis maps that
//! name a source's leading axes once each, windows inside their sources,
//! canonical order, and every output sample in exactly one box.

use super::block::{Block, NEW_AXIS};
use super::source::Source;
use crate::error::{Error, Result};
use crate::kernels::dense::c_layout;
use crate::values::text::py_ints;

pub fn validate(block: &Block) -> Result<()> {
    let shape = &block.shape;
    let ndim = block.ndim() as i64;
    let fail = |msg: String| Err(Error::parameter(msg));
    let refused = || {
        fail(format!(
            "A lazy array cannot have shape {}.",
            py_ints(shape)
        ))
    };
    if shape.iter().any(|&n| n < 0) {
        return refused();
    }
    let outside = (0..block.len()).any(|m| {
        let (start, stop) = (block.out_start(m), block.out_stop(m));
        (0..shape.len()).any(|a| start[a] < 0 || stop[a] > shape[a] || stop[a] <= start[a])
    });
    if outside {
        return fail(format!(
            "Some boxes are empty or fall outside an array of {}.",
            py_ints(shape)
        ));
    }
    if let Some(&bad) = block.src_axis.iter().find(|&&s| s >= ndim || s < NEW_AXIS) {
        return fail(format!(
            "A member reads stored axis {bad}, which an array of {ndim} dimensions does not have."
        ));
    }
    let maps = (0..block.len()).map(|m| block.src_axis(m));
    if maps.clone().any(repeats) {
        return fail("A member reads one stored axis onto two output axes.".into());
    }
    let leading = |axes: &[i64]| {
        let stored = axes.iter().filter(|&&s| s >= 0).count() as i64;
        axes.iter().copied().max().unwrap_or(NEW_AXIS).max(NEW_AXIS) == stored - 1
    };
    let every_axis_stored = block.src_axis.iter().all(|&s| s >= 0);
    if !every_axis_stored && !maps.clone().all(leading) {
        return fail("A member's stored axes are not the first axes of its source.".into());
    }
    if !(0..block.len()).all(|m| windows_inside(block, m)) {
        return fail("Some windows fall outside the source they read.".into());
    }
    if !block.is_canonical() {
        return fail("The members are not in canonical placement order.".into());
    }
    check_cover(block)?;
    // the output is laid out in C order, which ndarray and a machine word
    // must address, empty or not: an empty axis keeps the others' strides;
    // and its bytes fit an isize, as numpy asks of an array; Arrow's
    // rounding past that is the allocation's to refuse (`output::written`)
    let item = block.dtype.dtype.itemsize();
    let lengths: Option<Vec<usize>> = shape.iter().map(|&n| usize::try_from(n).ok()).collect();
    let Some(lengths) = lengths.filter(|lengths| c_layout(lengths, item).is_some()) else {
        return refused();
    };
    let bytes = (lengths.iter()).try_fold(item, |all, &n| all.checked_mul(n));
    if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
        return refused();
    }
    Ok(())
}

fn repeats(axes: &[i64]) -> bool {
    let mut stored: Vec<i64> = axes.iter().copied().filter(|&s| s >= 0).collect();
    stored.sort_unstable();
    stored.windows(2).any(|w| w[0] == w[1])
}

/// Each window inside the extent the member states, and inside the array
/// itself where that is in memory, which is read in place: every axis of
/// it a window reads or one it has a sample along.
fn windows_inside(block: &Block, m: usize) -> bool {
    let (start, stop) = (block.out_start(m), block.out_stop(m));
    let (axes, window, extent) = (block.src_axis(m), block.src_start(m), block.src_extent(m));
    let held = match block.source_of(m) {
        Source::Memory(memory) => Some(memory.shape()),
        _ => None,
    };
    // where each window ends; its box lies inside the output, checked first
    let end = |a: usize| window[a].checked_add(stop[a] - start[a]);
    let stated = (0..block.ndim()).all(|a| {
        if axes[a] >= 0 {
            window[a] >= 0 && end(a).is_some_and(|e| e <= extent[a])
        } else {
            window[a] == 0 && extent[a] == 0
        }
    });
    stated
        && held.is_none_or(|shape| {
            (0..shape.len()).all(|s| match axes.iter().position(|&x| x == s as i64) {
                Some(a) => end(a).is_some_and(|e| e <= shape[s] as i64),
                None => shape[s] > 0,
            }) && axes.iter().all(|&x| x < shape.len() as i64)
        })
}

/// The boxes cover the whole output exactly once: as many samples as it
/// holds, and no two boxes share one.
fn check_cover(block: &Block) -> Result<()> {
    let size = block.size();
    if size == 0 {
        assert!(block.is_empty(), "no box fits an empty array");
        return Ok(());
    }
    // counted as dascore's numpy counts them, in int64, which wraps
    let covered = (0..block.len())
        .map(|m| {
            let (start, stop) = (block.out_start(m), block.out_stop(m));
            start
                .iter()
                .zip(stop)
                .fold(1i64, |n, (a, z)| n.wrapping_mul(z - a))
        })
        .fold(0i64, i64::wrapping_add);
    if i128::from(covered) != size {
        let why = if i128::from(covered) > size {
            "overlap"
        } else {
            "leave a hole, which must be a member"
        };
        return Err(Error::parameter(format!(
            "The members cover {covered} of {size} samples, so they {why}."
        )));
    }
    if overlaps(block) {
        return Err(Error::parameter(
            "Some members overlap, so the boxes do not tile the array.",
        ));
    }
    Ok(())
}

/// Whether any two boxes share a sample: a sweep along the axis where the
/// fewest boxes are open at once.
fn overlaps(block: &Block) -> bool {
    let (count, ndim) = (block.len(), block.ndim());
    if count < 2 || ndim == 0 {
        return count > 1;
    }
    let density = |a: usize| {
        let total: i64 = (0..count)
            .map(|m| block.out_stop(m)[a] - block.out_start(m)[a])
            .sum();
        let low = (0..count).map(|m| block.out_start(m)[a]).min().unwrap_or(0);
        let high = (0..count).map(|m| block.out_stop(m)[a]).max().unwrap_or(0);
        total as f64 / (high - low).max(1) as f64
    };
    let axis = (0..ndim)
        .min_by(|a, b| density(*a).total_cmp(&density(*b)))
        .unwrap_or(0);
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&m| block.out_start(m)[axis]);
    let mut open: Vec<usize> = Vec::new();
    for m in order {
        let start = block.out_start(m)[axis];
        open.retain(|&o| block.out_stop(o)[axis] > start);
        let meets = |&o: &usize| {
            (0..ndim).all(|a| {
                block.out_start(o)[a] < block.out_stop(m)[a]
                    && block.out_start(m)[a] < block.out_stop(o)[a]
            })
        };
        if open.iter().any(meets) {
            return true;
        }
        open.push(m);
    }
    false
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::lazy::block::Member;
    use crate::lazy::cases::dt;
    use crate::lazy::source::Constant;
    use crate::values::Num;

    /// A constant `int8` array of `n` samples, one member.
    fn bytes(n: i64) -> Block {
        let constant = Source::Constant(Constant {
            value: Num::PyInt(1),
            dtype: dt("|i1"),
        });
        let sources = Arc::from(vec![constant]);
        let mut block = Block::empty(vec![n], dt("|i1"), sources, Arc::from(vec![]));
        block.push(Member {
            source: 0,
            cast: None,
            out_start: vec![0],
            out_stop: vec![n],
            src_axis: vec![0],
            src_start: vec![0],
            src_extent: vec![n],
        });
        block
    }

    #[test]
    fn the_largest_array_numpy_holds_is_valid() {
        // np.empty(2**63 - 1, np.int8) only fails to allocate
        assert!(validate(&bytes(i64::MAX)).is_ok());
    }
}
