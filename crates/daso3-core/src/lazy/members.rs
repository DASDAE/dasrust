//! An array's members as a list of shared chunks: joining arrays appends
//! the handles of their chunks, each narrowed, moved and clipped along the
//! axis they are joined on, so nothing per member is copied.

use std::collections::HashMap;
use std::sync::Arc;

use super::block::{Block, Member};
use super::chunk::{Chunk, OUT_START, OUT_STOP};
use super::source::Source;
use crate::coords::numeric::CoordDType;
use crate::error::Result;

/// How a part's members are moved along one axis: by `shift`, then
/// clipped to `clip`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moved {
    pub axis: usize,
    pub shift: i64,
    pub clip: (i64, i64),
}

impl Moved {
    /// A member's start and stop along the axis, moved, and how much the
    /// clip took off its start. A member reaching past the clip may move
    /// past i64; what the clip keeps of it does not.
    fn apply(&self, start: i64, stop: i64) -> (i64, i64, i64) {
        let shift = self.shift as i128;
        let (moved, end) = (start as i128 + shift, stop as i128 + shift);
        let low = moved.max(self.clip.0 as i128);
        let high = end.min(self.clip.1 as i128);
        let narrow = |x: i128| x.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        (narrow(low), narrow(high), narrow(low - moved))
    }
}

/// The members `lo..hi` of a chunk, moved along an axis where `moved`
/// says; those the chunk casts none pass through `via`.
#[derive(Clone, Debug)]
pub struct Part {
    pub chunk: Arc<Chunk>,
    pub lo: usize,
    pub hi: usize,
    pub moved: Option<Moved>,
    pub via: Option<CoordDType>,
}

impl Part {
    /// Every member of a chunk, where it lies.
    pub fn whole(chunk: Arc<Chunk>) -> Part {
        let hi = chunk.len();
        Part {
            chunk,
            lo: 0,
            hi,
            moved: None,
            via: None,
        }
    }

    fn len(&self) -> usize {
        self.hi - self.lo
    }
}

/// The bound of a member a search compares: where it starts, or stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    Start,
    Stop,
}

/// No axis stacks the members.
pub const UNSTACKED: u64 = 0;

/// The members of one array, in placement order.
#[derive(Clone, Debug)]
pub struct Members {
    ndim: usize,
    parts: Vec<Part>,
    /// Where each part's members end among the array's.
    ends: Vec<usize>,
    /// The first axis along which each member starts at or after the one
    /// before ends (dascore's concat axis).
    axis: Option<usize>,
    /// The axes, as bits, along which the members are whole slabs of the
    /// array laid in order; every axis for one member that is the array.
    stacked: u64,
    /// The axis every moved part is moved along: None where none is moved,
    /// Some(None) where parts are moved along two.
    moved: Option<Option<usize>>,
}

/// Every axis of an array of `ndim`, as bits; none past 64 axes.
pub fn every_axis(ndim: usize) -> u64 {
    match ndim {
        0..64 => (1u64 << ndim) - 1,
        64 => u64::MAX,
        _ => UNSTACKED,
    }
}

impl Members {
    /// A block's members, as one chunk.
    pub fn of_block(block: &Block) -> Members {
        let axis = block.concat_axis();
        let whole = |m: usize, except: Option<usize>| {
            (0..block.ndim()).all(|b| {
                Some(b) == except
                    || (block.out_start(m)[b] == 0 && block.out_stop(m)[b] == block.shape[b])
            })
        };
        let stacked = match (block.len(), axis) {
            (0, _) => every_axis(block.ndim()),
            (1, _) if whole(0, None) => every_axis(block.ndim()),
            (2.., Some(a)) if a < 64 && (0..block.len()).all(|m| whole(m, Some(a))) => 1 << a,
            _ => UNSTACKED,
        };
        let part = Part::whole(Arc::new(Chunk::of_block(block)));
        Members::of_parts(block.ndim(), vec![part], axis, stacked)
    }

    /// Members from parts, in order, laid along `axis`.
    pub fn of_parts(ndim: usize, parts: Vec<Part>, axis: Option<usize>, stacked: u64) -> Members {
        let mut at = 0;
        let ends = parts
            .iter()
            .map(|p| {
                at += p.len();
                at
            })
            .collect();
        let mut moved = None;
        for axis in parts.iter().filter_map(|p| p.moved.map(|m| m.axis)) {
            moved = match moved {
                None => Some(Some(axis)),
                Some(Some(a)) if a == axis => moved,
                _ => Some(None),
            };
        }
        Members {
            ndim,
            parts,
            ends,
            axis,
            stacked,
            moved,
        }
    }

    pub fn len(&self) -> usize {
        self.ends.last().copied().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn ndim(&self) -> usize {
        self.ndim
    }

    pub fn axis(&self) -> Option<usize> {
        self.axis
    }

    /// Whether the members are whole slabs of the array laid in order
    /// along `axis`.
    pub fn stacked_along(&self, axis: usize) -> bool {
        axis < 64 && self.stacked >> axis & 1 == 1
    }

    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// The parts holding some of the members `low..high`.
    fn parts_over(&self, low: usize, high: usize) -> std::ops::Range<usize> {
        let first = self.ends.partition_point(|&end| end <= low);
        let last = self.ends.partition_point(|&end| end < high);
        first..(last + 1).min(self.parts.len()).max(first)
    }

    /// Where part `p`'s members start among the array's.
    fn first_of(&self, p: usize) -> usize {
        if p == 0 { 0 } else { self.ends[p - 1] }
    }

    /// The part member `m` is in, and where it starts.
    fn part_of(&self, m: usize) -> (usize, usize) {
        let p = self.ends.partition_point(|&end| end <= m);
        (p, if p == 0 { 0 } else { self.ends[p - 1] })
    }

    /// Where member `m` starts and stops along `axis`.
    pub fn bounds(&self, m: usize, axis: usize) -> (i64, i64) {
        let (p, first) = self.part_of(m);
        let part = &self.parts[p];
        let local = part.lo + m - first;
        let (start, stop) = (
            part.chunk.field(OUT_START, axis, local),
            part.chunk.field(OUT_STOP, axis, local),
        );
        match part.moved {
            Some(moved) if moved.axis == axis => {
                let (start, stop, _) = moved.apply(start, stop);
                (start, stop)
            }
            _ => (start, stop),
        }
    }

    /// The first of the members `low..high`, laid in order along `axis`,
    /// whose `edge` there is past `x` (a start at or after it, a stop
    /// after it): found by arithmetic within a part whose members are laid
    /// at a steady step, by halving elsewhere.
    pub fn first_past(
        &self,
        axis: usize,
        (low, high): (usize, usize),
        edge: Edge,
        x: i64,
    ) -> usize {
        let past = |m: usize| {
            let (start, stop) = self.bounds(m, axis);
            match edge {
                Edge::Start => start >= x,
                Edge::Stop => stop > x,
            }
        };
        let halved = |mut a: usize, mut b: usize| {
            while a < b {
                let mid = a + (b - a) / 2;
                match past(mid) {
                    true => b = mid,
                    false => a = mid + 1,
                }
            }
            a
        };
        if low >= high {
            return low;
        }
        // the part holding the answer: the first whose last member here is past
        let parts = self.parts_over(low, high);
        let last = |p: usize| self.ends[p].min(high) - 1;
        let (mut p, mut end) = (parts.start, parts.end);
        while p < end {
            let mid = p + (end - p) / 2;
            match past(last(mid)) {
                true => end = mid,
                false => p = mid + 1,
            }
        }
        if p == parts.end {
            return high;
        }
        let (a, b) = (low.max(self.first_of(p)), self.ends[p].min(high));
        let part = &self.parts[p];
        let field = match edge {
            Edge::Start => OUT_START,
            Edge::Stop => OUT_STOP,
        };
        let shift = part.moved.filter(|m| m.axis == axis).map_or(0, |m| m.shift);
        let steady = part.chunk.steady(field, axis).filter(|&(_, step)| step > 0);
        let Some(target) = steady.and_then(|(first, _)| x.checked_sub(shift)?.checked_sub(first))
        else {
            return halved(a, b);
        };
        let step = steady.map_or(1, |(_, step)| step);
        let local = match edge {
            Edge::Start => target.div_euclid(step) + (target.rem_euclid(step) != 0) as i64,
            Edge::Stop => target.div_euclid(step) + 1,
        };
        let guess = (self.first_of(p) as i64 - part.lo as i64).saturating_add(local);
        // a clipped first or last member moves the answer by one at most
        let mut g = guess.clamp(a as i64, b as i64) as usize;
        for _ in 0..4 {
            if g > a && past(g - 1) {
                g -= 1;
            } else if g < b && !past(g) {
                g += 1;
            } else {
                return g;
            }
        }
        halved(a, b)
    }

    /// Whether no part is moved along an axis but `axis`.
    pub fn moved_along(&self, axis: usize) -> bool {
        self.moved.is_none_or(|a| a == Some(axis))
    }

    /// The parts holding the members `rows`, clipped to `clip` along
    /// `axis` and then moved by `shift` (`clip` in this array's
    /// coordinates), members cast none passing through `via` where no join
    /// has cast them already, onto the end of `out`; none where `clip` is
    /// empty. Every part is moved along `axis` or not at all
    /// (`moved_along`).
    pub fn parts_in(
        &self,
        (low, high): (usize, usize),
        (axis, clip, shift): (usize, (i64, i64), i64),
        via: Option<&CoordDType>,
        out: &mut Vec<Part>,
    ) {
        if clip.0 >= clip.1 {
            return;
        }
        for p in self.parts_over(low, high) {
            let (part, first) = (&self.parts[p], self.first_of(p));
            let (from, to) = (low.max(first), high.min(self.ends[p]));
            if from >= to {
                continue;
            }
            let (before, within) = match part.moved {
                Some(m) => (m.shift, (m.clip.0.max(clip.0), m.clip.1.min(clip.1))),
                None => (0, clip),
            };
            debug_assert!(part.moved.is_none_or(|m| m.axis == axis));
            out.push(Part {
                chunk: part.chunk.clone(),
                lo: part.lo + from - first,
                hi: part.lo + to - first,
                moved: Some(Moved {
                    axis,
                    shift: before + shift,
                    clip: (within.0 + shift, within.1 + shift),
                }),
                via: part.via.clone().or_else(|| via.cloned()),
            });
        }
    }

    /// The members `rows` as a block of `shape` and `dtype`: what `make`
    /// puts onto the block of each, given the member as this array holds
    /// it, its source and cast already the block's. For a `fill`,
    /// sources a chunk keeps made are shared, and others are made with no
    /// origin id, which only an array's id reads.
    pub fn block(
        &self,
        shape: Vec<i64>,
        dtype: CoordDType,
        (low, high): (usize, usize),
        fill: bool,
        mut make: impl FnMut(&Member, &mut Block),
    ) -> Result<Block> {
        let mut out = Block::empty(shape, dtype, Arc::from(vec![]), Arc::from(vec![]));
        // the sources the block reads, by part and code, made once each
        let mut wanted: Vec<(usize, usize)> = vec![];
        let mut casts: Vec<CoordDType> = vec![];
        let mut member = Member {
            source: 0,
            cast: None,
            out_start: vec![],
            out_stop: vec![],
            src_axis: vec![],
            src_start: vec![],
            src_extent: vec![],
        };
        // the sources of the one chunk every member reads, where it keeps them
        let mut shared: Option<(&Arc<Chunk>, Arc<[Source]>)> = None;
        let mut one = true;
        for p in self.parts_over(low, high) {
            let (part, first) = (&self.parts[p], self.first_of(p));
            let (from, to) = (low.max(first), high.min(self.ends[p]));
            if from >= to {
                continue;
            }
            let chunk = &part.chunk;
            let kept = match fill {
                true => chunk.made(to - from)?,
                false => None,
            };
            match (kept, &shared) {
                (Some(kept), None) if one => shared = Some((chunk, kept.clone())),
                (Some(_), Some((other, _))) if Arc::ptr_eq(other, chunk) => {}
                _ => one = false,
            }
            let mut seen: Option<HashMap<usize, u32>> = None;
            let counted = chunk.sources_count_up();
            for local in part.lo + from - first..part.lo + to - first {
                chunk.place(local, &mut member);
                if let Some(moved) = part.moved {
                    let axis = moved.axis;
                    let (s, e) = (member.out_start[axis], member.out_stop[axis]);
                    let (lo, hi, cut) = moved.apply(s, e);
                    if member.src_axis[axis] >= 0 {
                        member.src_start[axis] += cut;
                    }
                    member.out_start[axis] = lo;
                    member.out_stop[axis] = hi;
                }
                let code = chunk.source_code(local);
                // a chunk whose members each read their own source needs no lookup
                member.source = if counted {
                    wanted.push((p, code));
                    (wanted.len() - 1) as u32
                } else {
                    *seen.get_or_insert_default().entry(code).or_insert_with(|| {
                        wanted.push((p, code));
                        (wanted.len() - 1) as u32
                    })
                };
                member.cast = chunk.cast(local).or(part.via.as_ref()).map(|c| {
                    match casts.iter().position(|x| x == c) {
                        Some(i) => i as u32,
                        None => {
                            casts.push(c.clone());
                            (casts.len() - 1) as u32
                        }
                    }
                });
                make(&member, &mut out);
            }
        }
        match shared.filter(|_| one) {
            Some((_, kept)) => {
                for s in out.source.iter_mut() {
                    *s = wanted[*s as usize].1 as u32;
                }
                out.sources = kept;
            }
            None => out.sources = Arc::from(self.sources(&wanted, !fill)?),
        }
        out.casts = Arc::from(casts);
        Ok(out)
    }

    /// The sources of parts' codes, made a chunk at a time.
    fn sources(&self, wanted: &[(usize, usize)], ids: bool) -> Result<Vec<Source>> {
        // the wanted are in part order, a run of codes each
        let mut out = Vec::with_capacity(wanted.len());
        let mut codes = vec![];
        for (i, &(p, code)) in wanted.iter().enumerate() {
            codes.push(code);
            if wanted.get(i + 1).is_none_or(|next| next.0 != p) {
                self.parts[p].chunk.sources(&codes, &mut out, ids)?;
                codes.clear();
            }
        }
        Ok(out)
    }

    /// The bytes the members' chunks hold, each chunk counted once.
    pub fn heap_bytes(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        self.parts
            .iter()
            .filter(|p| seen.insert(Arc::as_ptr(&p.chunk)))
            .map(|p| size_of::<Chunk>() + p.chunk.heap_bytes())
            .sum::<usize>()
            + self.parts.capacity() * size_of::<Part>()
            + self.ends.capacity() * size_of::<usize>()
    }
}
