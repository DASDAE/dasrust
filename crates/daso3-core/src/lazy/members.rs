//! An array's members as a list of shared chunks, each part of one.

use std::collections::HashMap;
use std::sync::Arc;

use super::block::{Block, Member};
use super::chunk::{Chunk, OUT_START, OUT_STOP};
use super::source::Source;
use crate::coords::numeric::CoordDType;
use crate::error::Result;

/// The members `lo..hi` of a chunk.
#[derive(Clone, Debug)]
pub struct Part {
    pub chunk: Arc<Chunk>,
    pub lo: usize,
    pub hi: usize,
}

impl Part {
    /// Every member of a chunk, where it lies.
    pub fn whole(chunk: Arc<Chunk>) -> Part {
        let hi = chunk.len();
        Part { chunk, lo: 0, hi }
    }

    fn len(&self) -> usize {
        self.hi - self.lo
    }
}

/// What a block keeps of a member: it, what was made of it, or nothing.
pub enum Keep {
    Member,
    Made,
    Neither,
}

/// The members of one array, in placement order.
#[derive(Clone, Debug)]
pub struct Members {
    ndim: usize,
    parts: Vec<Part>,
    /// Where each part's members end among the array's.
    ends: Vec<usize>,
    /// An axis along which each member starts at or after the one before
    /// ends (dascore's concat axis), which searches run along.
    axis: Option<usize>,
}

impl Members {
    /// A block's members, as one chunk.
    pub fn of_block(block: &Block) -> Members {
        let part = Part::whole(Arc::new(Chunk::of_block(block)));
        Members::of_parts(block.ndim(), vec![part], block.concat_axis())
    }

    /// Members from parts, in order, laid along `axis`.
    pub fn of_parts(ndim: usize, parts: Vec<Part>, axis: Option<usize>) -> Members {
        let mut at = 0;
        let ends = parts
            .iter()
            .map(|p| {
                at += p.len();
                at
            })
            .collect();
        Members {
            ndim,
            parts,
            ends,
            axis,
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
        (
            part.chunk.field(OUT_START, axis, local),
            part.chunk.field(OUT_STOP, axis, local),
        )
    }

    /// The members `rows` as a block of `shape` and `dtype`: each as `make`
    /// keeps it, given the member as this array holds it, its source and
    /// cast already the block's, and room to make another.
    pub fn block(
        &self,
        shape: Vec<i64>,
        dtype: CoordDType,
        (low, high): (usize, usize),
        mut make: impl FnMut(&Member, &mut Member) -> Keep,
    ) -> Result<Block> {
        let mut out = Block::empty(shape, dtype, Arc::from(vec![]), Arc::from(vec![]));
        // the sources the block reads, by part and code, made once each
        let mut wanted: Vec<(usize, usize)> = vec![];
        let mut casts: Vec<CoordDType> = vec![];
        let blank = || Member {
            source: 0,
            cast: None,
            out_start: vec![],
            out_stop: vec![],
            src_axis: vec![],
            src_start: vec![],
            src_extent: vec![],
        };
        let (mut member, mut made) = (blank(), blank());
        for (p, part) in self.parts.iter().enumerate() {
            let first = if p == 0 { 0 } else { self.ends[p - 1] };
            let (from, to) = (low.max(first), high.min(self.ends[p]));
            if from >= to {
                continue;
            }
            let chunk = &part.chunk;
            let mut seen: Option<HashMap<usize, u32>> = None;
            let counted = chunk.sources_count_up();
            for local in part.lo + from - first..part.lo + to - first {
                chunk.place(local, &mut member);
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
                member.cast = chunk
                    .cast(local)
                    .map(|c| match casts.iter().position(|x| x == c) {
                        Some(i) => i as u32,
                        None => {
                            casts.push(c.clone());
                            (casts.len() - 1) as u32
                        }
                    });
                match make(&member, &mut made) {
                    Keep::Member => out.push_ref(&member),
                    Keep::Made => out.push_ref(&made),
                    Keep::Neither => {}
                }
            }
        }
        out.sources = Arc::from(self.sources(&wanted)?);
        out.casts = Arc::from(casts);
        Ok(out)
    }

    /// The sources of parts' codes, made a chunk at a time.
    fn sources(&self, wanted: &[(usize, usize)]) -> Result<Vec<Source>> {
        // the wanted are in part order, a run of codes each
        let mut out = Vec::with_capacity(wanted.len());
        let mut codes = vec![];
        for (i, &(p, code)) in wanted.iter().enumerate() {
            codes.push(code);
            if wanted.get(i + 1).is_none_or(|next| next.0 != p) {
                self.parts[p].chunk.sources(&codes, &mut out)?;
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
