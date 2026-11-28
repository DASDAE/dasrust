//! One array's members, each "this window of this source fills this box",
//! as columns: dascore's `_Block`.

use std::sync::Arc;

use super::source::Source;
use crate::coords::numeric::CoordDType;

/// The `src_axis` of an output axis no stored axis feeds.
pub const NEW_AXIS: i64 = -1;

/// The members of one array, placed in its output.
///
/// Each axis column holds `ndim` values per member, row by row. A member
/// reads `sources[source[m]]`, through `casts[c]` first where `cast[m]` is
/// `Some(c)`.
#[derive(Clone, Debug)]
pub struct Block {
    pub shape: Vec<i64>,
    pub dtype: CoordDType,
    pub sources: Arc<[Source]>,
    pub casts: Arc<[CoordDType]>,
    pub source: Vec<u32>,
    pub cast: Vec<Option<u32>>,
    pub out_start: Vec<i64>,
    pub out_stop: Vec<i64>,
    pub src_axis: Vec<i64>,
    pub src_start: Vec<i64>,
    pub src_extent: Vec<i64>,
}

/// One member's placement, an axis at a time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    pub source: u32,
    pub cast: Option<u32>,
    pub out_start: Vec<i64>,
    pub out_stop: Vec<i64>,
    pub src_axis: Vec<i64>,
    pub src_start: Vec<i64>,
    pub src_extent: Vec<i64>,
}

impl Block {
    /// A block of no members.
    pub fn empty(
        shape: Vec<i64>,
        dtype: CoordDType,
        sources: Arc<[Source]>,
        casts: Arc<[CoordDType]>,
    ) -> Block {
        Block {
            shape,
            dtype,
            sources,
            casts,
            source: vec![],
            cast: vec![],
            out_start: vec![],
            out_stop: vec![],
            src_axis: vec![],
            src_start: vec![],
            src_extent: vec![],
        }
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn len(&self) -> usize {
        self.source.len()
    }

    pub fn is_empty(&self) -> bool {
        self.source.is_empty()
    }

    fn row(column: &[i64], ndim: usize, m: usize) -> &[i64] {
        &column[m * ndim..(m + 1) * ndim]
    }

    pub fn out_start(&self, m: usize) -> &[i64] {
        Block::row(&self.out_start, self.ndim(), m)
    }

    pub fn out_stop(&self, m: usize) -> &[i64] {
        Block::row(&self.out_stop, self.ndim(), m)
    }

    pub fn src_axis(&self, m: usize) -> &[i64] {
        Block::row(&self.src_axis, self.ndim(), m)
    }

    pub fn src_start(&self, m: usize) -> &[i64] {
        Block::row(&self.src_start, self.ndim(), m)
    }

    pub fn src_extent(&self, m: usize) -> &[i64] {
        Block::row(&self.src_extent, self.ndim(), m)
    }

    pub fn member(&self, m: usize) -> Member {
        Member {
            source: self.source[m],
            cast: self.cast[m],
            out_start: self.out_start(m).to_vec(),
            out_stop: self.out_stop(m).to_vec(),
            src_axis: self.src_axis(m).to_vec(),
            src_start: self.src_start(m).to_vec(),
            src_extent: self.src_extent(m).to_vec(),
        }
    }

    pub fn source_of(&self, m: usize) -> &Source {
        &self.sources[self.source[m] as usize]
    }

    pub fn cast_of(&self, m: usize) -> Option<&CoordDType> {
        self.cast[m].map(|c| &self.casts[c as usize])
    }

    pub fn is_constant(&self, m: usize) -> bool {
        self.source_of(m).is_constant()
    }

    /// Add a member at the end.
    pub fn push(&mut self, member: Member) {
        self.source.push(member.source);
        self.cast.push(member.cast);
        self.out_start.extend(member.out_start);
        self.out_stop.extend(member.out_stop);
        self.src_axis.extend(member.src_axis);
        self.src_start.extend(member.src_start);
        self.src_extent.extend(member.src_extent);
    }

    /// Add a copy of a member at the end.
    pub fn push_ref(&mut self, member: &Member) {
        self.source.push(member.source);
        self.cast.push(member.cast);
        self.out_start.extend_from_slice(&member.out_start);
        self.out_stop.extend_from_slice(&member.out_stop);
        self.src_axis.extend_from_slice(&member.src_axis);
        self.src_start.extend_from_slice(&member.src_start);
        self.src_extent.extend_from_slice(&member.src_extent);
    }

    /// The block holding these members, in this order.
    pub fn take(&self, rows: impl IntoIterator<Item = usize>) -> Block {
        let mut out = Block::empty(
            self.shape.clone(),
            self.dtype.clone(),
            self.sources.clone(),
            self.casts.clone(),
        );
        for m in rows {
            out.push(self.member(m));
        }
        out
    }

    /// Whether the corners are in lexicographic order (ties allowed).
    pub fn is_canonical(&self) -> bool {
        (1..self.len()).all(|m| self.out_start(m - 1) <= self.out_start(m))
    }

    /// The block in canonical placement order; ties keep their order.
    pub fn canonical(self) -> Block {
        if self.is_canonical() {
            return self;
        }
        let mut order: Vec<usize> = (0..self.len()).collect();
        order.sort_by(|a, b| self.out_start(*a).cmp(self.out_start(*b)));
        self.take(order)
    }

    /// Set the source fields of every constant member to its box, as a
    /// constant reads nothing.
    pub fn flatten_constants(&mut self) {
        let ndim = self.ndim();
        for m in 0..self.len() {
            if !self.is_constant(m) {
                continue;
            }
            for a in m * ndim..(m + 1) * ndim {
                self.src_start[a] = 0;
                self.src_extent[a] = if self.src_axis[a] >= 0 {
                    self.out_stop[a] - self.out_start[a]
                } else {
                    0
                };
            }
        }
    }

    /// The first axis along which every member starts at or after the one
    /// before ends: the axis binary searches run along.
    pub fn concat_axis(&self) -> Option<usize> {
        if self.len() < 2 {
            return Some(0).filter(|_| self.ndim() > 0);
        }
        (0..self.ndim())
            .find(|&a| (1..self.len()).all(|m| self.out_start(m)[a] >= self.out_stop(m - 1)[a]))
    }

    /// The number of samples in the output, counted past an i64.
    pub fn size(&self) -> i128 {
        self.shape
            .iter()
            .fold(1, |n, &x| n.saturating_mul(i128::from(x)))
    }
}
