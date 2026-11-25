//! An array of whole stored windows laid end to end along one axis, made
//! from columns: what dascore's `from_columns` and its merges from index
//! rows build, with nothing made per member.

use std::sync::Arc;

use super::chunk::{Chunk, FIELDS, Kept, OUT_START, OUT_STOP, SRC_AXIS, SRC_EXTENT, SRC_START};
use super::columns::{Coded, Ints};
use super::members::{Members, Part, UNSTACKED, every_axis};
use super::recipe::Recipe;
use crate::coords::numeric::CoordDType;

/// Members each reading a window of a stored row, laid whole along `axis`
/// in order and alike on every other axis.
pub struct Laid {
    pub axis: usize,
    /// The array's length on each axis but `axis`, where the entry is not
    /// read.
    pub widths: Vec<i64>,
    /// Each member's length along `axis`, none of them 0.
    pub lengths: Vec<i64>,
    /// Where each member's window starts in its array, per axis.
    pub start: Vec<Ints>,
    /// Each member's whole array, per axis.
    pub extent: Vec<Ints>,
    /// The stored array of `kept` each member reads.
    pub source: Ints,
    pub cast: Coded<Option<CoordDType>>,
    pub kept: Kept,
    pub dtype: CoordDType,
}

impl Laid {
    pub fn recipe(self) -> Recipe {
        let (ndim, axis, count) = (self.widths.len(), self.axis, self.lengths.len());
        assert!(count > 0 && axis < ndim, "members along an axis");
        let mut ends = Vec::with_capacity(count + 1);
        ends.push(0i64);
        for &n in &self.lengths {
            ends.push(ends[ends.len() - 1] + n);
        }
        let (mut start, mut extent) = (self.start.into_iter(), self.extent.into_iter());
        let mut place: Vec<Ints> = Vec::with_capacity(FIELDS * ndim);
        for field in 0..FIELDS {
            for a in 0..ndim {
                place.push(match field {
                    OUT_START if a == axis => Ints::of(&ends[..count]),
                    OUT_STOP if a == axis => Ints::of(&ends[1..]),
                    OUT_START => Ints::same(0),
                    OUT_STOP => Ints::same(self.widths[a]),
                    SRC_AXIS => Ints::same(a as i64),
                    SRC_START => start.next().expect("a start per axis"),
                    SRC_EXTENT => extent.next().expect("an extent per axis"),
                    _ => unreachable!("five fields"),
                });
            }
        }
        let chunk = Chunk::new(
            count,
            place,
            self.source,
            self.cast,
            Some(self.kept),
            Arc::from([]),
        );
        let mut shape = self.widths;
        shape[axis] = ends[count];
        // one member is the whole array, stacked along every axis
        let (along, stacked) = match count {
            1 => (Some(0), every_axis(ndim)),
            _ => (Some(axis), if axis < 64 { 1 << axis } else { UNSTACKED }),
        };
        let members = Members::of_parts(ndim, vec![Part::whole(Arc::new(chunk))], along, stacked);
        Recipe::of_members(members, shape, self.dtype)
    }
}
