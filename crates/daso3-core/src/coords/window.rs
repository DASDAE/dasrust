//! Windows: a run of labels read from a stored array, by offset and stride.
//! A slice, a stride or a reversal only moves the window, so however far
//! the labels travel they are copied and hashed once.

use std::sync::Arc;

use crate::coords::error::Result;
use crate::err;
use crate::values::{Column, DType, Store};

#[derive(Clone, Debug)]
pub struct Window {
    pub store: Arc<Store>,
    pub count: i64,
    pub offset: i64,
    /// Negative where the window reads its store backwards.
    pub stride: i64,
}

impl Window {
    /// The whole of a store.
    pub fn whole(store: Arc<Store>) -> Window {
        let count = store.len() as i64;
        Window {
            store,
            count,
            offset: 0,
            stride: 1,
        }
    }

    /// The window of the samples `first, first + stride, ...` within this one.
    pub fn window(&self, first: i64, stride: i64, count: i64) -> Window {
        let offset = self.offset + first * self.stride;
        Window {
            store: self.store.clone(),
            count,
            offset,
            stride: self.stride * stride,
        }
    }

    /// Refuse a window reading outside its store (`_check_window`).
    pub fn check(&self) -> Result<()> {
        let length = self.store.len() as i64;
        let last = self.offset + (self.count - 1) * self.stride;
        let inside = 0 <= self.offset.min(last) && self.offset.max(last) < length;
        if self.count < 0 || self.stride == 0 || (self.count != 0 && !inside) {
            return Err(err!(
                Coord,
                "A window of {} samples from {} by {} reads outside its {} stored labels.",
                self.count,
                self.offset,
                self.stride,
                length
            ));
        }
        Ok(())
    }

    /// The shape of the labels the window reads: its count along the first
    /// axis of an N-d store; a 0-d store is its own shape.
    pub fn shape(&self) -> Vec<usize> {
        let mut shape = self.store.shape.clone();
        if let Some(first) = shape.first_mut() {
            *first = self.count as usize;
        }
        shape
    }

    /// Whether this window reads the whole store, in order.
    pub fn is_whole(&self) -> bool {
        self.offset == 0 && self.stride == 1 && self.count as usize == self.store.len()
    }

    /// The labels, flattened in C order, as `dtype` (`_source`): a view of
    /// the store where the dtype is its own and the rows are evenly apart.
    /// None for a store the engine cannot read.
    pub fn values(&self, dtype: &DType) -> Option<Column> {
        let column = self.store.column()?;
        let row = self.store.shape.iter().skip(1).product::<usize>().max(1);
        let (offset, count) = (self.offset as usize, self.count as usize);
        let out = if self.store.ndim() == 0 || self.is_whole() {
            column.clone()
        } else if row == 1 {
            column.window(offset, self.stride as isize, count)
        } else if self.stride == 1 {
            column.window(offset * row, 1, count * row)
        } else {
            let positions: Vec<usize> = (0..self.count)
                .flat_map(|k| {
                    let start = (self.offset + k * self.stride) as usize * row;
                    start..start + row
                })
                .collect();
            column.take(&positions)
        };
        out.cast(dtype)
    }

    /// Whether a window reads on from where its predecessor stopped (`_abuts`).
    pub fn abuts(&self, prev: &Window) -> bool {
        self.store.id() == prev.store.id()
            && self.stride == prev.stride
            && self.offset == prev.offset + prev.count * prev.stride
    }
}
