//! Windows: a run of labels read from a stored array, by offset and stride.
//! A slice, a stride or a reversal only moves the window, so however far
//! the labels travel they are copied and hashed once.

use std::sync::Arc;

use crate::err;
use crate::error::Result;
use crate::values::{Column, DType, NumError, Store};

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

    /// The window of the samples `first, first + stride, ...` within this
    /// one. A stride past an i64 is held at its limit: it only steps a
    /// window of one sample, where no step is taken.
    pub fn window(&self, first: i64, stride: i64, count: i64) -> Window {
        let offset = self
            .offset
            .saturating_add(first.saturating_mul(self.stride));
        Window {
            store: self.store.clone(),
            count,
            offset,
            stride: self.stride.saturating_mul(stride),
        }
    }

    /// Refuse a window reading outside its store (`_check_window`), its
    /// last sample found without overflow.
    pub fn check(&self) -> Result<()> {
        let length = self.store.len() as i128;
        let (offset, count, stride) =
            (self.offset as i128, self.count as i128, self.stride as i128);
        let last = offset + (count - 1) * stride;
        let inside = 0 <= offset.min(last) && offset.max(last) < length;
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
    /// None for a store the engine cannot read; a time past int64 in
    /// `dtype`'s unit is refused, as `astype` refuses it.
    pub fn values(&self, dtype: &DType) -> std::result::Result<Option<Column>, NumError> {
        let Some(column) = self.store.column() else {
            return Ok(None);
        };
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
        out.try_cast(dtype)
    }

    /// Whether a window reads on from where its predecessor stopped (`_abuts`).
    pub fn abuts(&self, prev: &Window) -> bool {
        let next = prev.offset as i128 + prev.count as i128 * prev.stride as i128;
        self.store.id() == prev.store.id()
            && self.stride == prev.stride
            && self.offset as i128 == next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_past_its_store_is_refused_however_far() {
        let store = Arc::new(Store::new(
            DType::Float(crate::values::FloatTy::F64),
            false,
            vec![1],
            vec![0; 8],
        ));
        let far = Window {
            store: store.clone(),
            count: 5,
            offset: 0,
            stride: 1 << 62,
        };
        assert!(far.check().is_err());
        let one = Window {
            count: 1,
            ..far.clone()
        };
        assert!(one.check().is_ok());
        let stepped = one.window(0, 4, 1);
        assert!(stepped.check().is_ok());
        assert!(!stepped.abuts(&far));
    }

    #[test]
    fn rows_of_a_2d_store_in_c_order() {
        let labels = Column::i64s((0..12).collect());
        let store = Arc::new(Store::from_column(&labels, vec![4, 3]));
        let rows = |offset, count, stride| {
            let w = Window {
                store: store.clone(),
                count,
                offset,
                stride,
            };
            let out = w.values(&DType::I64).unwrap().unwrap();
            (0..out.len())
                .map(|i| out.get(i).as_f64() as i64)
                .collect::<Vec<_>>()
        };
        // np.arange(12).reshape(4, 3)[1:3].ravel() and [::2].ravel()
        assert_eq!(rows(1, 2, 1), vec![3, 4, 5, 6, 7, 8]);
        assert_eq!(rows(0, 2, 2), vec![0, 1, 2, 6, 7, 8]);
    }
}
