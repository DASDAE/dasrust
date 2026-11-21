//! Stores: immutable arrays of labels under the id they were hashed with.

use std::any::Any;
use std::fmt;
use std::sync::{Arc, OnceLock};

use super::column::Column;
use super::dtype::DType;
use crate::ids::{Json, hash_array};

/// Immutable bytes a store reads: its own copy, or a buffer it borrows
/// (a read-only numpy array the bindings keep alive), so converting a
/// coordinate that already names its labels copies nothing.
pub type Buffer = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// An array of labels as it came in: its dtype and byte order, its shape,
/// and its C-order bytes, which never change, so its id always names them.
/// An object array has no bytes the engine can read; the bindings hold it
/// as a foreign payload.
pub struct Store {
    pub id: Arc<str>,
    pub dtype: DType,
    pub big_endian: bool,
    pub shape: Vec<usize>,
    bytes: Buffer,
    pub foreign: Option<Arc<dyn Any + Send + Sync>>,
    column: OnceLock<Option<Column>>,
}

impl fmt::Debug for Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Store")
            .field("id", &self.id)
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .finish()
    }
}

impl Store {
    /// A store of its own copy of these bytes, named by their hash.
    pub fn new(dtype: DType, big_endian: bool, shape: Vec<usize>, bytes: Vec<u8>) -> Store {
        Store::hashed(dtype, big_endian, shape, Arc::new(bytes))
    }

    /// A store of these bytes, owned or borrowed, named by their hash.
    pub fn hashed(dtype: DType, big_endian: bool, shape: Vec<usize>, bytes: Buffer) -> Store {
        let id = hash_array(
            Self::descr_json(&dtype, big_endian),
            &shape,
            (*bytes).as_ref(),
        );
        Store::with_id(id.into(), dtype, big_endian, shape, bytes)
    }

    /// A store under an id taken on trust, as a dump states it.
    pub fn with_id(
        id: Arc<str>,
        dtype: DType,
        big_endian: bool,
        shape: Vec<usize>,
        bytes: Buffer,
    ) -> Store {
        Store {
            id,
            dtype,
            big_endian,
            shape,
            bytes,
            foreign: None,
            column: OnceLock::new(),
        }
    }

    /// A store of labels only the bindings can read.
    pub fn foreign(
        id: Arc<str>,
        dtype: DType,
        shape: Vec<usize>,
        payload: Arc<dyn Any + Send + Sync>,
    ) -> Store {
        let bytes: Buffer = Arc::new(Vec::new());
        Store {
            id,
            dtype,
            big_endian: false,
            shape,
            bytes,
            foreign: Some(payload),
            column: OnceLock::new(),
        }
    }

    /// A store of a computed column, named by its hash.
    pub fn from_column(column: &Column, shape: Vec<usize>) -> Store {
        let store = Store::new(column.dtype(), false, shape, column.to_bytes());
        let _ = store.column.set(Some(column.clone()));
        store
    }

    fn descr_json(dtype: &DType, big_endian: bool) -> Json {
        match dtype {
            DType::Opaque(o) if o.descr.starts_with('[') => Json::Str(o.descr.to_string()),
            other => Json::Str(other.descr(big_endian)),
        }
    }

    /// `dtype.str` as the array was given.
    pub fn descr(&self) -> String {
        self.dtype.descr(self.big_endian)
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// How many labels the first axis holds; a lone 0-d label counts one.
    pub fn len(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Elements in all, over every axis.
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn bytes(&self) -> &[u8] {
        (*self.bytes).as_ref()
    }

    /// The labels as native numbers, for dtypes the engine computes with.
    pub fn column(&self) -> Option<&Column> {
        self.column
            .get_or_init(|| Column::from_bytes(&self.dtype, self.big_endian, self.bytes()))
            .as_ref()
    }

    /// Whether two stores hold the same array, as `_union_sources` asks.
    pub fn same_array(&self, other: &Store) -> bool {
        if self.dtype != other.dtype
            || self.big_endian != other.big_endian
            || self.shape != other.shape
        {
            return false;
        }
        match (self.column(), other.column()) {
            (Some(a), Some(b)) => a.array_equal(b, true),
            _ => self.bytes() == other.bytes() && self.foreign.is_none() && other.foreign.is_none(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::dtype::{FloatTy, IntTy};

    #[test]
    fn ids_name_bytes_and_order() {
        let little = Store::new(
            DType::Float(FloatTy::F64),
            false,
            vec![1],
            1.5f64.to_le_bytes().to_vec(),
        );
        let big = Store::new(
            DType::Float(FloatTy::F64),
            true,
            vec![1],
            1.5f64.to_be_bytes().to_vec(),
        );
        assert_ne!(little.id, big.id);
        assert_eq!(little.column(), big.column());
        assert!(!little.same_array(&big));
    }

    #[test]
    fn borrowed_bytes_hash_alike() {
        let bytes = 2.5f64.to_le_bytes().to_vec();
        let owned = Store::new(DType::Float(FloatTy::F64), false, vec![1], bytes.clone());
        let borrowed = Store::hashed(DType::Float(FloatTy::F64), false, vec![1], Arc::new(bytes));
        assert_eq!(owned.id, borrowed.id);
    }

    #[test]
    fn computed_columns_hash_as_numpy_bytes() {
        let column = Column::Int(vec![1, 2, 3], IntTy::I32);
        let store = Store::from_column(&column, vec![3]);
        let again = Store::new(DType::Int(IntTy::I32), false, vec![3], column.to_bytes());
        assert_eq!(store.id, again.id);
    }
}
