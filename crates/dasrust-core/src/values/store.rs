//! Stores: immutable arrays of labels under the id they were hashed with.

use std::any::Any;
use std::fmt;
use std::sync::{Arc, OnceLock};

use super::column::Column;
use super::dtype::DType;
use super::ids::{Json, hash_array};

/// Immutable bytes a store reads: its own copy, or a buffer it borrows (a
/// read-only numpy array the bindings keep alive, which they can ask back
/// for through `as_any`), so converting labels the engine already holds
/// copies nothing.
///
/// # Safety
///
/// Columns read the bytes in place as typed values, so `bytes` must give
/// the same slice, at the same address and of the same length, on every
/// call for as long as the value lives, and nothing may write to those
/// bytes meanwhile.
///
/// ```compile_fail
/// struct Mine;
/// impl dasrust_core::values::store::Held for Mine {
///     fn bytes(&self) -> &[u8] {
///         &[]
///     }
///     fn as_any(&self) -> &dyn std::any::Any {
///         self
///     }
/// }
/// ```
pub unsafe trait Held: Send + Sync + 'static {
    fn bytes(&self) -> &[u8];
    fn as_any(&self) -> &dyn Any;

    /// An object array's items at C-order positions `flat`, an array of
    /// `shape`, as a store: the engine reads no bytes of objects, so what
    /// holds them takes them, and its failure is its own, which the caller
    /// raises. None for any other array.
    fn taken(&self, flat: &[usize], shape: &[usize]) -> Option<Result<Store, Erased>> {
        let _ = (flat, shape);
        None
    }
}

pub type Buffer = Arc<dyn Held>;

/// A value whose type the code carrying it does not name: whoever reads
/// it downcasts to the type its maker put there.
pub type Erased = Arc<dyn Any + Send + Sync>;

/// An array of labels as it came in: its dtype and byte order, its shape,
/// and its C-order bytes, which never change, so its id always names them.
/// Its numbers are read in place, unless they are big-endian, which the
/// engine reads through one native copy. An object array has no bytes the
/// engine reads; its holder keeps it.
pub struct Store {
    id: OnceLock<Arc<str>>,
    pub dtype: DType,
    pub big_endian: bool,
    pub shape: Vec<usize>,
    buffer: Buffer,
    column: OnceLock<Option<Column>>,
}

/// The elements a shape holds, `usize::MAX` for more than can be counted:
/// a shape of blank labels may be larger than memory.
pub fn elements(shape: &[usize]) -> usize {
    if shape.contains(&0) {
        return 0;
    }
    let product = shape.iter().try_fold(1usize, |a, &n| a.checked_mul(n));
    product.unwrap_or(usize::MAX)
}

impl fmt::Debug for Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Store")
            .field("id", &self.id.get())
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .finish()
    }
}

impl Store {
    /// A store of its own copy of these bytes, named by their hash.
    pub fn new(dtype: DType, big_endian: bool, shape: Vec<usize>, bytes: Vec<u8>) -> Store {
        Store::hashed(dtype, big_endian, shape, super::column::owned_buffer(bytes))
    }

    /// A store of these bytes, owned or borrowed, named by their hash,
    /// which is computed when first asked for.
    pub fn hashed(dtype: DType, big_endian: bool, shape: Vec<usize>, buffer: Buffer) -> Store {
        let (id, column) = (OnceLock::new(), OnceLock::new());
        Store {
            id,
            dtype,
            big_endian,
            shape,
            buffer,
            column,
        }
    }

    /// A store under an id taken on trust, as a dump states it.
    pub fn with_id(
        id: Arc<str>,
        dtype: DType,
        big_endian: bool,
        shape: Vec<usize>,
        buffer: Buffer,
    ) -> Store {
        let (column, cell) = (OnceLock::new(), OnceLock::new());
        let _ = cell.set(id);
        Store {
            id: cell,
            dtype,
            big_endian,
            shape,
            buffer,
            column,
        }
    }

    /// The id: `hash_array` of the array as given.
    pub fn id(&self) -> &Arc<str> {
        self.id.get_or_init(|| {
            let descr = Self::descr_json(&self.dtype, self.big_endian);
            hash_array(descr, &self.shape, self.bytes()).into()
        })
    }

    /// A store of a computed column's bytes, shared, named by their hash.
    pub fn from_column(column: &Column, shape: Vec<usize>) -> Store {
        Store::hashed(column.dtype(), false, shape, column.contiguous())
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
        elements(&self.shape)
    }

    pub fn bytes(&self) -> &[u8] {
        self.buffer.bytes()
    }

    /// What holds the bytes.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// The labels as native numbers, for dtypes the engine computes with.
    pub fn column(&self) -> Option<&Column> {
        let read = || Column::from_bytes(&self.dtype, self.big_endian, &self.buffer);
        self.column.get_or_init(read).as_ref()
    }

    /// Whether two stores hold the same array, as `_union_sources` asks.
    pub fn same_array(&self, other: &Store) -> bool {
        let alike = self.dtype == other.dtype && self.big_endian == other.big_endian;
        if !alike || self.shape != other.shape {
            return false;
        }
        match (self.column(), other.column()) {
            (Some(a), Some(b)) => a.array_equal(b, true),
            _ => self.bytes() == other.bytes() && self.dtype.kind() != 'O',
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::Num;
    use crate::values::dtype::{FloatTy, IntTy};

    fn f64_store(bytes: Vec<u8>, big: bool) -> Store {
        Store::new(DType::Float(FloatTy::F64), big, vec![1], bytes)
    }

    #[test]
    fn ids_name_bytes_and_order() {
        let little = f64_store(1.5f64.to_le_bytes().to_vec(), false);
        let big = f64_store(1.5f64.to_be_bytes().to_vec(), true);
        assert_ne!(little.id(), big.id());
        assert_eq!(little.column(), big.column());
        assert!(!little.same_array(&big));
    }

    #[test]
    fn borrowed_bytes_hash_alike() {
        let bytes = 2.5f64.to_le_bytes().to_vec();
        let owned = f64_store(bytes.clone(), false);
        let buffer = crate::values::column::owned_buffer(bytes);
        let borrowed = Store::hashed(DType::Float(FloatTy::F64), false, vec![1], buffer);
        assert_eq!(owned.id(), borrowed.id());
    }

    #[test]
    fn computed_columns_hash_as_numpy_bytes() {
        let column = Column::from_nums(&DType::Int(IntTy::I32), (1..4).map(Num::PyInt)).unwrap();
        let store = Store::from_column(&column, vec![3]);
        let again = Store::new(DType::Int(IntTy::I32), false, vec![3], column.to_bytes());
        assert_eq!(store.id(), again.id());
        assert_eq!(store.bytes(), [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
    }

    #[test]
    fn arrays_without_numbers_compare_by_bytes() {
        let text = |bytes: &[u8]| Store::new(DType::Str(1), false, vec![1], bytes.to_vec());
        assert!(text(b"a\0\0\0").same_array(&text(b"a\0\0\0")));
        assert!(!text(b"a\0\0\0").same_array(&text(b"b\0\0\0")));
        // an object array's bytes are pointers, which never say it is the same
        let object = || {
            let dtype = DType::Opaque(super::super::dtype::Opaque {
                descr: "|O".into(),
                name: "object".into(),
                itemsize: 8,
                kind: 'O',
            });
            Store::new(dtype, false, vec![1], vec![0; 8])
        };
        assert!(!object().same_array(&object()));
    }

    #[test]
    fn a_number_buffer_takes_no_objects() {
        let store = f64_store(vec![0; 8], false);
        assert!(store.buffer().taken(&[0], &[1]).is_none());
        assert!(!store.is_empty());
        assert!(Store::new(DType::Float(FloatTy::F64), false, vec![0], vec![]).is_empty());
        let text = format!("{store:?}");
        assert!(
            text.starts_with("Store {") && text.contains("shape: [1]"),
            "{text}"
        );
    }
}
