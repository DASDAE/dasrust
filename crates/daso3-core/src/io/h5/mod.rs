//! HDF5 files as h5py shows them to a reader, parsed without the
//! interpreter: an open file, its objects, their values, where a dataset's
//! bytes lie, and reads of them.

pub mod chunks;
pub mod layout;
pub mod open;
pub mod read;
pub mod tree;
pub mod values;

pub use crate::io::file::File;
pub use tree::{DsInfo, Kind, Obj};
pub use values::{Attrs, Elem, Value};

/// Why the engine does not read part of a file as h5py does. Declining is
/// a normal answer: the file goes to dascore's reader whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decline(pub String);

impl Decline {
    pub fn new(why: impl Into<String>) -> Decline {
        Decline(why.into())
    }
}

impl From<hdf5_reader::error::Error> for Decline {
    fn from(error: hdf5_reader::error::Error) -> Decline {
        Decline(error.to_string())
    }
}

impl From<crate::error::Error> for Decline {
    fn from(error: crate::error::Error) -> Decline {
        Decline(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Decline>;

/// A decline, as a result.
pub fn declined<T>(why: impl Into<String>) -> Result<T> {
    Err(Decline::new(why))
}

/// A shape a file states, in memory's sizes; declined where one cannot be.
pub fn sizes(shape: &[u64]) -> Result<Vec<usize>> {
    shape.iter().map(|&n| size(n)).collect()
}

/// The bytes `shape`'s samples of `item` bytes take; declined where they
/// overflow the address space, as a corrupt file's may.
pub fn bytes_of(shape: &[u64], item: usize) -> Result<usize> {
    shape
        .iter()
        .try_fold(item, |n, &k| size(k)?.checked_mul(n).ok_or_else(too_large))
}

fn size(n: u64) -> Result<usize> {
    usize::try_from(n).map_err(|_| too_large())
}

fn too_large() -> Decline {
    Decline::new("a size past the address space")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_past_the_address_space_decline() {
        assert_eq!(bytes_of(&[3, 4], 8), Ok(96));
        assert_eq!(bytes_of(&[], 8), Ok(8));
        assert!(bytes_of(&[u64::MAX, 2], 1).is_err());
        assert!(bytes_of(&[1 << 62], 8).is_err());
        assert_eq!(sizes(&[2, 5]), Ok(vec![2, 5]));
    }
}
