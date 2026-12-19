//! HDF5 files as h5py shows them to a reader, parsed without the
//! interpreter: an open file, its objects, their values, where a dataset's
//! bytes lie, and reads of them.

pub mod chunks;
pub mod layout;
pub mod open;
pub mod read;
pub mod tree;
pub mod values;

pub use crate::io::decline::{Decline, Result, bytes_of, declined, sizes};
pub use crate::io::file::File;
pub use crate::io::value::{Attrs, Value};
pub use tree::{DsInfo, Kind, Obj};
pub use values::Elem;

impl From<hdf5_reader::error::Error> for Decline {
    fn from(error: hdf5_reader::error::Error) -> Decline {
        Decline(error.to_string())
    }
}

/// Deflate's greatest ratio of inflated to stored bytes: a file holds at
/// most this many times its size in values.
pub const INFLATE: u64 = 1032;

/// `count` values of `item` bytes, declined where a file of `size` bytes
/// could not hold them: a size an unwritten or corrupt array states, of
/// which the reader then makes labels.
pub fn held(size: u64, count: u64, item: u64) -> Result<usize> {
    match count.checked_mul(item) {
        Some(bytes) if bytes <= size.saturating_mul(INFLATE) => crate::io::decline::size(count),
        _ => Err(Decline::new("more values than the file could hold")),
    }
}

#[cfg(test)]
pub(crate) fn layout_fixture() -> File {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/h5_layouts.h5"
    );
    File::open(std::path::Path::new(path)).unwrap().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_past_the_file_decline() {
        assert_eq!(held(10, 1290, 8), Ok(1290));
        assert!(held(10, 1291, 8).is_err());
        assert!(held(u64::MAX, u64::MAX, 2).is_err());
    }
}
