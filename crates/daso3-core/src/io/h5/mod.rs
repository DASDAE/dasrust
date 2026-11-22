//! HDF5 files as h5py shows them to a reader, parsed without the
//! interpreter: an open file, its objects, their values, where a dataset's
//! bytes lie, and reads of them.

pub mod layout;
pub mod open;
pub mod read;
pub mod tree;
pub mod values;

pub use open::File;
pub use tree::{DsInfo, Kind, Obj};
pub use values::{Attrs, Elem, Num0, Value};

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

impl From<crate::coords::error::Error> for Decline {
    fn from(error: crate::coords::error::Error) -> Decline {
        Decline(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Decline>;

/// A decline, as a result.
pub fn declined<T>(why: impl Into<String>) -> Result<T> {
    Err(Decline::new(why))
}
