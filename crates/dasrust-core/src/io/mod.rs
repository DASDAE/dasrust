//! Native readers: HDF5 read without the C library, other formats' bytes,
//! the formats' detectors, and the kernels that read a format's metadata
//! and data.

pub mod bytes;
pub mod decline;
pub mod detect;
pub mod file;
#[cfg(feature = "hdf5")]
pub mod h5;
pub mod held;
pub mod kernels;
#[cfg(test)]
mod pin;
pub mod plain;
pub mod readers;
pub mod value;
pub mod write;
