//! Native readers: HDF5 read without the C library, the formats' detectors,
//! and the kernels that read a format's metadata and data.

pub mod detect;
pub mod h5;
pub mod kernels;
pub mod readers;
