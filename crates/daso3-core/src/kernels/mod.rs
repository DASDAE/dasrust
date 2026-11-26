//! Compute on dense arrays: the kernels daso3's array backend runs in
//! place of dascore's numpy kernels.

pub mod calculus;
pub mod chain;
pub mod count;
pub mod dense;
pub mod filter;
pub mod interpolate;
pub mod jobs;
pub mod lanes;
pub mod ops;
pub mod pointwise;
pub mod rows;
pub mod samples;
pub mod spectral;
pub mod sum;
pub mod windows;
