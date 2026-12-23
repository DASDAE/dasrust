//! Compute on dense arrays: the kernels dasrust's array backend runs in
//! place of dascore's numpy kernels.

pub use realfft::num_complex::Complex;

pub mod agc;
pub mod calculus;
pub mod chain;
pub mod correlate;
pub mod count;
pub mod dense;
pub mod describe;
pub mod design;
pub mod despike;
pub mod detect;
pub mod edges;
pub mod energy;
pub mod filter;
pub mod iir;
pub mod interpolate;
pub mod lags;
pub mod lanes;
pub mod level;
pub mod missing;
pub mod ops;
pub mod phase_shift;
pub mod pointwise;
pub mod rank;
mod recursive;
pub mod rows;
pub mod samples;
pub mod slope;
pub mod spectral;
pub mod stack;
pub mod stft;
pub mod sum;
pub mod tapers;
pub mod whiten;
pub mod window_rows;
pub mod windows;
