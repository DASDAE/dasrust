//! Patches of DAS and seismic data in Rust, on dasrust's engine: data that
//! is lazy or read in place from the caller's memory, the coordinates
//! labelling it as dascore labels it, and selection by value with dascore's
//! answers. No Python is needed.
//!
//! The stable surface is what this crate defines and the engine types it
//! re-exports below; the repository's
//! [`docs/design/rust-api.md`](https://github.com/DASDAE/dasrust/blob/main/docs/design/rust-api.md)
//! states what may change. Directory spools (`Spool::open`) need the
//! `index` feature, which is not a default; the crate's README lists the
//! features.
//!
//! # What is not said
//!
//! Where dascore warns, nothing is said here. What a read leaves out of a
//! file's patches is in `Spool::skipped`, of a directory or of the files
//! given to `Spool::read`; `read` and `scan` leave it out without a word.
//! Of a directory, a file read in part is listed only by the spool whose
//! update scanned it.
//! `Spool::iter` and `Spool::load_all` pass over a member that a selection
//! leaves no sample of, so they may give fewer than `Spool::len`:
//! `Spool::get` refuses such a member with why. What a caller asked for is not reported either: gaps
//! joined under a merge's `tolerance`, coordinates settled by its `conflict`,
//! and coordinates dropped with the dimension they lie on. A merge keeps the
//! first member's history where they differ.
//! Labels on no even grid state no step (`Coordinate::step`).

mod attrs;
mod coords;
mod data;
mod error;
mod ids;
#[cfg(feature = "index")]
mod index;
#[cfg(feature = "spool")]
mod merge;
mod patch;
mod process;
#[cfg(feature = "readers")]
mod read;
mod select;
#[cfg(feature = "spool")]
mod spool;
#[cfg(feature = "spool")]
mod stream;
#[cfg(feature = "readers")]
mod write;

pub use attrs::{Attrs, Value, base_attrs};
pub use coords::{
    Coordinate, Label, LabelKind, Labels, MAX_INDEX_RUNS, Number, array, coordinate, coordinates,
    durations, exact_time, labels, manager, range, same_coords, times,
};
pub use data::{Backend, Data, Element};
pub use error::{EngineError, Error, Result};
#[cfg(feature = "index")]
pub use index::{Decode, Open};
#[cfg(feature = "spool")]
pub use merge::{Concatenate, Conflict, Merge, Missing, Tolerance};
/// The config defaults a merge plans with, dascore's `patch_kind_attrs`
/// and `sampling_group_tolerance`: for the bindings' guard test, not part
/// of the stable surface.
#[cfg(feature = "spool")]
#[doc(hidden)]
pub use merge::{KINDS, SAMPLING_TOLERANCE};
pub use patch::Patch;
pub use process::{
    Amount, Antialias, Band, CoordChange, Correlate, Decimate, Detrend, Dft, Differentiate, Dims,
    Direction, Edges, Integrate, Norm, Normalize, PassFilter, PhaseShift, Resample, Sources,
    Stalta, Stft, Taper, Trend, Whiten, Window,
};
#[cfg(feature = "readers")]
pub use read::detect::{READERS, Reader, Snapped, order as detection_order};
#[cfg(feature = "readers")]
pub use read::{get_format, read, read_bytes, scan};
pub use select::{End, Indexer, Query, Range, Samples, iselect_indexers, select_indexers};
#[cfg(all(feature = "spool", feature = "readers"))]
pub use spool::Skipped;
#[cfg(feature = "spool")]
pub use spool::Spool;
/// The relation a memory spool of these patches reads, its rows named by
/// `paths`: for the bindings' parity tests, not part of the stable surface.
#[cfg(feature = "spool")]
#[doc(hidden)]
pub use spool::memory::relation;
#[cfg(feature = "spool")]
pub use stream::{Batches, Stream, Windows};
#[cfg(feature = "readers")]
pub use write::{Mseed, Sac};

pub use dasrust_core::coords::Coord;
/// What dascore raises for a refusal: its exception's name less `Error`.
pub use dasrust_core::error::Kind;
/// The version of the directory index this build reads and writes.
#[cfg(feature = "index")]
pub use dasrust_core::index::schema::INDEX_VERSION;
/// How miniSEED encodes integers.
#[cfg(feature = "readers")]
pub use dasrust_core::io::kernels::mseed::write::Coding as MseedEncoding;
/// The samples of an analytic signal or a spectrum.
pub use dasrust_core::kernels::Complex;
pub use dasrust_core::lazy::recipe::Recipe;
pub use dasrust_core::lazy::source::Region;
pub use dasrust_core::manager::CoordManager;
/// The number of threads the engine's pool starts with, None the default,
/// asked for before its first use: true where the pool has not started, or
/// has as many. `DASRUST_NUM_THREADS` overrides it, and a build without
/// `parallel` has the caller's thread alone whatever is asked.
pub use dasrust_core::pool::set_threads;
/// dascore's default `max_shift`, and its text.
pub use dasrust_core::values::tolerance::MAX_SHIFT;
pub use dasrust_core::values::{CoordDType, DType, Num};
/// The exact step, in nanoseconds, `exact_time` takes.
pub use num_rational::Ratio;

/// The README's example, compiled with the doctests.
#[cfg(all(doctest, feature = "readers", feature = "spool"))]
#[doc = include_str!("../README.md")]
struct Readme;
