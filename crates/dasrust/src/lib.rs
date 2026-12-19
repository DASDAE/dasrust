//! Patches of DAS and seismic data in Rust, on dasrust's engine: data that
//! is lazy or read in place from the caller's memory, the coordinates
//! labelling it as dascore labels it, and selection by value with dascore's
//! answers. No Python is needed.
//!
//! The stable surface is what this crate defines and the engine types it
//! re-exports below; `docs/design/rust-api.md` states what may change.

mod attrs;
mod coords;
mod data;
mod error;
mod ids;
// a merge lays attrs out by `base_attrs` and plans under `MAX_SHIFT`,
// which are the readers'
#[cfg(all(feature = "spool", feature = "readers"))]
mod merge;
mod patch;
#[cfg(feature = "readers")]
mod read;
mod select;
#[cfg(feature = "spool")]
mod spool;

pub use attrs::{Attrs, Value};
pub use coords::{
    Coordinate, Label, LabelKind, Labels, MAX_INDEX_RUNS, Number, coordinate, coordinates,
    exact_time, labels, manager, range,
};
pub use data::{Data, Element};
pub use error::{EngineError, Error, Result};
pub use patch::Patch;
#[cfg(feature = "readers")]
pub use read::detect::{READERS, Reader, Snapped, order as detection_order};
#[cfg(feature = "readers")]
pub use read::{MAX_SHIFT, base_attrs, get_format, read, scan};
pub use select::{End, Indexer, Query, Range, Samples, iselect_indexers, select_indexers};
#[cfg(feature = "spool")]
pub use spool::Spool;
/// The relation a memory spool of these patches reads, its rows named by
/// `paths`: for the bindings' parity tests, not part of the stable surface.
#[cfg(feature = "spool")]
#[doc(hidden)]
pub use spool::memory::relation;

pub use dasrust_core::coords::Coord;
/// What dascore raises for a refusal: its exception's name less `Error`.
pub use dasrust_core::error::Kind;
pub use dasrust_core::lazy::recipe::Recipe;
pub use dasrust_core::lazy::source::Region;
pub use dasrust_core::manager::CoordManager;
pub use dasrust_core::values::{CoordDType, DType, Num};
/// The exact step, in nanoseconds, `exact_time` takes.
pub use num_rational::Ratio;
