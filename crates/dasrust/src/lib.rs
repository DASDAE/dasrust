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
mod patch;
mod read;
mod select;

pub use attrs::{Attrs, Value};
pub use coords::{MAX_INDEX_RUNS, Number, exact_time, labels, manager, range};
pub use data::{Data, Element};
pub use error::{Error, Result};
pub use patch::Patch;
pub use read::detect::{READERS, Reader, Snapped, order as detection_order};
pub use read::{MAX_SHIFT, base_attrs, get_format, read, scan};
pub use select::{End, Indexer, Query, Range, Samples, iselect_indexers, select_indexers};

pub use dasrust_core::coords::Coord;
pub use dasrust_core::lazy::recipe::Recipe;
pub use dasrust_core::lazy::source::Region;
pub use dasrust_core::manager::CoordManager;
pub use dasrust_core::values::{CoordDType, DType};
/// The exact step, in nanoseconds, `exact_time` takes.
pub use num_rational::Ratio;
