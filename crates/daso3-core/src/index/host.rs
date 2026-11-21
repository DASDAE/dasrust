//! What an index update asks of its caller: the parts that are Python's
//! until the engine reads every format itself. Each call comes from the
//! calling thread. A call that fails keeps its own error and answers
//! `Error::Host`, which the update passes up unchanged.

use std::path::{Path, PathBuf};

use crate::index::error::Result;
use crate::index::records::Source;
use crate::index::walk::Problem;

/// A directory as the directory-format check sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// Not a scan unit: the walk enters it.
    No,
    /// A unit, with the stats that stand for its members'.
    Stats(i64, i64),
    /// A unit whose members cannot be measured: left out, as a file whose
    /// stat fails is.
    Unmeasured,
}

/// A warning's class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    User,
    /// dascore's `DASCoreWarning`.
    Dascore,
}

/// One unit to scan: its relative path, its absolute path and its stats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scan {
    pub rel: String,
    pub abs: PathBuf,
    pub mtime_ns: i64,
    pub size_bytes: i64,
}

/// The caller's side of an update.
pub trait Host {
    /// The directory-format check, for each directory.
    fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>>;
    /// Why an acquisition key is refused, if it is.
    fn key_problem(&mut self, value: &str) -> Result<Option<String>>;
    /// Whether one unit converts to the other.
    fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool>;
    /// The records of some units, scanned under the index's decode, their
    /// paths relative to `root`; a unit no reader read gives none.
    fn scan(&mut self, root: &Path, units: &[Scan]) -> Result<Vec<Source>>;
    /// Emit a warning.
    fn warn(&mut self, category: Category, message: &str) -> Result<()>;
    /// Report what the walk could not read, as the update's `on_error`
    /// says: warn, raise, or stay quiet. A fatal problem always raises.
    fn report(&mut self, problem: &Problem, path: &Path) -> Result<()>;
    /// Stop if the caller was interrupted.
    fn interrupted(&mut self) -> Result<()>;
}
