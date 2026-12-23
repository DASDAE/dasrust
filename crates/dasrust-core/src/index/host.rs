//! What an index update asks of its caller: the parts that are Python's
//! until the engine reads every format itself. Each call comes from the
//! calling thread. A call that fails answers its own exception as an
//! `Error::host`, which the update passes up unchanged.

use std::path::{Path, PathBuf};

use crate::error::{Category, Result};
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

/// One unit to scan: its relative path, its absolute path and its stats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scan {
    pub rel: String,
    pub abs: PathBuf,
    pub mtime_ns: i64,
    pub size_bytes: i64,
}

/// What `Host::readers` calls those of dasrust's Python.
pub const OWN_READERS: &str = "dasrust";

/// The caller's side of an update.
pub trait Host {
    /// External index artifacts in this directory are not data sources.
    fn index_map_dir(&mut self) -> Result<Option<PathBuf>> {
        Ok(None)
    }
    /// Whether the host reads under the decode the index recorded when it was
    /// opened, so an index scanned under another since is refused, where
    /// another host starts it again.
    fn keeps_decode(&self) -> bool {
        false
    }
    /// Whose readers scan the files, as messages name them: dasrust's own;
    /// dascore's alone, which key a miniSEED file's patches otherwise; or the
    /// Rust API's, which read fewer formats and leave attrs as read.
    fn readers(&mut self) -> Result<&'static str> {
        Ok(OWN_READERS)
    }
    /// The directory-format check, for each directory.
    fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>>;
    /// Why an acquisition key is refused, if it is.
    fn key_problem(&mut self, value: &str) -> Result<Option<String>>;
    /// Whether one unit converts to the other.
    fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool>;
    /// The records of some units, scanned under the index's decode, their
    /// paths relative to `root`; a unit no reader read gives none.
    fn scan(&mut self, root: &Path, units: &[Scan]) -> Result<Vec<Source>>;
    /// Whether the `scan` that just failed had met a patch first: one of a
    /// unit walked before the one it stopped at, or any once it had walked
    /// every unit.
    fn met_a_patch(&mut self) -> bool {
        false
    }
    /// The sizes of the batches the host scans an update's changed units
    /// in, in order, each written as it is scanned; None for the update's
    /// own batches, which wait for the scan to meet a patch, the last for
    /// the scan's end.
    fn batches(&mut self, _units: &[Scan]) -> Result<Option<Vec<usize>>> {
        Ok(None)
    }
    /// The update's batches are scanned, and written but for those of its
    /// own still waiting: what the scan reports at its end, before they
    /// are. `found` says whether the batches or those an interrupted first
    /// update wrote before gave a patch, and is true of the host's own
    /// batches.
    fn scanned_all(&mut self, _found: bool) -> Result<()> {
        Ok(())
    }
    /// The update's batches are all written.
    fn wrote_all(&mut self) -> Result<()> {
        Ok(())
    }
    /// Begin reporting a scan across all index write batches.
    fn start_scan(&mut self, _total: usize) -> Result<()> {
        Ok(())
    }
    /// Finish reporting, including when scanning or writing failed.
    fn end_scan(&mut self) -> Result<()> {
        Ok(())
    }
    /// Emit a warning.
    fn warn(&mut self, category: Category, message: &str) -> Result<()>;
    /// Report what the walk could not read, as the update's `on_error`
    /// says: warn, raise, or stay quiet. A fatal problem always raises.
    fn report(&mut self, problem: &Problem, path: &Path) -> Result<()>;
    /// Stop if the caller was interrupted.
    fn interrupted(&mut self) -> Result<()>;
    /// Run `work`, which asks nothing of the host, with the caller's
    /// runtime free to run its other threads meanwhile.
    fn detached(&mut self, work: &mut (dyn FnMut() -> Result<()> + Send)) -> Result<()> {
        work()
    }
}

/// `f` run through `host.detached`, for its result.
pub fn detached<T: Send>(host: &mut dyn Host, f: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    let (mut f, mut out) = (Some(f), None);
    host.detached(&mut || {
        out = f.take().map(|f| f());
        Ok(())
    })?;
    out.expect("a host runs the work it is given")
}
