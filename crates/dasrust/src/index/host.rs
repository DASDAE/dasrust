//! The update's host in Rust: the facade's `scan` reads each unit, on the
//! engine's pool, and a unit no native kernel reads gives no records and is
//! kept as skipped, with why. It reads with the native kernels alone, so the
//! update leaves what it reads raw, or not at all, to dasrust's Python
//! (`Host::native_only`). No native format is a directory, so a directory
//! is walked, but one the index holds as a source: dasrust's Python judged
//! it one unit (a Zarr store, an XMLBinary folder), and it is left to that
//! judgment, its stats the stored ones, which only dasrust's Python
//! measures. Acquisition keys are judged by dascore's rule. Its records
//! carry no attr's units, as an attr a read holds with units leaves its
//! attrs raw, so the update never asks it whether two units are
//! compatible. Warnings an update gives are dropped, as a read's are, and
//! nothing reports progress.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use dasrust_core::error::{Category, Error as CoreError, Kind, Result};
use dasrust_core::index::hive::Rules;
use dasrust_core::index::host::{Host, Scan, Unit};
use dasrust_core::index::records::Source;
use dasrust_core::index::walk::Problem;
use dasrust_core::pool;

use super::{Skipped, key, records};
use crate::read::{self, Shift};

/// The host of one update.
#[derive(Default)]
pub struct Native {
    /// dascore's `directory_index_map_dir`, whose files are not data.
    pub map_dir: Option<PathBuf>,
    /// The sources of formats no kernel reads, by path, and the stats
    /// stored for them: a directory the walk finds among them is one unit,
    /// as dasrust's Python indexed it.
    pub units: HashMap<PathBuf, (i64, i64)>,
    /// The units the update scanned.
    pub scanned: usize,
    /// What the walk could not read, and why.
    pub unwalked: Vec<Skipped>,
    /// Why each unit scanned without a patch gave none, and what was left
    /// out of each that gave some.
    pub unread: Vec<Skipped>,
    /// The `max_shift` it reads under; None where the index records a snap
    /// no kernel reads under, so it reads no file and leaves each to
    /// dasrust's Python.
    pub shift: Option<Shift>,
    /// The snap the index records, as it records it.
    snap: String,
    rules: Rules,
}

/// Why no file is read under a snap other than the formats' defaults,
/// which the index records as `snap`.
pub fn under_snap(snap: &str) -> String {
    format!("its index reads files under snap={snap}, which only dascore's readers read under")
}

/// Why a file read gave no patch.
pub fn no_patch(read: read::Read) -> String {
    let left_out = read.left_out;
    left_out.unwrap_or_else(|| "it holds no patch".into())
}

impl Native {
    /// A host whose walk leaves out the files of dascore's index map dir,
    /// takes `units` as they are stored, and reads under the decode the
    /// index records, (snap as JSON, max_shift).
    pub fn new(map_dir: Option<PathBuf>, (snap, max_shift): &(String, f64)) -> Native {
        Native {
            map_dir,
            shift: (snap == "null").then(|| Shift::of(*max_shift)),
            snap: snap.clone(),
            ..Native::default()
        }
    }

    /// The hive pairs a unit's path states, its acquisition key judged.
    fn pairs(&mut self, rel: &str) -> Result<Vec<(String, String)>> {
        let mut rules = std::mem::take(&mut self.rules);
        let pairs = rules.attrs(rel, self);
        self.rules = rules;
        pairs
    }
}

impl Host for Native {
    fn native_only(&self) -> bool {
        true
    }

    fn index_map_dir(&mut self) -> Result<Option<PathBuf>> {
        Ok(self.map_dir.clone())
    }

    fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
        let unit = |d: &PathBuf| match self.units.get(d) {
            Some(&(mtime, size)) => Unit::Stats(mtime, size),
            None => Unit::No,
        };
        Ok(dirs.iter().map(unit).collect())
    }

    fn key_problem(&mut self, value: &str) -> Result<Option<String>> {
        Ok(key::problem(value))
    }

    // never asked: its records carry no units
    fn units_compatible(&mut self, to: &str, from: &str) -> Result<bool> {
        Ok(to == from)
    }

    fn scan(&mut self, _root: &Path, units: &[Scan]) -> Result<Vec<Source>> {
        self.scanned += units.len();
        // under a snap of its own, a file a kernel reads is left unread
        let shift = self.shift.clone().unwrap_or_default();
        let reads = pool::each(units.len(), |k| read::file(&units[k].abs, false, &shift));
        let mut out = vec![];
        for (unit, read) in units.iter().zip(reads) {
            // a record the engine cannot make skips its unit as a read would
            let made = match read {
                Ok(read) if read.found.is_empty() => Err(no_patch(read)),
                Ok(_) if self.shift.is_none() => Err(under_snap(&self.snap)),
                Ok(mut read) => {
                    if let Some(why) = read.left_out.take() {
                        let path = unit.abs.clone();
                        self.unread.push(Skipped {
                            path,
                            why,
                            partly: true,
                        });
                    }
                    let pairs = self.pairs(&unit.rel)?;
                    records::source(unit, read, pairs).map_err(|e| e.to_string())
                }
                Err(e) => Err(e.to_string()),
            };
            match made {
                Ok(source) => out.push(source),
                Err(why) => self.unread.push(Skipped {
                    path: unit.abs.clone(),
                    why,
                    partly: false,
                }),
            }
        }
        Ok(out)
    }

    fn warn(&mut self, _category: Category, _message: &str) -> Result<()> {
        Ok(())
    }

    fn report(&mut self, problem: &Problem, path: &Path) -> Result<()> {
        let why = match problem {
            Problem::Permission => "Permission denied",
            Problem::Loop => "Symlink loop",
            Problem::NotUtf8 => "Name is not valid UTF-8",
            Problem::Fatal(code, text) => {
                let msg = format!("[Errno {code}] {text}: '{}'", path.display());
                return Err(CoreError::text(Kind::Os, msg));
            }
        };
        self.unwalked.push(Skipped {
            path: path.to_path_buf(),
            why: why.to_string(),
            partly: false,
        });
        Ok(())
    }

    fn interrupted(&mut self) -> Result<()> {
        Ok(())
    }
}
