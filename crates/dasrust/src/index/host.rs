//! The update's host in Rust: the facade's `scan` reads each unit, on the
//! engine's pool, and a unit no native kernel reads gives no records and is
//! kept as skipped, with why. No native format is a directory, so every
//! directory is walked. Acquisition keys are judged by dascore's rule. Its
//! records carry no attr's units, as an attr a read holds with units leaves
//! its attrs raw, so the update never asks it whether two units are
//! compatible. Warnings an update gives are dropped, as a read's are, and
//! nothing reports progress.

use std::path::{Path, PathBuf};

use dasrust_core::error::{Category, Error as CoreError, Kind, Result};
use dasrust_core::index::hive::Rules;
use dasrust_core::index::host::{Host, Scan, Unit};
use dasrust_core::index::records::Source;
use dasrust_core::index::walk::Problem;
use dasrust_core::pool;

use super::{key, records};
use crate::error::Error;
use crate::read::{self, Shift};
use crate::spool::Skipped;

/// What the Rust API's indexes name its readers (`Host::readers`): a build
/// without the HDF5 formats cannot read what one with them lists.
pub const READERS: &str = match cfg!(feature = "hdf5") {
    true => "the Rust API",
    false => "the hdf5-free Rust API",
};

/// The host of one update.
#[derive(Default)]
pub struct Native {
    /// dascore's `directory_index_map_dir`, whose files are not data.
    pub map_dir: Option<PathBuf>,
    /// The units the update scanned.
    pub scanned: usize,
    /// What the walk could not read, and why.
    pub unwalked: Vec<Skipped>,
    /// Why each unit scanned without a patch gave none, and what was left
    /// out of each that gave some.
    pub unread: Vec<Skipped>,
    /// The `max_shift` it reads under.
    pub shift: Shift,
    rules: Rules,
}

/// A file whose read was refused.
pub fn refused(path: &Path, why: &Error) -> Skipped {
    let undecoded = matches!(
        why,
        Error::Declined {
            undecoded: true,
            ..
        }
    );
    Skipped {
        undecoded,
        ..Skipped::whole(path, why.to_string())
    }
}

impl Native {
    /// A host whose walk leaves out the files of dascore's index map dir, and
    /// which reads under `max_shift`.
    pub fn new(map_dir: Option<PathBuf>, max_shift: f64) -> Native {
        Native {
            map_dir,
            shift: Shift::of(max_shift),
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
    fn keeps_decode(&self) -> bool {
        true
    }

    fn readers(&mut self) -> Result<&'static str> {
        Ok(READERS)
    }

    fn index_map_dir(&mut self) -> Result<Option<PathBuf>> {
        Ok(self.map_dir.clone())
    }

    fn units(&mut self, dirs: &[PathBuf]) -> Result<Vec<Unit>> {
        Ok(vec![Unit::No; dirs.len()])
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
        let shift = &self.shift;
        let reads = pool::each(units.len(), |k| read::file(&units[k].abs, false, shift));
        let mut out = vec![];
        for (unit, read) in units.iter().zip(reads) {
            let skipped = match read {
                Err(e) => Some(refused(&unit.abs, &e)),
                Ok(read) if read.found.is_empty() => Skipped::of(&unit.abs, &read),
                Ok(read) => {
                    let left_out = Skipped::of(&unit.abs, &read);
                    let pairs = self.pairs(&unit.rel)?;
                    match records::source(unit, read, pairs) {
                        Ok(source) => {
                            out.push(source);
                            left_out
                        }
                        // a record the engine cannot make skips its unit as a
                        // read would
                        Err(e) => Some(Skipped::whole(&unit.abs, e.to_string())),
                    }
                }
            };
            self.unread.extend(skipped);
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
        self.unwalked.push(Skipped::whole(path, why));
        Ok(())
    }

    fn interrupted(&mut self) -> Result<()> {
        Ok(())
    }
}
