//! What a spool of files was read without: of a directory's, or of those
//! given (`Spool::read`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dasrust_core::relation::Relation;

use super::{Patches, Source, Spool};
use crate::error::Result;
use crate::patch::Patch;
use crate::read::{self, Read, Shift};

/// A file that gave a spool no patch, and why: the error a read of it gives,
/// what kept the walk of its directory from reading it, the format dasrust's
/// Python indexed it as, which no native kernel reads, or that dascore's
/// reader read it; or a file that gave patches, and what of it is in none.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Skipped {
    pub path: PathBuf,
    pub why: String,
    /// Whether the file gave patches all the same, `why` saying what was
    /// left out of it.
    pub partly: bool,
    /// Whether waveforms are missing because their encoding is not read, a
    /// log left out beside them or not. False where that is all that was
    /// left out: records at 0 Hz, whose samples have no times.
    pub undecoded: bool,
}

impl Skipped {
    /// What a read of a file left out of its patches, or why it has none;
    /// None where they hold all of it.
    pub(crate) fn of(path: &Path, read: &Read) -> Option<Skipped> {
        let partly = !read.found.is_empty();
        let why = match &read.left_out {
            Some(why) => why.clone(),
            None if partly => return None,
            None => "it holds no patch".into(),
        };
        Some(Skipped {
            partly,
            undecoded: read.undecoded,
            ..Skipped::whole(path, why)
        })
    }

    /// A file that gave no patch, and why.
    pub(crate) fn whole(path: &Path, why: impl Into<String>) -> Skipped {
        Skipped {
            path: path.to_path_buf(),
            why: why.into(),
            partly: false,
            undecoded: false,
        }
    }
}

/// The patches of files, and what was left out of them.
struct Files {
    patches: Patches,
    skipped: Vec<Skipped>,
}

impl Source for Files {
    fn patch(&self, rows: &Relation, i: usize) -> Result<Patch> {
        self.patches.patch(rows, i)
    }

    fn skipped(&self) -> Result<Vec<Skipped>> {
        Ok(self.skipped.clone())
    }

    fn root(&self) -> bool {
        true
    }
}

impl Spool {
    /// A spool of the patches of these files, a file after another, each as
    /// `read` gives them. A file `read` refuses is refused; one that holds
    /// no patch, or more than its patches do, is in `skipped`.
    ///
    /// ```no_run
    /// # fn main() -> dasrust::Result<()> {
    /// let spool = dasrust::Spool::read(["event.mseed"])?;
    /// for file in spool.skipped()?.iter().filter(|f| f.undecoded) {
    ///     eprintln!("{}: {}", file.path.display(), file.why);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn read<P: AsRef<Path>>(paths: impl IntoIterator<Item = P>) -> Result<Spool> {
        let (mut patches, mut skipped) = (vec![], vec![]);
        for path in paths {
            let read = read::file(path.as_ref(), true, &Shift::default())?;
            skipped.extend(Skipped::of(path.as_ref(), &read));
            patches.extend(read.patches());
        }
        Spool::holding(patches, |patches| Arc::new(Files { patches, skipped }))
    }

    /// The files that gave the spool no patch, or patches of a part of what
    /// they hold (`partly`), as a miniSEED file with records at 0 Hz or in
    /// an encoding that is not read, and why.
    ///
    /// Of a directory spool: the folders the walk of the update that built
    /// or updated its index could not list, where one ran; then, by path,
    /// the files no native kernel read, those dascore indexed as a format
    /// none reads, and those that update read a part of. They are those of
    /// the index as it is when first asked, not as it was opened. Of a spool
    /// of files (`Spool::read`): those files, in the order given. A spool of
    /// patches has none.
    ///
    /// What `select` and `iselect` make of a spool answers as it does, all
    /// its files listed whatever was selected. Where they make its patches
    /// anew, as a text does that some labels of a patch match, it answers
    /// nothing, as a merge's spool does.
    pub fn skipped(&self) -> Result<Vec<Skipped>> {
        self.0.source.skipped()
    }
}
