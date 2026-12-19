//! A file written whole or not at all: beside its place under a name of
//! its own, then moved there.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};

/// The numbers temporary files are named by in this process.
static NEXT: AtomicU64 = AtomicU64::new(0);

/// A file written whole, not yet in its place; dropped before it is, it
/// is removed, and what was in its place stays.
pub struct Pending {
    written: PathBuf,
    place: PathBuf,
}

impl Pending {
    /// What `fill` writes, for `path`.
    pub fn write(path: &Path, fill: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<Pending> {
        let named = |e| at(path, e);
        let place = place(path).map_err(named)?;
        let (file, written) = beside(&place).map_err(named)?;
        // from here on, removed if anything fails
        let pending = Pending { written, place };
        let mut out = BufWriter::with_capacity(1 << 16, file);
        fill(&mut out)?;
        out.flush().map_err(named)?;
        Ok(pending)
    }

    /// The file moved to its place, over what was there.
    pub fn commit(self) -> Result<()> {
        fs::rename(&self.written, &self.place).map_err(|e| at(&self.place, e))
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        // gone once moved
        let _ = fs::remove_file(&self.written);
    }
}

/// An error of the file system's, naming the file.
fn at(path: &Path, error: io::Error) -> Error {
    let why = format!("{}: {error}", path.display());
    Error::Io(io::Error::new(error.kind(), why))
}

/// Where a path leads: the file a link names, not the link; refused where
/// something else than a file is there.
fn place(path: &Path) -> io::Result<PathBuf> {
    let place = match fs::canonicalize(path) {
        Ok(place) => place,
        Err(e) if e.kind() == ErrorKind::NotFound => path.to_path_buf(),
        Err(e) => return Err(e),
    };
    let taken = fs::metadata(&place).is_ok_and(|found| !found.is_file());
    if taken || place.file_name().is_none() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "not a file's path"));
    }
    Ok(place)
}

/// A new file in the folder of `place`, hidden, its name no other's.
fn beside(place: &Path) -> io::Result<(File, PathBuf)> {
    loop {
        let name = format!(".dasrust-{}.tmp", NEXT.fetch_add(1, Ordering::Relaxed));
        let written = place.with_file_name(name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&written)
        {
            Ok(file) => return Ok((file, written)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
}
