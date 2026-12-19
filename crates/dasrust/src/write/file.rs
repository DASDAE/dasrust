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
    /// None once it is in its place.
    written: Option<PathBuf>,
    place: PathBuf,
}

impl Pending {
    /// What `fill` writes, for `path`.
    pub fn write(path: &Path, fill: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<Pending> {
        let named = |e| Error::Io(at(path, e));
        let place = place(path).map_err(named)?;
        let (file, written) = beside(&place).map_err(named)?;
        // from here on, removed if anything fails
        let pending = Pending {
            written: Some(written),
            place,
        };
        if let Ok(there) = fs::metadata(&pending.place) {
            let kept = there.permissions();
            if kept.readonly() {
                let why = io::Error::new(ErrorKind::PermissionDenied, "a read-only file is there");
                return Err(named(why));
            }
            file.set_permissions(kept).map_err(named)?;
        }
        let mut out = BufWriter::with_capacity(1 << 16, Named { path, file });
        fill(&mut out)?;
        out.flush().map_err(Error::Io)?;
        Ok(pending)
    }

    /// The file moved to its place, over what was there.
    pub fn commit(mut self) -> Result<()> {
        if let Some(written) = &self.written {
            fs::rename(written, &self.place).map_err(|e| Error::Io(at(&self.place, e)))?;
        }
        self.written = None;
        Ok(())
    }

    /// Where it goes, links followed.
    pub fn place(&self) -> &Path {
        &self.place
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(written) = &self.written {
            let _ = fs::remove_file(written);
        }
    }
}

/// A file whose errors name the path it is written for.
struct Named<'a> {
    path: &'a Path,
    file: File,
}

impl Write for Named<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.file.write(bytes).map_err(|e| at(self.path, e))
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush().map_err(|e| at(self.path, e))
    }
}

/// An error of the file system's, naming the file.
fn at(path: &Path, error: io::Error) -> io::Error {
    let why = format!("{}: {error}", path.display());
    io::Error::new(error.kind(), why)
}

/// Where a path leads: the file a link names, there or not, not the link;
/// refused where something else than a file is there.
fn place(path: &Path) -> io::Result<PathBuf> {
    let place = match fs::canonicalize(path) {
        Ok(place) => place,
        Err(e) if e.kind() == ErrorKind::NotFound => match fs::read_link(path) {
            Ok(to) => return place(&path.with_file_name("").join(to)),
            Err(_) => path.to_path_buf(),
        },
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_write_names_its_file() {
        // open to be read alone, as the disk of one gone full
        let file = File::open(env!("CARGO_MANIFEST_PATH")).unwrap();
        let path = Path::new("out.mseed");
        let error = Named { path, file }.write_all(b"x").unwrap_err();
        assert!(error.to_string().starts_with("out.mseed: "), "{error}");
    }
}
