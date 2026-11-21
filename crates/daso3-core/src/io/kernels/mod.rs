//! The native kernels: formats whose metadata and data the engine reads
//! itself, and the reader the lazy fill asks for stored members of them.

pub mod dasdae;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::coords::numeric::CoordDType;
use crate::io::h5::{Decline, File, Result};
use crate::io::readers::Mirror;
use crate::lazy::fill::Readers;
use crate::lazy::source::Stored;

/// A format the engine reads natively.
pub trait Kernel: Sync {
    /// The kernel's name.
    fn name(&self) -> &'static str;
    /// The dascore (format, version) pairs the kernel stands for.
    fn stands_for(&self) -> &'static [(&'static str, &'static str)];
    /// The dascore definitions it replaces, beyond detection's.
    fn mirrors(&self) -> &'static [Mirror];
    /// Read a window (half-open per stored axis) of the array a key names,
    /// stored as `dtype`, into `out` as stored, its byte order kept.
    fn read(
        &self,
        file: &File,
        key: &str,
        windows: &[(u64, u64)],
        dtype: &CoordDType,
        out: &mut [u8],
    ) -> Result<()>;
}

static READS: AtomicUsize = AtomicUsize::new(0);

/// How many windows native kernels have read so far.
pub fn reads() -> usize {
    READS.load(Ordering::Relaxed)
}

/// Every kernel.
pub const KERNELS: [&dyn Kernel; 1] = [&dasdae::DASDAE];

/// The kernel standing for a dascore format and version.
pub fn kernel(format: &str, version: &str) -> Option<&'static dyn Kernel> {
    KERNELS.iter().copied().find(|k| {
        k.stands_for()
            .iter()
            .any(|(f, v)| f.eq_ignore_ascii_case(format) && *v == version)
    })
}

/// The kernels a fill may read stored members with, and the files they
/// opened, each once per fill.
#[derive(Default)]
pub struct Natives {
    /// The (format, version) pairs read natively, uppercased formats.
    pub formats: Vec<(String, String)>,
    files: Mutex<HashMap<PathBuf, Arc<File>>>,
}

impl Natives {
    pub fn new(formats: Vec<(String, String)>) -> Natives {
        Natives {
            formats,
            files: Mutex::new(HashMap::new()),
        }
    }

    /// Hold an open file, so a read reuses it.
    pub fn hold(&self, file: Arc<File>) {
        let mut files = self.files.lock().unwrap_or_else(|e| e.into_inner());
        files.insert(file.path.clone(), file);
    }

    fn file(&self, path: &Path) -> Result<Arc<File>> {
        if let Some(found) = self
            .files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(path)
        {
            return Ok(found.clone());
        }
        let opened = Arc::new(File::open(path)?.ok_or_else(|| Decline::new("not HDF5"))?);
        let mut files = self.files.lock().unwrap_or_else(|e| e.into_inner());
        Ok(files.entry(path.to_path_buf()).or_insert(opened).clone())
    }

    fn kernel_of(&self, stored: &Stored) -> Option<&'static dyn Kernel> {
        let format = stored.format.to_uppercase();
        let ours = self
            .formats
            .iter()
            .any(|(f, v)| *f == format && **v == *stored.version);
        ours.then(|| kernel(&format, &stored.version)).flatten()
    }
}

impl Readers for Natives {
    fn claims(&self, stored: &Stored) -> bool {
        self.kernel_of(stored).is_some()
    }

    fn read(&self, stored: &Stored, windows: &[(i64, i64)], out: &mut [u8]) -> bool {
        let Some(kernel) = self.kernel_of(stored) else {
            return false;
        };
        let mut run = || -> Result<()> {
            let file = self.file(Path::new(&*stored.path))?;
            // the file a patch's metadata were read from, or none
            if stored.stat.is_some_and(|s| s != file.stat) {
                return Err(Decline::new("a file changed since it was read"));
            }
            let windows: Vec<(u64, u64)> = windows
                .iter()
                .map(|(a, z)| (*a as u64, *z as u64))
                .collect();
            kernel.read(&file, &stored.key, &windows, &stored.dtype, out)
        };
        let done = run().is_ok();
        if done {
            READS.fetch_add(1, Ordering::Relaxed);
        }
        done
    }
}
