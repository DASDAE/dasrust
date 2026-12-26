//! Loading a read patch's samples: from one set of files for the process,
//! so those held open are bounded, and with why a kernel failed to read
//! them. Moves to the core's `io::native` with reads.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};

use dasrust_core::io::kernels::{Failure, Files, KERNELS, Natives};
use dasrust_core::kernels::dense::Dense;
use dasrust_core::lazy::fill::{self, Readers};
use dasrust_core::lazy::recipe::Recipe;
use dasrust_core::lazy::source::Stored;
use dasrust_core::pool::locked;

use crate::data::Unread;
use crate::error::{Error, Result, at};

/// The files every read's patches load from. One set for the process, so the
/// 64 read last are all that patches keep open past a load, however many
/// there are.
pub static FILES: LazyLock<Arc<Files>> = LazyLock::new(Arc::default);

/// The kernels of one fill, which reads from `files`.
fn natives(files: &Arc<Files>) -> Natives {
    let formats = (KERNELS.iter())
        .filter(|k| k.name() != super::DASDAE)
        .flat_map(|k| k.stands_for())
        .map(|(format, version)| (format.to_uppercase(), version.to_string()))
        .collect();
    Natives::over(formats, files.clone())
}

/// A read patch's samples, filled from `files`; where a kernel failed to
/// read them, why: its file's I/O error, or its decline.
pub fn fill(recipe: &Recipe, files: &Arc<Files>) -> Result<Dense> {
    let reads = Reads {
        natives: natives(files),
        failed: Mutex::default(),
    };
    let filled = fill::prepare(recipe)?.dense(&mut Unread, &reads);
    filled.map_err(|error| match locked(&reads.failed).pop_first() {
        Some(((path, ..), Failure::Io(error))) => Error::Io(at(Path::new(&*path), error)),
        Some((_, Failure::Changed(error))) => error.into(),
        Some(((path, ..), Failure::Declined(why))) => Error::Declined {
            path: path.to_string().into(),
            why,
            undecoded: false,
        },
        None => error.into(),
    })
}

/// A window of a stored array: its file's path, its key there, and the
/// samples along each axis.
type Window = (Arc<str>, Arc<str>, Vec<(i64, i64)>);

/// One fill's reads through the kernels, and why those that failed did: the
/// first window of them is named, whichever thread met it. What a kernel
/// did not read, nothing else reads (`data::Unread`).
struct Reads {
    natives: Natives,
    failed: Mutex<BTreeMap<Window, Failure>>,
}

impl Readers for Reads {
    fn claims(&self, stored: &Stored) -> bool {
        self.natives.claims(stored)
    }

    fn read(
        &self,
        stored: &Stored,
        windows: &[(i64, i64)],
        extent: &[i64],
        out: &mut [u8],
    ) -> bool {
        let read = self.natives.attempt(stored, windows, extent, out);
        read.map_err(|why| {
            let window = (stored.path.clone(), stored.key.clone(), windows.to_vec());
            locked(&self.failed).insert(window, why)
        })
        .is_ok()
    }

    fn rows_apart(&self, stored: &Stored) -> bool {
        self.natives.rows_apart(stored)
    }
}
