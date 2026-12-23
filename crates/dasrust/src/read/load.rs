//! Loading a read patch's samples: through one set of kernels for the
//! process, so the files they hold open are bounded, and with why a kernel
//! failed to read them. Moves to the core's `io::native` with reads.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};

use dasrust_core::io::kernels::{Failure, KERNELS, Natives};
use dasrust_core::kernels::dense::Dense;
use dasrust_core::lazy::fill::{self, Readers};
use dasrust_core::lazy::recipe::Recipe;
use dasrust_core::lazy::source::Stored;
use dasrust_core::pool::locked;

use crate::data::Unread;
use crate::error::{Error, Result, at};

/// The kernels every read's patches load through. One for the process, so
/// the files it holds open, its 64 most recently read, are all a read's
/// patches keep open however many there are.
pub static NATIVES: LazyLock<Arc<Natives>> = LazyLock::new(|| Arc::new(natives()));

/// The kernels a read's patches load through, holding no file yet.
pub fn natives() -> Natives {
    let formats = (KERNELS.iter())
        .filter(|k| k.name() != super::DASDAE)
        .flat_map(|k| k.stands_for())
        .map(|(format, version)| (format.to_uppercase(), version.to_string()))
        .collect();
    Natives::new(formats)
}

/// A read patch's samples, filled through `natives`; where a kernel failed
/// to read them, why: its file's I/O error, or its decline.
pub fn fill(recipe: &Recipe, natives: &Natives) -> Result<Dense> {
    let reads = Reads {
        natives,
        failed: Mutex::default(),
    };
    let filled = fill::prepare(recipe)?.dense(&mut Unread, &reads);
    filled.map_err(|error| match locked(&reads.failed).pop_first() {
        Some(((path, ..), Failure::Io(error))) => Error::Io(at(Path::new(&*path), error)),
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
struct Reads<'a> {
    natives: &'a Natives,
    failed: Mutex<BTreeMap<Window, Failure>>,
}

impl Readers for Reads<'_> {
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
