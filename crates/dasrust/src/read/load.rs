//! Loading a read patch's samples: through one set of kernels for the
//! process, so the files they hold open are bounded, and with why a kernel
//! failed to read them. Moves to the core's `io::native` with reads.

use std::path::Path;
use std::sync::{Arc, LazyLock};

use dasrust_core::io::kernels::{Attempts, Failure, KERNELS, Natives};
use dasrust_core::kernels::dense::Dense;
use dasrust_core::lazy::fill;
use dasrust_core::lazy::recipe::Recipe;

use crate::data::Unread;
use crate::error::{Error, Result, at};

/// The kernels every read's patches load through. One for the process, so
/// the files it holds open, its 64 most recently read, are all a read's
/// patches keep open however many there are.
pub static NATIVES: LazyLock<Arc<Natives>> = LazyLock::new(|| {
    let formats = (KERNELS.iter())
        .filter(|k| k.name() != super::DASDAE)
        .flat_map(|k| k.stands_for())
        .map(|(format, version)| (format.to_uppercase(), version.to_string()))
        .collect();
    Arc::new(Natives::new(formats))
});

/// A read patch's samples, filled through `natives`; where a kernel failed
/// to read them, why: its file's I/O error, or its decline.
pub fn fill(recipe: &Recipe, natives: &Natives) -> Result<Dense> {
    let reads = Attempts::new(natives);
    let filled = fill::prepare(recipe)?.dense(&mut Unread, &reads);
    filled.map_err(|error| match reads.failure() {
        Some((path, Failure::Io(error))) => Error::Io(at(Path::new(&*path), error)),
        Some((path, Failure::Declined(why))) => Error::Declined {
            path: path.to_string().into(),
            why,
        },
        None => error.into(),
    })
}
