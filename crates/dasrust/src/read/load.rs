//! Loading a read patch's samples: through one set of kernels for the
//! process, so the files they hold open are bounded, and with why a kernel
//! failed to read them. Moves to the core's `io::native` with reads.

use std::path::Path;
use std::sync::{Arc, LazyLock};

use dasrust_core::error::Error as CoreError;
use dasrust_core::io::kernels::dasdae::DASDAE;
use dasrust_core::io::kernels::{Failure, KERNELS, Kernel, Natives};
use dasrust_core::kernels::dense::Dense;
use dasrust_core::lazy::fill::{self, Host, Place};
use dasrust_core::lazy::jobs::Task;
use dasrust_core::lazy::recipe::Recipe;
use dasrust_core::lazy::source::Source;

use crate::data::Unread;
use crate::error::{Error, Result};

/// The kernels every read's patches load through. One for the process, so
/// the files it holds open, its 64 most recently read, are all a read's
/// patches keep open however many there are.
pub static NATIVES: LazyLock<Arc<Natives>> = LazyLock::new(|| {
    let formats = (KERNELS.iter())
        .filter(|k| k.name() != DASDAE.name())
        .flat_map(|k| k.stands_for())
        .map(|(format, version)| (format.to_uppercase(), version.to_string()))
        .collect();
    Arc::new(Natives::new(formats))
});

/// A read patch's samples, filled through `natives`; where a kernel failed
/// to read them, why: its file's I/O error, or its decline.
pub fn fill(recipe: &Recipe, natives: &Natives) -> Result<Dense> {
    let mut host = Failures {
        natives,
        failed: None,
    };
    let filled = fill::prepare(recipe)?.dense(&mut host, natives);
    filled.map_err(|error| match host.failed {
        Some((_, Failure::Io(error))) => Error::Io(error),
        Some((path, Failure::Declined(why))) => Error::Declined {
            path: path.into(),
            why,
        },
        None => Error::Core(error),
    })
}

/// The host of a read's fill: what the kernels did not read stays unread
/// (`data::Unread`), and the first failure a kernel kept for it is held.
struct Failures<'a> {
    natives: &'a Natives,
    failed: Option<(String, Failure)>,
}

impl Host for Failures<'_> {
    fn read(
        &mut self,
        task: &Task<'_>,
        place: &mut Place<'_>,
    ) -> std::result::Result<(), CoreError> {
        for read in &task.reads {
            let Source::Stored(stored) = read.source else {
                continue;
            };
            if let Some(failure) = self.natives.failure(Path::new(&*stored.path)) {
                self.failed
                    .get_or_insert((stored.path.to_string(), failure));
            }
        }
        Unread.read(task, place)
    }
}
