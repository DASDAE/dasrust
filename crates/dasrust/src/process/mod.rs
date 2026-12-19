//! dascore's processing methods on a patch. Each works out, as dascore's
//! processor of its name does, what its kernel takes of the coordinates and
//! what the result's coordinates and attrs are, and runs the engine's
//! kernel: the arithmetic is all in `dasrust_core::kernels`. A patch not
//! yet read is read for the method alone: the result is in memory, and the
//! patch stays lazy. One several methods are called on is best loaded first.

mod amount;
mod call;
mod filter;
mod notch;
mod rate;

pub use amount::{Amount, Band};
pub use filter::PassFilter;

use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::CoordManager;

use crate::data::Data;
use crate::error::Error;
use crate::ids;
use crate::patch::Patch;
use call::Call;

impl Patch {
    /// The patch an operation made of this one (`PatchProcessor._record`):
    /// the call's line added to the history, and the data id it derives.
    fn processed(&self, coords: CoordManager, data: Data, call: &Call) -> Patch {
        let attrs = self.attrs().recorded(call.line());
        let attrs = ids::restamped(&attrs, |base| ids::derived(base, &call.operation()));
        self.made(coords, attrs, data)
    }
}

/// What dascore refuses, raised as `kind` with its message.
fn refused(kind: Kind, message: impl Into<String>) -> Error {
    CoreError::text(kind, message).into()
}
