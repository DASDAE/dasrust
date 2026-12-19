//! dascore's processing methods on a patch. Each works out, as dascore's
//! processor of its name does, what its kernel takes of the coordinates and
//! what the result's coordinates and attrs are, and runs the engine's
//! kernel: the arithmetic is all in `dasrust_core::kernels`. A patch not
//! yet read is read for the method alone: the result is in memory, and the
//! patch stays lazy. One several methods are called on is best loaded first.

mod along;
mod amount;
mod calculus;
mod call;
mod dims;
mod filter;
mod level;
mod notch;
mod rate;
mod taper;

pub use amount::{Amount, Band};
pub use calculus::{Differentiate, Integrate};
pub use dims::Dims;
pub use filter::PassFilter;
pub use level::{Detrend, Norm, Normalize, Trend};
pub use taper::{Edges, Taper};

pub use dasrust_core::kernels::tapers::Window;

use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::CoordManager;

use crate::attrs::Attrs;
use crate::data::Data;
use crate::error::Error;
use crate::ids;
use crate::patch::Patch;
use call::Call;

impl Patch {
    /// The patch an operation made of this one (`PatchProcessor._record`):
    /// the attrs the operation leaves, the call's line added to their
    /// history, and the data id it derives.
    fn processed(&self, attrs: &Attrs, coords: CoordManager, data: Data, call: &Call) -> Patch {
        let attrs = attrs.recorded(call.line());
        let attrs = ids::restamped(&attrs, |base| ids::derived(base, &call.operation()));
        self.made(coords, attrs, data)
    }
}

/// `body` with `T` the type of the samples of a `Float`.
macro_rules! by_float {
    ($float:expr, $t:ident => $body:expr) => {
        match $float {
            dasrust_core::kernels::ops::Float::F32 => {
                type $t = f32;
                $body
            }
            _ => {
                type $t = f64;
                $body
            }
        }
    };
}
use by_float;

/// Why `Data::floats` always views as its float.
const PLACED: &str = "floats the engine reads in place";

/// What dascore refuses, raised as `kind` with its message.
fn refused(kind: Kind, message: impl Into<String>) -> Error {
    CoreError::text(kind, message).into()
}
