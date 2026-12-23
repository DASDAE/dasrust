//! dascore's processing methods on a patch. Each works out, as dascore's
//! processor of its name does, what its kernel takes of the coordinates and
//! what the result's coordinates and attrs are, and runs the engine's
//! kernel: the arithmetic is all in `dasrust_core::kernels`. A patch not
//! yet read is read for the method alone: the result is in memory, and the
//! patch stays lazy. One several methods are called on is best loaded first.
//! On the lazy backend the kernel waits (`Data::then`), so a method refuses
//! at the call what the coordinates, the shape and the dtype tell, and
//! leaves to its kernel what only the samples do.

mod along;
mod amount;
mod analytic;
mod built;
mod calculus;
mod call;
mod coords;
mod correlate;
mod decimate;
mod dims;
mod dispersion;
mod filter;
mod grown;
mod interpolate;
mod level;
mod notch;
mod rate;
mod resample;
mod spectrum;
mod stalta;
mod stft;
mod taper;
mod units;
mod whiten;
mod window;

pub use amount::{Amount, Band};
pub use calculus::{Differentiate, Integrate};
pub use coords::CoordChange;
pub use correlate::{Correlate, Sources};
pub use decimate::{Antialias, Decimate};
pub use dims::Dims;
pub use dispersion::{Direction, PhaseShift};
pub use filter::PassFilter;
pub use level::{Detrend, Norm, Normalize, Trend};
pub use resample::Resample;
pub use spectrum::Dft;
pub use stalta::Stalta;
pub use stft::Stft;
pub use taper::{Edges, Taper};
pub use whiten::Whiten;

pub use dasrust_core::kernels::tapers::Window;

use std::sync::Arc;

use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::reshape::drop_coords;
use dasrust_core::values::CoordDType;
use dasrust_core::values::text::{py_ints, py_repr, py_tuple};

use crate::attrs::Attrs;
use crate::data::Data;
use crate::error::{Error, Result};
use crate::ids;
use crate::patch::Patch;
use call::{Arg, Call};

/// The attrs an operation leaves, the call's line added to their history, and
/// the data id it derives (`PatchProcessor._record`).
fn recorded(attrs: &Attrs, call: &Call) -> Attrs {
    let attrs = attrs.recorded(call.line());
    ids::restamped(&attrs, |base| ids::derived(base, &call.operation()))
}

impl Patch {
    /// The patch an operation makes of this one, with these attrs, the call
    /// `recorded` in them. `run` makes its samples, of `dtype`.
    fn processed(
        &self,
        attrs: &Attrs,
        coords: CoordManager,
        call: &Call,
        dtype: CoordDType,
        run: impl Fn(&Data) -> Result<Data> + Send + Sync + 'static,
    ) -> Result<Patch> {
        self.computed(call.name(), coords, recorded(attrs, call), dtype, run)
    }

    /// The axis of the one dimension a call names, `given` for it.
    fn one_axis(&self, dim: &str, given: &Arg) -> Result<usize> {
        self.axis_of(dim, given, "exactly one")
    }

    /// The axis of a dimension a call names, `given` for it, of as many as
    /// dascore's takes (`get_dim_axis_value`).
    fn axis_of(&self, dim: &str, given: &Arg, many: &str) -> Result<usize> {
        let at = self.dims().iter().position(|held| held == dim);
        at.ok_or_else(|| self.undimensioned(&[(dim, given.clone())], many))
    }

    /// Refused unless every name is a dimension's, and there is one
    /// (`get_dim_axis_value`).
    fn named(&self, given: &[(&str, Arg)]) -> Result<()> {
        let known = |dim: &str| self.dims().iter().any(|held| held == dim);
        if !given.iter().any(|(dim, _)| known(dim)) {
            return Err(self.undimensioned(given, "at least one"));
        }
        let unknown: Vec<String> = (given.iter().filter(|(dim, _)| !known(dim)))
            .map(|(dim, _)| py_repr(dim))
            .collect();
        if unknown.is_empty() {
            return Ok(());
        }
        let message = format!(
            "The following input dimensions are not found in the patch. {{{}}}",
            unknown.join(", ")
        );
        Err(refused(Kind::PatchCoordinate, message))
    }

    /// What dascore says of a call that names none of the dimensions.
    fn undimensioned(&self, given: &[(&str, Arg)], many: &str) -> Error {
        let shown = |(dim, given): &(&str, Arg)| format!("{}: {}", py_repr(dim), given.repr());
        let message = format!(
            "You must specify {many} dimension name in args or kwargs. You passed the following \
             kwargs: {{{}}} args: () to a patch with dimensions {}",
            given.iter().map(shown).collect::<Vec<_>>().join(", "),
            py_tuple(self.dims())
        );
        refused(Kind::Parameter, message)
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

/// The coordinates once a dimension is sampled anew, the bounds of its old
/// cells left out (`_update_grid`).
fn regridded(coords: CoordManager, dim: &str) -> Result<CoordManager> {
    match coords.cell_edges(dim) {
        None => Ok(coords),
        Some(edges) => {
            let kept = drop_coords(&Arc::new(coords), &edges)?.0;
            Ok(Arc::unwrap_or_clone(kept))
        }
    }
}

/// Refuse `what`, of so many numbers, where there is no memory for them.
fn fits(numbers: Option<usize>, what: &str) -> Result<()> {
    let room = numbers.map(|n| Vec::<f64>::new().try_reserve_exact(n));
    match room {
        Some(Ok(())) => Ok(()),
        _ => Err(refused(
            Kind::Memory,
            format!("{what} do not fit in memory."),
        )),
    }
}

/// The numbers that transforms at `size` samples of `traces` of `n` work in,
/// about: each thread's own buffers, and what it gathers and writes back.
fn working(traces: usize, n: usize, size: usize) -> usize {
    let threads = dasrust_core::pool::planned_for(traces * n);
    threads.min(traces) * 6 * size + dasrust_core::kernels::lanes::staged(traces, n, size + 2)
}

/// Refuse data of `shape`, each sample of so many numbers, where there is no
/// memory for them and the numbers made on the way to them.
fn roomy(shape: &[usize], each: usize, made: usize) -> Result<()> {
    let numbers = (shape.iter()).try_fold(each, |n, &length| n.checked_mul(length));
    let numbers = numbers.and_then(|n| n.checked_add(made));
    fits(numbers, &format!("Data of shape {}", py_ints(shape)))
}

/// What dascore refuses, raised as `kind` with its message.
fn refused(kind: Kind, message: impl Into<String>) -> Error {
    CoreError::text(kind, message).into()
}
