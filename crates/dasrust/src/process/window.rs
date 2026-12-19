//! The windows of a call in samples, as `dascore.utils.window` resolves
//! them.

use dasrust_core::error::Kind;
use dasrust_core::manager::CoordManager;
use dasrust_core::units::num::Num;
use dasrust_core::values::text::py_repr;

use super::along::{samples, whole};
use super::amount::Amount;
use super::rate::step_shown;
use super::refused;
use crate::error::Result;

/// The samples of a window along a dimension (`resolve_window`), a plain
/// number in samples where `counted`. A `centred` one has an odd number, a
/// length rounded up to one, and may be longer than the dimension where it
/// is counted.
pub(super) fn window(
    coords: &CoordManager,
    dim: &str,
    amount: &Amount,
    counted: bool,
    centred: bool,
) -> Result<usize> {
    let (number, units) = amount.parts();
    let counted = counted && units.is_none();
    let coord = coords.coord(dim)?;
    let count = match counted {
        true if !centred && matches!(number, Num::Float(_)) => {
            let message = "When samples==True values must be integers.";
            return Err(refused(Kind::Parameter, message));
        }
        true => match number {
            Num::Int(count) => count,
            number => whole(number.float())?,
        },
        false => {
            let numeric = coord.numeric().ok_or_else(|| {
                let message = format!("Coordinate {} holds text, not numbers.", py_repr(dim));
                refused(Kind::Coord, message)
            })?;
            samples(numeric, dim, amount)?
        }
    };
    let length = coord.length()? as i128;
    let shown = amount.shown();
    if count > length && !(counted && centred) {
        let message = format!(
            "value of {shown} with samples={count} results in a window larger than coordinate \
             length of {length}."
        );
        return Err(refused(Kind::Parameter, message));
    }
    if count < 1 {
        let hint = match counted {
            true => "Try increasing its value.".to_string(),
            false => format!(
                "The value is in the units of {dim}, which is sampled every {}; increase it, or \
                 use samples=True to give the window in samples.",
                step_shown(coord)?
            ),
        };
        let message = format!(
            "Window must have at least 1 samples along each dimension. {dim} has {count} \
             samples. {hint}"
        );
        return Err(refused(Kind::Parameter, message));
    }
    let count = match (centred && count % 2 == 0, counted) {
        (false, _) => count,
        (true, true) => {
            let message = format!(
                "Windows must hold an odd number of samples, so that one can be centered on the \
                 sample it belongs to, but {dim} has a value of {count} samples."
            );
            return Err(refused(Kind::Parameter, message));
        }
        (true, false) if count + 1 > length => {
            let message = format!(
                "A window of {shown} along {dim} rounds up to {} samples to be centered, which \
                 is longer than the {length} samples {dim} has.",
                count + 1
            );
            return Err(refused(Kind::Parameter, message));
        }
        (true, false) => count + 1,
    };
    // a window longer than the data has a weight for each of its samples
    let fits = usize::try_from(count).map(|n| (n, Vec::<f64>::new().try_reserve_exact(n)));
    match fits {
        Ok((count, Ok(()))) => Ok(count),
        _ => {
            let message = format!("A window of {count} samples does not fit in memory.");
            Err(refused(Kind::Memory, message))
        }
    }
}
