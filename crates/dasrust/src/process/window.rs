//! The windows of a call in samples, as `dascore.utils.window` resolves
//! them.

use dasrust_core::error::Kind;
use dasrust_core::manager::CoordManager;
use dasrust_core::units::num::Num;
use dasrust_core::values::text::py_repr;

use super::along::{percent, samples, whole};
use super::amount::Amount;
use super::rate::step_shown;
use super::refused;
use crate::error::{Error, Result};

/// The samples an amount spans along a dimension, a plain number in samples
/// where `counted` (`_to_samples`): no more than the dimension has, but of
/// a `centred` window it is counted for.
fn spanned(
    coords: &CoordManager,
    dim: &str,
    amount: &Amount,
    counted: bool,
    centred: bool,
) -> Result<i128> {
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
    if count > length && !(counted && centred) {
        let message = format!(
            "value of {} with samples={count} results in a window larger than coordinate \
             length of {length}.",
            amount.shown()
        );
        return Err(refused(Kind::Parameter, message));
    }
    Ok(count)
}

/// Why a window of so few samples is none (`_too_small`): its amount in
/// units of the dimension, whose `step` is shown, or in samples.
pub(super) fn too_small(dim: &str, count: i128, least: i128, step: Option<String>) -> Error {
    let hint = match step {
        None => "Try increasing its value.".to_string(),
        Some(step) => format!(
            "The value is in the units of {dim}, which is sampled every {step}; increase it, or \
             use samples=True to give the window in samples."
        ),
    };
    let message = format!(
        "Window must have at least {least} samples along each dimension. {dim} has {count} \
         samples. {hint}"
    );
    refused(Kind::Parameter, message)
}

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
    let count = spanned(coords, dim, amount, counted, centred)?;
    let counted = counted && amount.parts().1.is_none();
    let coord = coords.coord(dim)?;
    if count < 1 {
        let step = (!counted).then(|| step_shown(coord)).transpose()?;
        return Err(too_small(dim, count, 1, step));
    }
    let (length, shown) = (coord.length()? as i128, amount.shown());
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
    held(count)
}

/// The samples of a window, or of its transform, longer than the data
/// maybe, with a number for each.
pub(super) fn held(count: i128) -> Result<usize> {
    let fits = usize::try_from(count).map(|n| (n, Vec::<f64>::new().try_reserve_exact(n)));
    match fits {
        Ok((count, Ok(()))) => Ok(count),
        _ => {
            let message = format!("A window of {count} samples does not fit in memory.");
            Err(refused(Kind::Memory, message))
        }
    }
}

/// How far each window of `size` samples advances (`_resolve_stride`),
/// given how far it reaches into the next: an amount along the dimension,
/// as `window` reads one, or a percent of the window.
pub(super) fn stride(
    coords: &CoordManager,
    dim: &str,
    size: usize,
    overlap: &Amount,
    counted: bool,
) -> Result<usize> {
    let shared = match percent(overlap) {
        Some(part) if !(0.0..=100.0).contains(&part) && !part.is_nan() => {
            let message = format!(
                "Percentage must be between 0 and 100, not {}",
                overlap.shown()
            );
            return Err(refused(Kind::Parameter, message));
        }
        Some(part) => whole((part / 100.0 * size as f64).round_ties_even())?,
        None if overlap.parts().0.float() < 0.0 => {
            return Err(refused(Kind::Parameter, "overlap must be non-negative"));
        }
        None => spanned(coords, dim, overlap, counted, false)?,
    };
    match usize::try_from(size as i128 - shared) {
        Ok(stride) if stride > 0 => Ok(stride),
        _ => Err(refused(
            Kind::Parameter,
            "Window step must be greater than zero.",
        )),
    }
}
