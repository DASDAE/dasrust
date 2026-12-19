//! Quantities a caller states, as numbers of a coordinate's units
//! (`convert_units`), and a filter's bounds in the inverse of them, as
//! dascore reads them (`get_filter_units`): frequencies as they are, and
//! periods or wavelengths turned into them.

use super::num::Num::{self, Int};
use super::registry::{Reads, Unit};
use super::root::{self, convert};
use super::terms::Terms;
use super::{lex, print, tree};
use crate::err;
use crate::error::{Error, Result};

/// A quantity as a caller gives one: a number of these units.
pub type Given<'a> = (Num, &'a str);

/// The bounds `low` and `high` as numbers of `1 / to`, the units of the
/// dimension `dim`; bounds in its own units are inverted and swapped, one
/// alone too. None where the core leaves a unit to pint, and dascore's
/// refusals otherwise.
pub fn inverted(
    [low, high]: [Option<Given>; 2],
    to: Option<&str>,
    dim: &str,
    reads: &mut Reads,
) -> Option<Result<[Option<Num>; 2]>> {
    let Some(to_text) = to else {
        let msg = "Cannot use units on dimension {} because it has no units.";
        return Some(Err(err!(Unit, msg, dim)));
    };
    let to = tree::evaluate(&lex::tokens(to_text)?, reads)?;
    if !to.magnitude.same(Int(1)) {
        let msg = "to_unit must be a unit of magnitude 1, got {}";
        return Some(Err(err!(Unit, msg, to_text)));
    }
    let (low, high) = (read(low, reads)?, read(high, reads)?);
    if let (Some(low), Some(high)) = (&low, &high)
        && !low.1.same(&high.1)
    {
        let (low, high) = (shown(low)?, shown(high)?);
        let msg = "Units must match, {} and {} were provided.";
        return Some(Err(err!(Unit, msg, low, high)));
    }
    let mut out = [None, None];
    let mut swapped = false;
    for (bound, out) in [low, high].into_iter().zip(&mut out) {
        let Some(bound) = bound else { continue };
        match one(bound, &to.units, reads)? {
            Ok((value, flipped)) => {
                *out = Some(value);
                swapped |= flipped;
            }
            Err(refused) => return Some(Err(refused)),
        }
    }
    if swapped {
        out.swap(0, 1);
    }
    Some(Ok(out))
}

/// A quantity as a number of `1 / to`, one of `to` itself inverted
/// (`get_inverted_quant`). None where the core leaves a unit to pint.
pub fn inverse(given: Given, to: &str, reads: &mut Reads) -> Option<Result<Num>> {
    let to = tree::evaluate(&lex::tokens(to)?, reads)?;
    if !to.magnitude.same(Int(1)) {
        return None;
    }
    let given = read(Some(given), reads)??;
    if given.1.0.is_empty() {
        // dascore shows the units here as the quantity it reads them as
        return bare(&given, shown(&(Int(1), to.units))?);
    }
    Some(one(given, &to.units, reads)?.map(|(value, _)| value))
}

type Read = (Num, Terms<Unit>);

/// The quantity a number of units makes.
fn read(given: Option<Given>, reads: &mut Reads) -> Option<Option<Read>> {
    let Some((number, text)) = given else {
        return Some(None);
    };
    let units = tree::evaluate(&lex::tokens(text)?, reads)?;
    Some(Some((number.mul(units.magnitude)?, units.units)))
}

/// A bound as a number of `1 / to`, and whether it was one of `to` itself
/// (`get_inverted_quant`).
fn one((value, units): Read, to: &Terms<Unit>, reads: &mut Reads) -> Option<Result<(Num, bool)>> {
    if units.0.is_empty() {
        return bare(&(value, units), print::pint_str(to)?);
    }
    let target = Terms::default().div(to)?;
    let flipped = root::dims(&units, reads)?.same(&root::dims(to, reads)?);
    let (value, units) = match flipped {
        true if value.is_zero() => return Some(Err(err!(ZeroDivision, "float division by zero"))),
        true => (Int(1).div(value)?, Terms::default().div(&units)?),
        false => (value, units),
    };
    Some(match mismatch(&units, &target, reads)? {
        Some(refused) => Err(refused),
        None => Ok((convert(value, &units, &target, reads)?, flipped)),
    })
}

/// pint's refusal of converting units of one dimensionality to another's.
fn mismatch(units: &Terms<Unit>, to: &Terms<Unit>, reads: &mut Reads) -> Option<Option<Error>> {
    let (from, into) = (root::dims(units, reads)?, root::dims(to, reads)?);
    if from.same(&into) {
        return Some(None);
    }
    let msg = "Cannot convert from '{}' ({}) to '{}' ({})";
    Some(Some(err!(
        Unit,
        msg,
        print::named(units)?,
        print::dimensions(&from)?,
        print::named(to)?,
        print::dimensions(&into)?,
    )))
}

/// A quantity as a number of the units `to` (`convert_units`); None where
/// the core leaves a unit to pint, and dascore's refusals otherwise. A
/// quantity of no units is a number of any.
pub fn converted(given: Given, to: Option<&str>, reads: &mut Reads) -> Option<Result<Num>> {
    let (value, units) = read(Some(given), reads)??;
    if units.0.is_empty() {
        return Some(Ok(value));
    }
    let Some(to) = to.filter(|to| !to.is_empty()) else {
        let msg = "Cannot convert units to_units are not specified";
        return Some(Err(err!(Unit, msg)));
    };
    let target = tree::evaluate(&lex::tokens(to)?, reads)?;
    if !target.magnitude.same(Int(1)) {
        return None;
    }
    if units.same(&target.units) {
        return Some(Ok(value));
    }
    if let Some(refused) = mismatch(&units, &target.units, reads)? {
        return Some(Err(refused));
    }
    // dascore's last factor is a quotient, so a converted int is a float
    let value = convert(value, &units, &target.units, reads)?;
    Some(Ok(Num::Float(value.float())))
}

/// A bound of no units refused beside units shown as `to`.
fn bare<T>(bound: &Read, to: String) -> Option<Result<T>> {
    let msg = "Both inputs must be quantities to get filter parameters. You passed ({}, {})";
    Some(Err(err!(Unit, msg, shown(bound)?, to)))
}

/// A quantity as `str` shows it.
fn shown((value, units): &Read) -> Option<String> {
    Some(print::quantity(*value, &print::pint_str(units)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use Num::Float;

    fn bounds(low: Option<Given>, high: Option<Given>, to: &str) -> Result<[Option<f64>; 2]> {
        let out = inverted([low, high], Some(to), "time", &mut Reads::default());
        out.expect("units the core reads")
            .map(|b| b.map(|n| n.map(Num::float)))
    }

    #[test]
    fn frequencies_stay_and_periods_swap() {
        let hz = |x| Some((Int(x), "Hz"));
        assert_eq!(bounds(hz(1), hz(10), "s").unwrap(), [Some(1.0), Some(10.0)]);
        let s = |x| Some((Int(x), "s"));
        assert_eq!(bounds(s(1), s(10), "s").unwrap(), [Some(0.1), Some(1.0)]);
        assert_eq!(bounds(None, s(10), "s").unwrap(), [Some(0.1), None]);
        let ft = bounds(Some((Int(3), "1/m")), None, "ft").unwrap();
        assert_eq!(ft, [Some(0.9143999999999999), None]);
    }

    #[test]
    fn one_quantity_is_inverted_alone() {
        let one = |given, to| inverse(given, to, &mut Reads::default());
        let value = |given, to| one(given, to).unwrap().unwrap().float();
        assert_eq!(value((Int(60), "Hz"), "s"), 60.0);
        assert_eq!(value((Int(5), "m"), "m"), 0.2);
        assert!(one((Int(5), "m"), "s").unwrap().is_err());
        assert!(one((Int(5), "m"), "10 m").is_none());
        let bare = one((Int(5), "dimensionless"), "s").unwrap().unwrap_err();
        assert!(bare.message().ends_with("You passed (5, 1 s)"));
    }

    #[test]
    fn a_quantity_is_converted_to_the_coordinates_units() {
        let to = |n, units, to| converted((n, units), to, &mut Reads::default()).unwrap();
        assert!(to(Int(15), "m", Some("m")).unwrap().identical(Int(15)));
        assert!(
            to(Int(2), "km", Some("m"))
                .unwrap()
                .identical(Float(2000.0))
        );
        assert!(to(Int(1), "ms", Some("s")).unwrap().identical(Float(0.001)));
        let refused = |units, target| to(Int(1), units, target).unwrap_err().message();
        assert_eq!(
            refused("m", Some("s")),
            "Cannot convert from 'meter' ([length]) to 'second' ([time])"
        );
        let unstated = "Cannot convert units to_units are not specified";
        assert_eq!(refused("m", None), unstated);
    }

    #[test]
    fn refusals_read_as_dascores() {
        let refused = |low, high, to| bounds(low, high, to).unwrap_err().message();
        let hz = Some((Int(1), "Hz"));
        assert_eq!(
            refused(hz, Some((Int(10), "kHz")), "s"),
            "Units must match, 1 Hz and 10 kHz were provided."
        );
        assert_eq!(
            refused(hz, Some((Int(10), "dimensionless")), "s"),
            "Units must match, 1 Hz and 10 were provided."
        );
        assert_eq!(
            refused(Some((Float(0.5), "m**2/s")), None, "s"),
            "Cannot convert from 'meter ** 2 / second' ([length] ** 2 / [time]) \
             to '1 / second' (1 / [time])"
        );
        assert_eq!(
            refused(hz, None, "10 s"),
            "to_unit must be a unit of magnitude 1, got 10 s"
        );
        assert_eq!(
            refused(Some((Int(0), "s")), None, "s"),
            "float division by zero"
        );
    }
}
