//! Units as dascore reads them through pint, without Python: a unit
//! string parsed as pint parses it, spelled as dascore spells it, compared
//! as `units_match` compares, and converted by pint's own factors
//! (`docs/design/units.md`).
//!
//! Each function answers only where the core reads the string the way
//! pint does, and is None otherwise, for pint to answer: a string outside
//! the core's subset (`lex`), a unit pint warns about or that is not plain
//! multiplicative (offset temperatures, logarithmic units), a magnitude
//! other than one, or anything that makes pint raise.

pub mod bounds;
mod lex;
pub mod num;
mod print;
pub mod registry;
mod root;
#[rustfmt::skip]
mod table;
mod terms;
mod tree;

use num::Num::{self, Int};
use registry::Unit;
use terms::Terms;

/// Units pint reads a string as, where the magnitude is one: None where
/// the core leaves the string to pint, `Some(None)` for no units.
fn units_of(text: Option<&str>) -> Option<Option<(Num, Terms<Unit>)>> {
    let Some(text) = text.filter(|t| !t.is_empty()) else {
        return Some(None);
    };
    let q = tree::evaluate(&lex::tokens(text)?)?;
    q.magnitude
        .same(Int(1))
        .then_some(Some((q.magnitude, q.units)))
}

/// Whether two unit strings read as one quantity: the same magnitude, int or
/// float, and the same units with the same exponents in the same order.
pub fn identical(a: &str, b: &str) -> bool {
    match (units_of(Some(a)), units_of(Some(b))) {
        (Some(Some((x, a))), Some(Some((y, b)))) => x.identical(y) && a.identical(&b),
        _ => false,
    }
}

/// dascore's `get_quantity_str(get_quantity(text))`: the unit string as
/// dascore spells it, `Some(None)` for the empty string. Not each spelling
/// reads back as the units (`identical`): `nmile` (nanomile) is spelled
/// `nmi`, which reads as nautical mile, and `m/m` (magnitude 1.0) is
/// spelled `dimensionless` (magnitude 1).
pub fn spelled(text: &str) -> Option<Option<String>> {
    let Some((_, units)) = units_of(Some(text))? else {
        return Some(None);
    };
    print::spelled(&units).map(Some)
}

/// A quantity as dascore's ids encode one (`_encode_quantity`): the
/// magnitude a unit string reads as, and its units under pint's `~`
/// format, which rounds an exponent dascore's spelling keeps whole; None
/// where the core leaves the string to pint, `Some(None)` for no units.
pub fn encoded(text: &str) -> Option<Option<(Num, String)>> {
    let Some((magnitude, units)) = units_of(Some(text))? else {
        return Some(None);
    };
    Some(Some((magnitude, print::pint_str(&units)?)))
}

/// A number of units as `str` shows the quantity dascore makes of them
/// (`number * get_quantity(text)`); None where the core leaves the string
/// to pint.
pub fn shown(number: Num, text: &str) -> Option<String> {
    let (number, units) = times(number, text)?;
    Some(print::quantity(number, &units))
}

/// `repr` of a number of units, as dascore's messages show one inside a
/// tuple or a dict: `Quantity(1, "hertz")`.
pub fn repr(number: Num, text: &str) -> Option<String> {
    let q = tree::evaluate(&lex::tokens(text)?)?;
    let (number, units) = (number.mul(q.magnitude)?, print::named(&q.units)?);
    let units = if units.is_empty() {
        "dimensionless"
    } else {
        &units
    };
    Some(format!("Quantity({}, \"{units}\")", number.repr()))
}

/// A number of units as the quantity dascore makes of them: its magnitude,
/// and its units as its ids encode them (`encoded`).
pub fn times(number: Num, text: &str) -> Option<(Num, String)> {
    let q = tree::evaluate(&lex::tokens(text)?)?;
    Some((number.mul(q.magnitude)?, print::pint_str(&q.units)?))
}

/// Units times, or over, the product of others, spelled as dascore spells
/// them, a number before them kept; None where the core leaves any to pint.
pub fn joined(text: &str, over: bool, others: &[&str]) -> Option<String> {
    let held = tree::evaluate(&lex::tokens(text)?)?;
    let (mut number, mut units) = (Int(1), Terms::default());
    for other in others {
        let other = tree::evaluate(&lex::tokens(other)?)?;
        number = other.magnitude.mul(number)?;
        units = other.units.mul(&units)?;
    }
    let (number, units) = match over {
        false => (held.magnitude.mul(number)?, held.units.mul(&units)?),
        true => (held.magnitude.div(number)?, held.units.div(&units)?),
    };
    print::stated(number, &units)
}

/// The units along the frequencies of a dimension in units of `text`: one
/// over them, `Hz` for one over a second (`_get_dft_coord_units`); None
/// where the core leaves either to pint.
pub fn frequency(text: &str) -> Option<String> {
    let held = tree::evaluate(&lex::tokens(text)?)?;
    let number = Int(1).div(held.magnitude)?;
    let units = Terms::default().div(&held.units)?;
    let hertz = tree::evaluate(&lex::tokens("Hz")?)?.units;
    let alike = root::dims(&units)?.same(&root::dims(&hertz)?);
    if alike && number.mul(root::factor(&units, &hertz)?)?.same(Int(1)) {
        return print::spelled(&hertz);
    }
    print::stated(number, &units)
}

/// dascore's `units_match` of two unit strings, None or "" for no units.
pub fn matched(a: Option<&str>, b: Option<&str>) -> Option<bool> {
    // pint reads both before comparing, and raises on either
    Some(match (units_of(a)?, units_of(b)?) {
        (None, None) => true,
        (Some((_, a)), Some((_, b))) => a.same(&b),
        _ => false,
    })
}

/// dascore's `conversion_factors(from, to)`: `(mult1, add, mult2)`
/// converting values as `(x * mult1 + add) * mult2`, each the int or float
/// pint gives; `Some(None)` where there is nothing to convert.
pub fn factors(from: Option<&str>, to: Option<&str>) -> Option<Option<[Num; 3]>> {
    let to = units_of(to)?;
    let Some((from_mag, from)) = units_of(from)? else {
        return Some(None);
    };
    // no target raises dascore's UnitError
    let (to_mag, to) = to?;
    if from.same(&to) {
        return Some(None);
    }
    let factor = root::factor(&from, &to)?;
    let mult = Int(1).mul(factor)?.mul(from_mag)?;
    let add = from_mag.mul(Int(0))?.mul(factor)?;
    Some(Some([mult, add, Int(1).div(to_mag)?]))
}

/// dascore's `get_factor_and_unit(text, simplify=True)[1]`: the unit's
/// base units spelled, `Some(None)` for no units.
pub fn simplest(text: Option<&str>) -> Option<Option<String>> {
    let Some(text) = text.filter(|t| !t.is_empty()) else {
        return Some(None);
    };
    let q = tree::evaluate(&lex::tokens(text)?)?;
    let (_, base) = root::base(&q.units)?;
    // to_base_units converts the magnitude as well, which can overflow too
    root::convert(q.magnitude, &q.units, &base)?;
    // dascore validates the unit by reading its spelling back
    let shown = print::pint_str(&base)?;
    if !shown.is_empty() {
        tree::evaluate(&lex::tokens(&shown)?)?;
    }
    print::spelled(&base).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_join_and_divide() {
        assert_eq!(joined("m/s", true, &["s"]).unwrap(), "m / s ** 2");
        assert_eq!(joined("m/s", false, &["s", "km"]).unwrap(), "km * m");
        assert_eq!(joined("m", true, &["m"]).unwrap(), "dimensionless");
        // a number is a float once divided by, as in Python
        assert_eq!(joined("10 m", false, &["s"]).unwrap(), "10 m * s");
        assert_eq!(joined("10 m", true, &["m"]).unwrap(), "10.0");
        assert_eq!(joined("10 m", true, &["m", "s"]).unwrap(), "10.0 / s");
        let segy = joined("11600 nm/m/s", false, &["s"]);
        assert_eq!(segy.unwrap(), "11600.0 nm / m");
        let long = joined("10 m**0.33333333333", false, &["s"]);
        assert_eq!(long.unwrap(), "10.0 m ** 0.33333333333 * s ** 1");
        assert_eq!(joined("degC", false, &["m"]), None);
    }

    #[test]
    fn frequencies_are_one_over_the_units() {
        assert_eq!(frequency("s").unwrap(), "Hz");
        assert_eq!(frequency("m").unwrap(), "1 / m");
        assert_eq!(frequency("ms").unwrap(), "1 / ms");
        assert_eq!(frequency("1/s").unwrap(), "s");
        assert_eq!(frequency("10 m").unwrap(), "0.1 / m");
        assert_eq!(frequency("1000 ms").unwrap(), "Hz");
        assert_eq!(frequency("degC"), None);
    }

    #[test]
    fn spellings_that_read_back_otherwise() {
        let back = |text| {
            let shown = spelled(text).unwrap().unwrap();
            let back = identical(&shown, text);
            (shown, back)
        };
        assert_eq!(back("m"), ("m".into(), true));
        assert_eq!(back("meters/second"), ("m / s".into(), true));
        assert_eq!(back("nmile"), ("nmi".into(), false));
        assert_eq!(back("mm*km"), ("km * mm".into(), false));
        assert_eq!(back("m/m"), ("dimensionless".into(), false));
        assert_eq!(back("m**2.0"), ("m ** 2".into(), false));
    }

    #[test]
    fn quantities_encoded_as_dascore_ids_encode_them() {
        let encoded = |text| {
            let (magnitude, units) = encoded(text).unwrap().unwrap();
            (magnitude.repr(), units)
        };
        assert_eq!(encoded("m / s"), ("1.0".into(), "m / s".into()));
        assert_eq!(encoded("nmi"), ("1".into(), "nmi".into()));
        assert_eq!(encoded("dimensionless"), ("1".into(), String::new()));
        let rounded = encoded("m ** 0.3333333333");
        assert_eq!(rounded, ("1.0".into(), "m ** 0.333333".into()));
        assert!(matches!(super::encoded(""), Some(None)));
        assert!(super::encoded("2 m").is_none());
    }

    #[test]
    fn the_four_answers() {
        assert_eq!(spelled("meter/second"), Some(Some("m / s".into())));
        assert_eq!(spelled(""), Some(None));
        assert_eq!(spelled("10 m"), None);
        assert_eq!(spelled("degC"), None);
        assert_eq!(matched(Some("m"), Some("meter")), Some(true));
        assert_eq!(matched(None, Some("")), Some(true));
        assert_eq!(matched(Some("m"), None), Some(false));
        assert_eq!(matched(Some("m"), Some("100 cm")), None);
        let ft = factors(Some("ft"), Some("m")).unwrap().unwrap();
        assert_eq!(ft[0].float(), 0.30479999999999996);
        assert_eq!(
            factors(Some("m"), Some("meter")).map(|f| f.is_none()),
            Some(true)
        );
        assert_eq!(factors(None, Some("m")).map(|f| f.is_none()), Some(true));
        assert!(factors(Some("m"), None).is_none());
        assert_eq!(simplest(Some("km/ms")), Some(Some("m / s".into())));
        assert_eq!(simplest(Some("g")), Some(Some("kg".into())));
    }

    #[test]
    fn stale_root_units_are_left_to_pint() {
        // a cold build caches strain's root units before dascore makes it
        // a base unit: dimensionless in that session, strain in another
        for text in ["strain", "ϵ", "ε**1.0", "strains"] {
            assert_eq!(simplest(Some(text)), None, "{text}");
        }
        assert_eq!(spelled("strain"), Some(Some("ϵ".into())));
        assert_eq!(simplest(Some("strain/s")), Some(Some("ϵ / s".into())));
    }

    #[test]
    fn overflows_are_left_to_pint() {
        for text in ["g**-1000", "kg**-200", "s/kg**1000"] {
            assert_eq!(simplest(Some(text)), None, "{text}");
        }
        // an exponent of i128's least value, whose magnitude it cannot hold
        for text in [
            "m**((-2)**127)",
            "m**(-85070591730234615865843651857942052864*2)",
        ] {
            assert_eq!(spelled(text), None, "{text}");
            assert_eq!(simplest(Some(text)), None, "{text}");
            assert!(factors(Some(text), Some("m")).is_none(), "{text}");
        }
    }
}
