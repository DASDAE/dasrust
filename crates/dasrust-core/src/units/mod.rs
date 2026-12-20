//! Units as dascore reads them through pint, without Python: a unit
//! string parsed as pint parses it, spelled as dascore spells it, compared
//! as `units_match` compares, and converted by pint's own factors
//! (`docs/design/units.md`).
//!
//! Each function answers only where the core reads the string the way
//! pint does, and is None otherwise, for pint to answer: a string outside
//! the core's subset (`lex`), a unit pint warns about or that is not plain
//! multiplicative (offset temperatures, logarithmic units), a magnitude
//! other than one, or anything that makes pint raise. Each keeps in `reads`
//! the entries of pint's registry its answer rests on, which hold the
//! table's definitions only where nothing has changed them since dascore
//! built it.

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

use std::borrow::Cow;

use num::Num::{self, Int};
use registry::{Reads, Unit};
use terms::Terms;

pub use table::{DASCORE, PINT, REGISTRY, SYSTEM};

/// Units pint reads a string as, where the magnitude is one: None where
/// the core leaves the string to pint, `Some(None)` for no units.
fn units_of(text: Option<&str>, reads: &mut Reads) -> Option<Option<(Num, Terms<Unit>)>> {
    let Some(text) = text.filter(|t| !t.is_empty()) else {
        return Some(None);
    };
    let q = tree::evaluate(&lex::tokens(text)?, reads)?;
    q.magnitude
        .same(Int(1))
        .then_some(Some((q.magnitude, q.units)))
}

/// The quantity pint reads a unit string as: its magnitude, and each
/// unit's canonical name and exponent in pint's order, as a quantity's
/// container holds them; None where the core leaves the string to pint,
/// `Some(None)` for the empty string.
pub fn quantity(text: &str, reads: &mut Reads) -> Option<Option<Named>> {
    let found = units_of(Some(text), reads)?;
    Some(found.map(|(magnitude, units)| {
        let units = units.0.into_iter().map(|(u, e)| (u.name(), e)).collect();
        (magnitude, units)
    }))
}

/// A quantity by its units' names (`quantity`).
pub type Named = (Num, Vec<(Cow<'static, str>, Num)>);

/// dascore's `get_quantity_str(get_quantity(text))`: the unit string as
/// dascore spells it, `Some(None)` for the empty string.
pub fn spelled(text: &str, reads: &mut Reads) -> Option<Option<String>> {
    Some(spelling(text, reads)?.map(|s| s.shown))
}

/// A unit string as dascore spells it (`spelling`).
#[derive(Debug, PartialEq)]
pub struct Spelling {
    pub shown: String,
    /// Whether the spelling reads back as the quantity the string reads as:
    /// the same magnitude, int or float, and the same units with the same
    /// exponents in the same order. `nmile` (nanomile) is spelled `nmi`,
    /// which reads as nautical mile, and `m/m` (magnitude 1.0) is spelled
    /// `dimensionless` (magnitude 1). A spelling of the same tokens, such
    /// as `kHz / mV` of `kHz/mV`, reads back so without a second reading.
    pub back: bool,
    /// Whether pint hashes the quantity, as dascore's model does to units
    /// given (`_to_unit_quantity`), converting it to base units and those
    /// to root units (`root::hashes`): not where a scale overflows a float
    /// (`kg**-200`, `g**200`), nor where the core leaves either to pint.
    pub hashes: bool,
}

/// `spelled`, with whether it reads back and whether pint hashes the
/// quantity (`Spelling`).
pub fn spelling(text: &str, reads: &mut Reads) -> Option<Option<Spelling>> {
    if text.is_empty() {
        return Some(None);
    }
    let tokens = lex::tokens(text)?;
    let q = tree::evaluate(&tokens, reads)?;
    if !q.magnitude.same(Int(1)) {
        return None;
    }
    let shown = print::spelled(&q.units)?;
    let back = lex::tokens(&shown).is_some_and(|again| {
        lex::same(&again, &tokens)
            || tree::evaluate(&again, reads)
                .is_some_and(|b| b.magnitude.identical(q.magnitude) && b.units.identical(&q.units))
    });
    let hashes = root::hashes(q.magnitude, &q.units, reads);
    Some(Some(Spelling {
        shown,
        back,
        hashes,
    }))
}

/// A quantity as dascore's ids encode one (`_encode_quantity`): the
/// magnitude a unit string reads as, and its units under pint's `~`
/// format, which rounds an exponent dascore's spelling keeps whole; None
/// where the core leaves the string to pint, `Some(None)` for no units.
pub fn encoded(text: &str, reads: &mut Reads) -> Option<Option<(Num, String)>> {
    let Some((magnitude, units)) = units_of(Some(text), reads)? else {
        return Some(None);
    };
    Some(Some((magnitude, print::pint_str(&units)?)))
}

/// A number of units as `str` shows the quantity dascore makes of them
/// (`number * get_quantity(text)`); None where the core leaves the string
/// to pint.
pub fn shown(number: Num, text: &str, reads: &mut Reads) -> Option<String> {
    let (number, units) = times(number, text, reads)?;
    Some(print::quantity(number, &units))
}

/// `repr` of a number of units, as dascore's messages show one inside a
/// tuple or a dict: `Quantity(1, "hertz")`.
pub fn repr(number: Num, text: &str, reads: &mut Reads) -> Option<String> {
    let q = tree::evaluate(&lex::tokens(text)?, reads)?;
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
pub fn times(number: Num, text: &str, reads: &mut Reads) -> Option<(Num, String)> {
    let q = tree::evaluate(&lex::tokens(text)?, reads)?;
    Some((number.mul(q.magnitude)?, print::pint_str(&q.units)?))
}

/// Units times, or over, the product of others, spelled as dascore spells
/// them, a number before them kept; None where the core leaves any to pint.
pub fn joined(text: &str, over: bool, others: &[&str], reads: &mut Reads) -> Option<String> {
    let held = tree::evaluate(&lex::tokens(text)?, reads)?;
    let (mut number, mut units) = (Int(1), Terms::default());
    for other in others {
        let other = tree::evaluate(&lex::tokens(other)?, reads)?;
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
pub fn frequency(text: &str, reads: &mut Reads) -> Option<String> {
    let held = tree::evaluate(&lex::tokens(text)?, reads)?;
    let number = Int(1).div(held.magnitude)?;
    let units = Terms::default().div(&held.units)?;
    let hertz = tree::evaluate(&lex::tokens("Hz")?, reads)?.units;
    let alike = root::dims(&units, reads)?.same(&root::dims(&hertz, reads)?);
    if alike
        && number
            .mul(root::factor(&units, &hertz, reads)?)?
            .same(Int(1))
    {
        return print::spelled(&hertz);
    }
    print::stated(number, &units)
}

/// dascore's `units_match` of two unit strings, None or "" for no units.
pub fn matched(a: Option<&str>, b: Option<&str>, reads: &mut Reads) -> Option<bool> {
    // pint reads both before comparing, and raises on either
    Some(match (units_of(a, reads)?, units_of(b, reads)?) {
        (None, None) => true,
        (Some((_, a)), Some((_, b))) => a.same(&b),
        _ => false,
    })
}

/// dascore's `conversion_factors(from, to)`: `(mult1, add, mult2)`
/// converting values as `(x * mult1 + add) * mult2`, each the int or float
/// pint gives; `Some(None)` where there is nothing to convert.
pub fn factors(
    from: Option<&str>,
    to: Option<&str>,
    reads: &mut Reads,
) -> Option<Option<[Num; 3]>> {
    let to = units_of(to, reads)?;
    let Some((from_mag, from)) = units_of(from, reads)? else {
        return Some(None);
    };
    // no target raises dascore's UnitError
    let (to_mag, to) = to?;
    if from.same(&to) {
        return Some(None);
    }
    let factor = root::factor(&from, &to, reads)?;
    let mult = Int(1).mul(factor)?.mul(from_mag)?;
    let add = from_mag.mul(Int(0))?.mul(factor)?;
    Some(Some([mult, add, Int(1).div(to_mag)?]))
}

/// dascore's `get_factor_and_unit(text, simplify=True)[1]`: the unit's
/// base units spelled, `Some(None)` for no units.
pub fn simplest(text: Option<&str>, reads: &mut Reads) -> Option<Option<String>> {
    let Some(text) = text.filter(|t| !t.is_empty()) else {
        return Some(None);
    };
    let q = tree::evaluate(&lex::tokens(text)?, reads)?;
    let (_, base) = root::base(&q.units, reads)?;
    // to_base_units converts the magnitude as well, which can overflow too
    root::convert(q.magnitude, &q.units, &base, reads)?;
    // dascore validates the unit by reading its spelling back
    let shown = print::pint_str(&base)?;
    if !shown.is_empty() {
        tree::evaluate(&lex::tokens(&shown)?, reads)?;
    }
    print::spelled(&base).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    // the answers, their reads aside
    fn spelled(text: &str) -> Option<Option<String>> {
        super::spelled(text, &mut Reads::default())
    }

    fn matched(a: Option<&str>, b: Option<&str>) -> Option<bool> {
        super::matched(a, b, &mut Reads::default())
    }

    fn factors(a: Option<&str>, b: Option<&str>) -> Option<Option<[Num; 3]>> {
        super::factors(a, b, &mut Reads::default())
    }

    fn simplest(text: Option<&str>) -> Option<Option<String>> {
        super::simplest(text, &mut Reads::default())
    }

    #[test]
    fn units_join_and_divide() {
        let joined =
            |text, over, others: &[&str]| joined(text, over, others, &mut Reads::default());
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
        let frequency = |text| frequency(text, &mut Reads::default());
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
            let s = spelling(text, &mut Reads::default()).unwrap().unwrap();
            (s.shown, s.back)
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
            let (magnitude, units) = encoded(text, &mut Reads::default()).unwrap().unwrap();
            (magnitude.repr(), units)
        };
        assert_eq!(encoded("m / s"), ("1.0".into(), "m / s".into()));
        assert_eq!(encoded("nmi"), ("1".into(), "nmi".into()));
        assert_eq!(encoded("dimensionless"), ("1".into(), String::new()));
        let rounded = encoded("m ** 0.3333333333");
        assert_eq!(rounded, ("1.0".into(), "m ** 0.333333".into()));
        assert!(matches!(
            super::encoded("", &mut Reads::default()),
            Some(None)
        ));
        assert!(super::encoded("2 m", &mut Reads::default()).is_none());
    }

    #[test]
    fn spellings_pint_cannot_hash() {
        let hashes = |text| {
            let found = spelling(text, &mut Reads::default());
            found.unwrap().unwrap().hashes
        };
        // within the bound, and past it but replayed (`root::hashes`)
        for text in [
            "m", "strain", "km/ms", "Qm**9", "Qm**10", "kg**-102", "g**102",
        ] {
            assert!(hashes(text), "{text}");
        }
        for text in [
            "kg**-200", "kg**-103", "Qm**11", "g**200", "g**103", "ms**-200",
        ] {
            assert!(!hashes(text), "{text}");
        }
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
