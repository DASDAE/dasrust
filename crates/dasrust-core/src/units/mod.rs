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
    Some(spelling(text, reads)?.map(|(shown, _)| shown))
}

/// `spelled`, and whether the spelling reads back as the quantity `text`
/// reads as: the same magnitude, int or float, and the same units with the
/// same exponents in the same order. `nmile` (nanomile) is spelled `nmi`,
/// which reads as nautical mile, and `m/m` (magnitude 1.0) is spelled
/// `dimensionless` (magnitude 1). A spelling of the same tokens, such as
/// `kHz / mV` of `kHz/mV`, reads back so without a second reading.
pub fn spelling(text: &str, reads: &mut Reads) -> Option<Option<(String, bool)>> {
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
    Some(Some((shown, back)))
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
    fn spellings_that_read_back_otherwise() {
        let back = |text| spelling(text, &mut Reads::default()).unwrap().unwrap();
        assert_eq!(back("m"), ("m".into(), true));
        assert_eq!(back("meters/second"), ("m / s".into(), true));
        assert_eq!(back("nmile"), ("nmi".into(), false));
        assert_eq!(back("mm*km"), ("km * mm".into(), false));
        assert_eq!(back("m/m"), ("dimensionless".into(), false));
        assert_eq!(back("m**2.0"), ("m ** 2".into(), false));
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
