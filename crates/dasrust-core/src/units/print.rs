//! Units spelled as dascore spells them (`_unit_to_str`): pint's `str` of
//! a unit under dascore's default format `~`, or, where that format would
//! round an exponent, dascore's own term-by-term form.

use super::num::Num::{self, Float, Int};
use super::registry::Unit;
use super::table::DIMS;
use super::terms::Terms;

/// dascore's `_unit_to_str`: pint's spelling, "dimensionless" for none,
/// or each term with its full exponent where pint's six digits would round
/// one. None where pint's lookup of a symbol warns.
pub fn spelled(units: &Terms<Unit>) -> Option<String> {
    if units.0.iter().any(|&(_, e)| rounded(e)) {
        return exact(units);
    }
    let text = pint_str(units)?;
    Some(if text.is_empty() {
        "dimensionless".into()
    } else {
        text
    })
}

/// dascore's `_has_rounded_exponent` of one exponent.
fn rounded(exp: Num) -> bool {
    let f = exp.float();
    Float(f).general().parse::<f64>().ok() != Some(f)
}

/// dascore's `_exact_unit_str`: terms in pint's order, each `symbol **
/// exponent`, a whole exponent as an int.
fn exact(units: &Terms<Unit>) -> Option<String> {
    let mut terms = vec![];
    for &(unit, exp) in &units.0 {
        let power = exp.float();
        let written = if power.fract() == 0.0 {
            (power.abs() < 9e15).then(|| Int(power as i128).repr())?
        } else {
            Float(power).repr()
        };
        terms.push(format!("{} ** {written}", unit.symbol()?));
    }
    Some(terms.join(" * "))
}

/// pint's `str` of a unit under the `~` format: symbols, the positive
/// powers then each negative one divided out, each side in the order of
/// the canonical names, exponents by `format(abs(e), "n")`.
pub fn pint_str(units: &Terms<Unit>) -> Option<String> {
    let mut items = vec![];
    for &(unit, exp) in &units.0 {
        items.push((unit.symbol()?, exp, unit.name()));
    }
    items.sort_by(|a, b| a.2.cmp(&b.2));
    layout(items.iter().map(|(symbol, exp, _)| (&**symbol, *exp)))
}

/// pint's `str` of a unit under its long format: as `pint_str`, by name.
pub fn named(units: &Terms<Unit>) -> Option<String> {
    let mut items: Vec<_> = units.0.iter().map(|&(u, e)| (u.name(), e)).collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    layout(items.iter().map(|(name, exp)| (&**name, *exp)))
}

/// pint's `str` of a dimensionality, in its own order.
pub fn dimensions(dims: &Terms<u8>) -> Option<String> {
    if dims.0.is_empty() {
        return Some("dimensionless".into());
    }
    layout(dims.0.iter().map(|&(d, e)| (DIMS[d as usize].name, e)))
}

/// pint's `str` of a quantity under the `~` format: the magnitude, then
/// the units, a leading `1 /` as `/`.
pub fn quantity(magnitude: Num, units: &str) -> String {
    let number = magnitude.repr();
    match units {
        "" => number,
        _ => format!("{number} {}", units.strip_prefix("1 ").unwrap_or(units)),
    }
}

/// dascore's `get_quantity_str` of a quantity: its units alone where its
/// number is one.
pub fn stated(magnitude: Num, units: &Terms<Unit>) -> Option<String> {
    if magnitude.same(Int(1)) {
        return spelled(units);
    }
    if units.0.iter().any(|&(_, e)| rounded(e)) {
        return Some(format!(
            "{} {}",
            Float(magnitude.float()).repr(),
            exact(units)?
        ));
    }
    Some(quantity(magnitude, &pint_str(units)?))
}

/// Terms with exponents as pint writes them: the positive powers, then
/// each negative one divided out.
fn layout<'a>(items: impl Iterator<Item = (&'a str, Num)>) -> Option<String> {
    let (down, up): (Vec<_>, Vec<_>) = items.partition(|(_, exp)| exp.negative());
    let term = |&(text, exp): &(&str, Num), one: Num| match exp.same(one) {
        true => Some(text.to_string()),
        false => Some(format!("{text} ** {}", exp.abs()?.general())),
    };
    let up: Vec<String> = up.iter().map(|t| term(t, Int(1))).collect::<Option<_>>()?;
    let down: Vec<String> = (down.iter())
        .map(|t| term(t, Int(-1)))
        .collect::<Option<_>>()?;
    let mut out = match (up.is_empty(), down.is_empty()) {
        (true, true) => return Some(String::new()),
        (true, false) => "1".to_string(),
        _ => up.join(" * "),
    };
    for d in down {
        out.push_str(" / ");
        out.push_str(&d);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::super::lex::tokens;
    use super::super::registry::Reads;
    use super::super::tree::evaluate;
    use super::*;

    fn spell(text: &str) -> Option<String> {
        spelled(&evaluate(&tokens(text)?, &mut Reads::default())?.units)
    }

    #[test]
    fn spells_as_dascore() {
        for (text, out) in [
            ("m/s", "m / s"),
            ("km/s/Hz", "km / Hz / s"),
            ("1/s", "1 / s"),
            ("m^2", "m ** 2"),
            ("m**0.5", "m ** 0.5"),
            ("strain", "ϵ"),
            ("um", "μm"),
            ("counts", "count"),
            ("radians", "rad"),
            ("m*s", "m * s"),
            ("m/m", "dimensionless"),
            ("%", "%"),
            ("m**(1/3)", "m ** 0.3333333333333333"),
            ("s**(1/3)*m", "s ** 0.3333333333333333 * m ** 1"),
        ] {
            assert_eq!(spell(text).as_deref(), Some(out), "{text}");
        }
    }
}
