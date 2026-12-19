//! What units come to as pint computes it: their dimensionality
//! (`_get_dimensionality`), their root units and the factor to them
//! (`_get_root_units`, the chain of each definition's scale multiplied in
//! pint's order), the factor between two of them, and their base units in
//! pint's default system (`_get_base_units`).

use super::num::Num::{self, Int};
use super::registry::{Read, Reads, Ref, Unit};
use std::sync::OnceLock;

use super::table::{BASE, DEFS, DIMS, PREFIXES, STALE};
use super::terms::Terms;

/// The index of the dimensionless dimension, `[]`, which pint drops.
fn dimensionless() -> u8 {
    DIMS.iter()
        .position(|d| d.name == "[]")
        .unwrap_or(u8::MAX as usize) as u8
}

/// The base dimensions units come to; None where an exponent is a
/// fraction, which pint's `_clean_exponent` would snap.
pub fn dims(units: &Terms<Unit>, reads: &mut Reads) -> Option<Terms<u8>> {
    let mut acc = Terms::default();
    for &(unit, exp) in &units.0 {
        unit_dims(unit, exp, &mut acc, reads)?;
    }
    let none = dimensionless();
    acc.0.retain(|&(d, e)| d != none && !e.is_zero());
    let whole = acc
        .0
        .iter()
        .all(|&(_, e)| matches!(e, Int(_)) || e.float().fract() == 0.0);
    whole.then_some(acc)
}

fn unit_dims(unit: Unit, exp: Num, acc: &mut Terms<u8>, reads: &mut Reads) -> Option<()> {
    reads.unit(unit);
    for (r, e) in unit.reference() {
        let exp2 = exp.mul(e)?;
        match (r, r.unit()) {
            (Ref::Dim(d), _) => dim_dims(d, exp2, acc, reads)?,
            (_, Some(u)) => unit_dims(u, exp2, acc, reads)?,
            _ => return None,
        }
    }
    Some(())
}

fn dim_dims(dim: u8, exp: Num, acc: &mut Terms<u8>, reads: &mut Reads) -> Option<()> {
    reads.add(Read::Dim(dim));
    match DIMS[dim as usize].reference {
        None => acc.bump(dim, exp),
        Some(terms) => terms
            .iter()
            .try_for_each(|&(d, e)| dim_dims(d, exp.mul(e)?, acc, reads)),
    }
}

/// Root units and the factor to them.
pub struct Root {
    pub factor: Num,
    pub units: Terms<Unit>,
}

/// A fraction's side: each scale with its summed exponent, keyed by
/// Python's equality of numbers and keeping the first key.
type Side = Vec<(Num, Num)>;

fn add_to(side: &mut Side, scale: Num, exp: Num) -> Option<()> {
    match side.iter_mut().find(|(k, _)| k.same(scale)) {
        Some((_, e)) => *e = e.add(exp)?,
        None => side.push((scale, Int(0).add(exp)?)),
    }
    Some(())
}

/// pint's `_get_root_units`; None for units whose root units pint may
/// answer from a stale cache entry (`STALE`), which a session holds where
/// it built the registry from an empty disk cache.
pub fn root(units: &Terms<Unit>, reads: &mut Reads) -> Option<Root> {
    if let [(Unit::Def(u), e)] = units.0[..]
        && e.same(Int(1))
        && STALE.contains(&u)
    {
        return None;
    }
    let mut acc: Terms<Unit> = Terms::default();
    let (mut up, mut down): (Side, Side) = (vec![], vec![]);
    for &(unit, exp) in &units.0 {
        root_of(unit, exp, &mut acc, &mut up, &mut down, reads)?;
    }
    cancel(&mut up, &mut down)?;
    let mut factor = Int(1);
    for &(k, e) in &up {
        if !e.is_zero() {
            factor = factor.mul(k.pow(e)?)?;
        }
    }
    for &(k, e) in &down {
        if !e.is_zero() {
            factor = factor.mul(k.pow(e.neg()?)?)?;
        }
    }
    acc.0.retain(|&(_, e)| !e.is_zero());
    Some(Root { factor, units: acc })
}

fn root_of(
    unit: Unit,
    exp: Num,
    acc: &mut Terms<Unit>,
    up: &mut Side,
    down: &mut Side,
    reads: &mut Reads,
) -> Option<()> {
    reads.unit(unit);
    if unit.base() {
        return acc.bump(unit, exp);
    }
    if exp.negative() {
        add_to(down, unit.scale(), exp.neg()?)?;
    } else {
        add_to(up, unit.scale(), exp)?;
    }
    for (r, e) in unit.reference() {
        root_of(r.unit()?, exp.mul(e)?, acc, up, down, reads)?;
    }
    Some(())
}

/// pint's loop cancelling a scale on both sides of the fraction.
fn cancel(up: &mut Side, down: &mut Side) -> Option<()> {
    let shared =
        |up: &Side, down: &Side| up.iter().any(|(k, _)| down.iter().any(|(d, _)| d.same(*k)));
    while shared(up, down) {
        for (k, n) in up.iter_mut() {
            if let Some(j) = down.iter().position(|(d, _)| d.same(*k))
                && ge(*n, down[j].1)?
            {
                *n = n.sub(down[j].1)?;
                down.remove(j);
            }
        }
        let mut j = 0;
        while j < down.len() {
            let (k, d) = down[j];
            if let Some(i) = up.iter().position(|(u, _)| u.same(k))
                && ge(d, up[i].1)?
            {
                down[j].1 = d.sub(up[i].1)?;
                up.remove(i);
            }
            j += 1;
        }
    }
    Some(())
}

/// Python's `a >= b` of two numbers.
fn ge(a: Num, b: Num) -> Option<bool> {
    Some(match (a, b) {
        (Int(a), Int(b)) => a >= b,
        _ => a.sub(b)?.float() >= 0.0,
    })
}

/// The factor converting `src` to `dst` (`_get_conversion_factor`); None
/// where their dimensions differ, and pint raises.
pub fn factor(src: &Terms<Unit>, dst: &Terms<Unit>, reads: &mut Reads) -> Option<Num> {
    if !dims(src, reads)?.same(&dims(dst, reads)?) {
        return None;
    }
    Some(root(&src.div(dst)?, reads)?.factor)
}

/// pint's `convert` of a value from one unit to another of its dimensions:
/// the value itself between equal units, else times their factor.
pub fn convert(value: Num, src: &Terms<Unit>, dst: &Terms<Unit>, reads: &mut Reads) -> Option<Num> {
    if src.same(dst) {
        return Some(value);
    }
    value.mul(factor(src, dst, reads)?)
}

/// pint's base units of the default system (`_get_base_units`), and the
/// factor to them: the root factor converted from the root units, which
/// pint refuses where a scale overflows a float (`g**-1000`).
pub fn base(units: &Terms<Unit>, reads: &mut Reads) -> Option<(Num, Terms<Unit>)> {
    let root = root(units, reads)?;
    reads.base();
    let mut out = Terms::default();
    for &(unit, exp) in &root.units.0 {
        let to = match BASE.iter().find(|(r, _)| unit == Unit::Def(*r)) {
            Some((_, dest)) => {
                let terms = dest.iter().map(|&(r, e)| Some((r.unit()?, e)));
                Terms(terms.collect::<Option<_>>()?).pow(exp)?
            }
            None => Terms(vec![(unit, exp)]),
        };
        out = out.mul(&to)?;
    }
    for &(unit, _) in &out.0 {
        reads.unit(unit);
    }
    Some((convert(root.factor, &root.units, &out, reads)?, out))
}

/// A unit's weight, for `hashes`: a bound on the decimal exponents of the
/// scales pint raises to powers as it takes the unit, to the power one, to
/// its root units (`root`), and how many of those it comes to, each to the
/// power one; and the units down its references, whose scales those rest on.
struct Weight {
    root: f64,
    roots: f64,
    under: Vec<Unit>,
}

/// Each unit's weight by its index, and a bound on the decimal exponents
/// of the scales a root unit's base units in the default system raise.
struct Weights {
    each: Vec<Weight>,
    base: f64,
}

fn weights() -> &'static Weights {
    static WEIGHTS: OnceLock<Weights> = OnceLock::new();
    WEIGHTS.get_or_init(|| {
        let mut found: Vec<Option<Weight>> = (0..DEFS.len()).map(|_| None).collect();
        for u in 0..DEFS.len() {
            weigh(u as u16, &mut found);
        }
        let each: Vec<Weight> = found.into_iter().map(|w| w.expect("weighed")).collect();
        let base = BASE
            .iter()
            .map(|(_, dest)| {
                let terms = dest.iter().filter_map(|&(r, e)| Some((r.unit()?, e)));
                terms
                    .map(|(u, e)| e.float().abs() * of(&each, u).0)
                    .sum::<f64>()
            })
            .fold(0.0, f64::max);
        Weights { each, base }
    })
}

/// The decimal exponent of a scale, however small or large.
fn decades(scale: Num) -> f64 {
    let d = scale.float().abs().log10().abs();
    if d.is_finite() { d } else { f64::INFINITY }
}

/// A unit's root weight, its root units, and the units down its references.
fn of(each: &[Weight], unit: Unit) -> (f64, f64, &[Unit]) {
    let (prefix, u) = match unit {
        Unit::Def(u) => (0.0, u),
        Unit::Prefixed(p, u) => (decades(PREFIXES[p as usize].scale), u),
    };
    let w = &each[u as usize];
    (prefix + w.root, w.roots, &w.under)
}

fn weigh(u: u16, found: &mut [Option<Weight>]) {
    if found[u as usize].is_some() {
        return;
    }
    let def = &DEFS[u as usize];
    let mut w = Weight {
        root: 0.0,
        roots: if def.base { 1.0 } else { 0.0 },
        under: vec![],
    };
    if !def.base {
        w.root = decades(def.scale);
        for &(r, e) in def.reference {
            let Some(unit) = r.unit() else { continue };
            let (Unit::Def(v) | Unit::Prefixed(_, v)) = unit;
            weigh(v, found);
            let below = found[v as usize].as_ref().expect("weighed");
            let prefix = match unit {
                Unit::Prefixed(p, _) => decades(PREFIXES[p as usize].scale),
                Unit::Def(_) => 0.0,
            };
            let e = e.float().abs();
            w.root += e * (prefix + below.root);
            w.roots += e * below.roots;
            w.under.push(unit);
            w.under.extend(below.under.iter().copied());
        }
    }
    found[u as usize] = Some(w);
}

/// Whether pint hashes a quantity without a float overflowing: hashing
/// converts it to base units (`to_base_units`), then asks whether those
/// are dimensionless by converting them to root units. Each scale either
/// raises to a power is of a unit down the quantity's references or of a
/// base unit, so where their weights bound the decimal exponents of the
/// powers well within a float's, none overflows; else the conversions are
/// replayed.
pub fn hashes(magnitude: Num, units: &Terms<Unit>, reads: &mut Reads) -> bool {
    let weights = weights();
    let mut bound = 0.0;
    for &(unit, exp) in &units.0 {
        let (root, roots, under) = of(&weights.each, unit);
        bound += exp.float().abs() * (root + weights.base * roots);
        for &u in under {
            reads.unit(u);
        }
    }
    if bound < 300.0 {
        // the bound rests on the default system's base units, as a replay
        // reads them
        reads.base();
        for (_, dest) in BASE {
            for unit in dest.iter().filter_map(|&(r, _)| r.unit()) {
                reads.unit(unit);
                for &u in of(&weights.each, unit).2 {
                    reads.unit(u);
                }
            }
        }
        return true;
    }
    let mut based = || {
        let (_, base) = base(units, reads)?;
        let magnitude = convert(magnitude, units, &base, reads)?;
        let root = root(&base, reads)?;
        convert(magnitude, &base, &root.units, reads)
    };
    based().is_some()
}

#[cfg(test)]
mod tests {
    use super::super::lex::tokens;
    use super::super::tree::evaluate;
    use super::*;

    fn base_of(units: &Terms<Unit>) -> Option<(Num, Terms<Unit>)> {
        base(units, &mut Reads::default())
    }

    fn units(text: &str) -> Terms<Unit> {
        evaluate(&tokens(text).unwrap(), &mut Reads::default())
            .unwrap()
            .units
    }

    #[test]
    fn factors_are_pints_floats() {
        let f =
            |a: &str, b: &str| factor(&units(a), &units(b), &mut Reads::default()).map(Num::float);
        assert_eq!(f("ft", "m"), Some(0.30479999999999996));
        assert_eq!(f("km", "m"), Some(1000.0));
        assert_eq!(f("m", "s"), None);
        assert!(matches!(
            factor(&units("min"), &units("s"), &mut Reads::default()),
            Some(Int(60))
        ));
    }

    #[test]
    fn base_units_are_the_systems() {
        let names = |t: Terms<Unit>| {
            t.0.iter()
                .map(|(u, _)| u.name().into_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(base_of(&units("g/Hz")).unwrap().1),
            ["kilogram", "second"]
        );
        assert!(base_of(&units("%")).unwrap().1.0.is_empty());
        assert!(matches!(base_of(&units("km")).unwrap().0, Num::Float(f) if f == 1000.0));
    }

    #[test]
    fn base_units_past_a_float_are_refused() {
        // pint's conversion to kilograms takes 1000.0 ** 1000
        assert!(base_of(&units("g**-1000")).is_none());
        assert!(base_of(&units("kg**-200")).is_none());
        assert!(base_of(&units("s/kg**1000")).is_none());
        assert!(base_of(&units("kg**-100")).is_some());
    }
}
