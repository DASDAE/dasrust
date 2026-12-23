//! The registry the table holds, and pint's lookups in it: the unit a
//! name, symbol or alias names, a prefix and a plural read off as pint's
//! `parse_unit_name` reads them (`get_name`), and the symbol a prefixed
//! unit prints as (`get_symbol`).

use std::borrow::Cow;

use super::num::Num;
use super::table::{DEFS, KEYS, PREFIX_KEYS, PREFIXES, SUFFIXES};

/// A unit pint defines, as its definition holds it.
pub struct Def {
    pub name: &'static str,
    pub symbol: &'static str,
    /// The factor to the reference, the int or float pint computed.
    pub scale: Num,
    /// A base unit: its reference is a dimension.
    pub base: bool,
    /// Whether the core reads it: multiplicative, down its references,
    /// with a finite scale, and no `delta_` unit.
    pub native: bool,
    /// What it is defined by, each term's exponent pint's.
    pub reference: &'static [(Ref, Num)],
}

/// A term of a reference: a unit, a prefixed unit, or a dimension.
#[derive(Clone, Copy)]
pub enum Ref {
    Unit(u16),
    Prefixed(u8, u16),
    Dim(u8),
}

/// A prefix pint defines.
pub struct Prefix {
    pub name: &'static str,
    pub symbol: &'static str,
    pub scale: Num,
}

/// A dimension pint defines: a base one, or one derived from others.
pub struct Dim {
    pub name: &'static str,
    pub reference: Option<&'static [(u8, Num)]>,
}

/// A unit a container holds, as its canonical name says: one pint
/// defines, or a prefix and one it defines (pint makes those as it parses).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unit {
    Def(u16),
    Prefixed(u8, u16),
}

impl Unit {
    /// The canonical name, which pint keys containers by.
    pub fn name(self) -> Cow<'static, str> {
        match self {
            Unit::Def(u) => Cow::Borrowed(DEFS[u as usize].name),
            Unit::Prefixed(p, u) => Cow::Owned(prefixed_name(p, u)),
        }
    }

    /// The symbol it prints as; None where pint's `get_symbol` would warn
    /// of more than one reading.
    pub fn symbol(self) -> Option<Cow<'static, str>> {
        match self {
            Unit::Def(u) => Some(Cow::Borrowed(DEFS[u as usize].symbol)),
            Unit::Prefixed(p, u) => symbol(&prefixed_name(p, u)).map(Cow::Owned),
        }
    }

    /// The factor to its reference.
    pub fn scale(self) -> Num {
        match self {
            Unit::Def(u) => DEFS[u as usize].scale,
            Unit::Prefixed(p, _) => PREFIXES[p as usize].scale,
        }
    }

    /// Whether it is a base unit.
    pub fn base(self) -> bool {
        matches!(self, Unit::Def(u) if DEFS[u as usize].base)
    }

    /// Its reference's terms, in pint's order.
    pub fn reference(self) -> Vec<(Ref, Num)> {
        match self {
            Unit::Def(u) => DEFS[u as usize].reference.to_vec(),
            Unit::Prefixed(_, u) => vec![(Ref::Unit(u), Num::Int(1))],
        }
    }
}

impl Ref {
    /// The unit a term names; None for a dimension.
    pub fn unit(self) -> Option<Unit> {
        match self {
            Ref::Unit(u) => Some(Unit::Def(u)),
            Ref::Prefixed(p, u) => Some(Unit::Prefixed(p, u)),
            Ref::Dim(_) => None,
        }
    }
}

fn prefixed_name(p: u8, u: u16) -> String {
    format!("{}{}", PREFIXES[p as usize].name, DEFS[u as usize].name)
}

/// The definition a name, symbol or alias is pint's key for.
fn key(name: &str) -> Option<u16> {
    let at = KEYS.binary_search_by(|(k, _)| k.cmp(&name)).ok()?;
    Some(KEYS[at].1)
}

/// pint's `get_name`: the unit a word names. None where pint finds no
/// unit, finds more than one reading (and warns), would make a prefixed
/// unit under a name it defines already, or reaches a unit the core
/// leaves to pint.
pub fn unit(word: &str) -> Option<Unit> {
    if let Some(u) = key(word) {
        return DEFS[u as usize].native.then_some(Unit::Def(u));
    }
    let [(p, u)] = candidates(word)[..] else {
        return None;
    };
    if !DEFS[u as usize].native {
        return None;
    }
    if p == 0 {
        return Some(Unit::Def(u));
    }
    let name = prefixed_name(p, u);
    let alone = key(&name).is_none() && splits(&name) == 1;
    // pint's `get_symbol` of the new name warns too where it reads twice
    (alone && symbol(&name).is_some()).then_some(Unit::Prefixed(p, u))
}

/// pint's `get_symbol` of a prefixed unit's name.
fn symbol(name: &str) -> Option<String> {
    let [(p, u)] = candidates(name)[..] else {
        return None;
    };
    Some(format!(
        "{}{}",
        PREFIXES[p as usize].symbol, DEFS[u as usize].symbol
    ))
}

/// How many prefixes and units spell a name by their names.
fn splits(name: &str) -> usize {
    PREFIXES
        .iter()
        .filter(|p| !p.name.is_empty())
        .filter_map(|p| name.strip_prefix(p.name))
        .filter(|rest| key(rest).is_some_and(|u| DEFS[u as usize].name == *rest))
        .count()
}

/// pint's `parse_unit_name`: each (prefix, unit) a word reads as, every
/// suffix against every prefix in pint's order, a unit also spelled with a
/// prefix dropped (`_dedup_candidates`).
fn candidates(word: &str) -> Vec<(u8, u16)> {
    let mut found: Vec<(u8, u16)> = vec![];
    for suffix in SUFFIXES {
        for (prefix, p) in PREFIX_KEYS {
            if !(word.starts_with(prefix) && word.ends_with(suffix)) {
                continue;
            }
            let mut rest = &word[prefix.len()..];
            if !suffix.is_empty() {
                let n = suffix.chars().count();
                let cut = rest.char_indices().rev().nth(n - 1).map_or(0, |(i, _)| i);
                rest = &rest[..cut];
                if rest.chars().count() == 1 {
                    continue;
                }
            }
            if let Some(u) = key(rest) {
                let pair = (*p, u);
                if !found.contains(&pair) {
                    found.push(pair);
                }
            }
        }
    }
    let shadowed: Vec<u16> = found
        .iter()
        .filter(|(p, _)| *p != 0)
        .filter_map(|&(p, u)| {
            let name = prefixed_name(p, u);
            key(&name).filter(|&d| DEFS[d as usize].name == name)
        })
        .collect();
    found.retain(|&(p, u)| p != 0 || !shadowed.contains(&u));
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(word: &str) -> Option<String> {
        unit(word).map(|u| u.name().into_owned())
    }

    #[test]
    fn names_as_pint_reads_them() {
        assert_eq!(named("m").as_deref(), Some("meter"));
        assert_eq!(named("meters").as_deref(), Some("meter"));
        assert_eq!(named("km").as_deref(), Some("kilometer"));
        assert_eq!(named("kilometers").as_deref(), Some("kilometer"));
        assert_eq!(named("µm").as_deref(), Some("micrometer"));
        assert_eq!(named("ϵ").as_deref(), Some("strain"));
        assert_eq!(named("nope"), None);
        // offset units are pint's to read
        assert_eq!(named("degC"), None);
    }

    #[test]
    fn prefixed_symbols() {
        let km = unit("km").unwrap();
        assert_eq!(km.symbol().as_deref(), Some("km"));
        assert_eq!(unit("kilometer").unwrap(), km);
    }
}
