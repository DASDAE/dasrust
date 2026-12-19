//! The registry the table holds, and pint's lookups in it: the unit a
//! name, symbol or alias names, a prefix and a plural read off as pint's
//! `parse_unit_name` reads them (`get_name`), and the symbol a prefixed
//! unit prints as (`get_symbol`). Each lookup an answer makes is kept as a
//! `Read`, for the caller to check against the registry pint holds.

use std::borrow::Cow;

use super::num::Num;
use super::table::{DEFS, DIMS, KEYS, PREFIX_KEYS, PREFIXES, SUFFIXES};

/// An entry of pint's registry an answer rests on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Read {
    /// A name, symbol or alias of a unit (`KEYS`).
    Key(u16),
    /// A unit, by its canonical name.
    Def(u16),
    /// A name, symbol or alias of a prefix (`PREFIX_KEYS`).
    PrefixKey(u8),
    /// A prefix, by its canonical name.
    Prefix(u8),
    /// A dimension.
    Dim(u8),
    /// The unit pint makes for a prefix and a unit as it reads them, which
    /// it keys by their names.
    Made(u8, u16),
}

/// Which of pint's tables an entry is in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Table {
    Units,
    Prefixes,
    Dimensions,
}

impl Read {
    /// The table the entry is in, and its key there.
    pub fn place(self) -> (Table, Cow<'static, str>) {
        match self {
            Read::Key(k) => (Table::Units, Cow::Borrowed(KEYS[k as usize].0)),
            Read::Def(u) => (Table::Units, Cow::Borrowed(DEFS[u as usize].name)),
            Read::PrefixKey(k) => (Table::Prefixes, Cow::Borrowed(PREFIX_KEYS[k as usize].0)),
            Read::Prefix(p) => (Table::Prefixes, Cow::Borrowed(PREFIXES[p as usize].name)),
            Read::Dim(d) => (Table::Dimensions, Cow::Borrowed(DIMS[d as usize].name)),
            Read::Made(p, u) => (Table::Units, Cow::Owned(prefixed_name(p, u))),
        }
    }

    /// Each entry of the table but the units pint makes.
    pub fn every() -> impl Iterator<Item = Read> {
        let keys = (0..KEYS.len()).map(|k| Read::Key(k as u16));
        let defs = (0..DEFS.len()).map(|u| Read::Def(u as u16));
        let prefix_keys = (0..PREFIX_KEYS.len()).map(|k| Read::PrefixKey(k as u8));
        let prefixes = (0..PREFIXES.len()).map(|p| Read::Prefix(p as u8));
        let dims = (0..DIMS.len()).map(|d| Read::Dim(d as u8));
        keys.chain(defs)
            .chain(prefix_keys)
            .chain(prefixes)
            .chain(dims)
    }
}

/// The entries an answer read, each once, and whether it read the default
/// system's base units.
#[derive(Default, Debug)]
pub struct Reads(Vec<Read>, bool);

impl Reads {
    pub fn add(&mut self, read: Read) {
        if !self.0.contains(&read) {
            self.0.push(read);
        }
    }

    /// The default system's base units were read.
    pub fn base(&mut self) {
        self.1 = true;
    }

    /// Whether the default system's base units were read.
    pub fn based(&self) -> bool {
        self.1
    }

    /// A unit's entries: its definition, or the prefix, the unit and the
    /// unit pint makes of them.
    pub fn unit(&mut self, unit: Unit) {
        match unit {
            Unit::Def(u) => self.add(Read::Def(u)),
            Unit::Prefixed(p, u) => {
                self.add(Read::Prefix(p));
                self.add(Read::Def(u));
                self.add(Read::Made(p, u));
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = Read> + '_ {
        self.0.iter().copied()
    }
}

/// A unit pint makes for a prefix and a unit: its name, the unit's name,
/// and the symbol pint gives it (None where `get_symbol` reads its name
/// twice).
pub fn made(p: u8, u: u16) -> (String, &'static str, Option<String>) {
    let name = prefixed_name(p, u);
    let symbol = symbol(&name, &mut Reads::default());
    (name, DEFS[u as usize].name, symbol)
}

/// Whether pint can make a prefixed unit over a unit it defines, keyed by
/// the unit's name: one named for a prefix and another unit.
pub fn replaced(u: u16) -> bool {
    splits(DEFS[u as usize].name, &mut Reads::default()) > 0
}

/// The names of the units pint can make a prefixed unit over.
pub fn replaced_names() -> Vec<&'static str> {
    (0..DEFS.len() as u16)
        .filter(|&u| replaced(u))
        .map(|u| DEFS[u as usize].name)
        .collect()
}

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
    /// of more than one reading. Its reads are the unit's own (`Reads::unit`).
    pub fn symbol(self) -> Option<Cow<'static, str>> {
        match self {
            Unit::Def(u) => Some(Cow::Borrowed(DEFS[u as usize].symbol)),
            Unit::Prefixed(p, u) => {
                symbol(&prefixed_name(p, u), &mut Reads::default()).map(Cow::Owned)
            }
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
fn key(name: &str, reads: &mut Reads) -> Option<u16> {
    let at = KEYS.binary_search_by(|(k, _)| k.cmp(&name)).ok()?;
    reads.add(Read::Key(at as u16));
    Some(KEYS[at].1)
}

/// pint's `get_name`: the unit a word names. None where pint finds no
/// unit, finds more than one reading (and warns), would make a prefixed
/// unit under a name it defines already, or reaches a unit the core
/// leaves to pint.
pub fn unit(word: &str, reads: &mut Reads) -> Option<Unit> {
    let found = named(word, reads)?;
    reads.unit(found);
    Some(found)
}

fn named(word: &str, reads: &mut Reads) -> Option<Unit> {
    if let Some(u) = key(word, reads) {
        return DEFS[u as usize].native.then_some(Unit::Def(u));
    }
    let [(p, u)] = candidates(word, reads)[..] else {
        return None;
    };
    if !DEFS[u as usize].native {
        return None;
    }
    if p == 0 {
        return Some(Unit::Def(u));
    }
    let name = prefixed_name(p, u);
    let alone = key(&name, reads).is_none() && splits(&name, reads) == 1;
    // pint's `get_symbol` of the new name warns too where it reads twice
    (alone && symbol(&name, reads).is_some()).then_some(Unit::Prefixed(p, u))
}

/// pint's `get_symbol` of a prefixed unit's name.
fn symbol(name: &str, reads: &mut Reads) -> Option<String> {
    let [(p, u)] = candidates(name, reads)[..] else {
        return None;
    };
    Some(format!(
        "{}{}",
        PREFIXES[p as usize].symbol, DEFS[u as usize].symbol
    ))
}

/// How many prefixes and units spell a name by their names.
fn splits(name: &str, reads: &mut Reads) -> usize {
    PREFIXES
        .iter()
        .filter(|p| !p.name.is_empty())
        .filter_map(|p| name.strip_prefix(p.name))
        .filter(|rest| key(rest, reads).is_some_and(|u| DEFS[u as usize].name == *rest))
        .count()
}

/// pint's `parse_unit_name`: each (prefix, unit) a word reads as, every
/// suffix against every prefix in pint's order, a unit also spelled with a
/// prefix dropped (`_dedup_candidates`).
fn candidates(word: &str, reads: &mut Reads) -> Vec<(u8, u16)> {
    let mut found: Vec<(u8, u16)> = vec![];
    for suffix in SUFFIXES {
        for (at, (prefix, p)) in PREFIX_KEYS.iter().enumerate() {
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
            if let Some(u) = key(rest, reads) {
                reads.add(Read::PrefixKey(at as u8));
                reads.add(Read::Prefix(*p));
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
            key(&name, reads).filter(|&d| DEFS[d as usize].name == name)
        })
        .collect();
    found.retain(|&(p, u)| p != 0 || !shadowed.contains(&u));
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(word: &str) -> Option<String> {
        unit(word, &mut Reads::default()).map(|u| u.name().into_owned())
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
        let km = unit("km", &mut Reads::default()).unwrap();
        assert_eq!(km.symbol().as_deref(), Some("km"));
        assert_eq!(unit("kilometer", &mut Reads::default()).unwrap(), km);
    }

    #[test]
    fn reads_are_each_entry_a_word_rests_on() {
        let place = |r: Read| r.place().1.into_owned();
        let mut reads = Reads::default();
        unit("km", &mut reads);
        let found: Vec<String> = reads.iter().map(place).collect();
        // the split's unit and prefix, the prefixed name's, and the unit made
        for name in ["m", "k", "kilo", "meter", "kilometer"] {
            assert!(found.iter().any(|f| f == name), "{name}: {found:?}");
        }
        assert!(reads.iter().any(|r| matches!(r, Read::Made(..))));
        let mut reads = Reads::default();
        unit("ft", &mut reads);
        assert_eq!(reads.iter().map(place).collect::<Vec<_>>(), ["ft", "foot"]);
    }

    #[test]
    fn replaced_units_are_named_for_a_prefix_and_a_unit() {
        let found = replaced_names();
        assert_eq!(found, ["milliarcsecond", "kilometer_per_second"]);
        // which the table leaves to pint
        assert!(
            found
                .iter()
                .all(|&n| !DEFS[key(n, &mut Reads::default()).unwrap() as usize].native)
        );
    }
}
