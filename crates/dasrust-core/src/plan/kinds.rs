//! The parts a plan or report splits its rows into by kind
//! (`chunk_plan._kind_parts`): the rows alike in the kind of every
//! coordinate they hold in several, each part planned as a spool of it
//! alone would be.

use std::collections::HashMap;
use std::sync::Arc;

use crate::relation::{Bounds, CoordCol, Family, Relation};

/// A value's kind as the frame shows it (`_value_family`): an absolute
/// time's step is a duration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Number,
    Datetime,
    Timedelta,
    Text,
}

impl Kind {
    fn of(family: Family, which: usize) -> Kind {
        match family {
            Family::Num => Kind::Number,
            Family::Time if which < 2 => Kind::Datetime,
            Family::Time | Family::Dur => Kind::Timedelta,
            Family::Str => Kind::Text,
        }
    }
}

/// A column's min, max or step.
fn bound(c: &CoordCol, which: usize) -> &Bounds {
    [&c.lo, &c.hi, &c.step][which]
}

/// The kind of row `i`'s `which` of `name`; None where it states none.
fn kind(rel: &Relation, name: &str, i: usize, which: usize) -> Option<Kind> {
    let c = rel.coords_named(name).find(|c| c.held(i))?;
    (!bound(c, which).is_blank(i)).then(|| Kind::of(c.family, which))
}

/// `rows` in parts, each holding the rows alike in the kind of every
/// coordinate whose min, max or step they show in several kinds (a row's
/// kind is that of the first of the three it states, else the one kind the
/// rows of its group, by `codes`, state), in order of each part's first row.
/// One part where no coordinate is held so.
pub fn parts(rel: &Relation, rows: &[usize], codes: impl FnOnce() -> Vec<i64>) -> Vec<Vec<usize>> {
    let mut names: Vec<&Arc<str>> = vec![];
    for c in &rel.coords {
        if !names.contains(&&c.name) {
            names.push(&c.name);
        }
    }
    let mixed: Vec<&Arc<str>> = names
        .into_iter()
        .filter(|name| {
            (0..3).any(|which| {
                let mut seen = rows.iter().filter_map(|&i| kind(rel, name, i, which));
                seen.next().is_some_and(|first| seen.any(|k| k != first))
            })
        })
        .collect();
    if mixed.is_empty() {
        return vec![rows.to_vec()];
    }
    let codes = codes();
    let kinds: Vec<Vec<Option<Kind>>> = mixed
        .iter()
        .map(|name| {
            let own = |&i: &usize| (0..3).find_map(|which| kind(rel, name, i, which));
            let mut kinds: Vec<Option<Kind>> = rows.iter().map(own).collect();
            // each group's first kind, None where it states several
            let mut one: HashMap<i64, Option<Kind>> = HashMap::new();
            for (k, code) in kinds.iter().zip(&codes).filter(|(k, _)| k.is_some()) {
                let first = one.entry(*code).or_insert(*k);
                *first = first.filter(|x| Some(*x) == *k);
            }
            for (k, code) in kinds.iter_mut().zip(&codes) {
                *k = k.or_else(|| one.get(code).copied().flatten());
            }
            kinds
        })
        .collect();
    let mut keys: Vec<Vec<Option<Kind>>> = vec![];
    let mut out: Vec<Vec<usize>> = vec![];
    for (at, &i) in rows.iter().enumerate() {
        let key: Vec<Option<Kind>> = kinds.iter().map(|k| k[at]).collect();
        match keys.iter().position(|k| *k == key) {
            Some(p) => out[p].push(i),
            None => {
                keys.push(key);
                out.push(vec![i]);
            }
        }
    }
    out
}
