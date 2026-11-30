//! What a row's reader is told of a view's selections, and which are then
//! applied exactly (`PatchCatalog.resolve_row`): a sample range the row's
//! untrimmed coordinate can count is restated as the values it picks, and
//! a plain value range goes to the reader where the row describes its
//! coordinate.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::Array;

use super::rebuild::{row_coord, select};
use super::{Sel, Selection};
use crate::coords::numeric::NumericCoord;
use crate::relation::Relation;

/// Where a reader hint's value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hint {
    /// The value the `s`th selection gave.
    Given(usize),
    /// The values the `s`th selection's sample range picks, half a step
    /// wider on each side.
    Restated(usize),
}

/// A row's hints and restated sample ranges.
#[derive(Debug, Default)]
pub struct Hints {
    /// Per selection, the coordinates its sample range is restated for and
    /// the labels the range picks there.
    pub restated: Vec<Vec<(Arc<str>, Arc<NumericCoord>)>>,
    /// The coordinates the reader is given a range of, and whose.
    pub trim: Vec<(Arc<str>, Hint)>,
}

/// A row's hints from the log. `envelopes` is whether the view keeps the
/// rows' untrimmed coordinates, which nothing can be restated on or judged
/// against without.
pub fn hints(log: &[Selection], rel: &Relation, i: usize, envelopes: bool) -> Hints {
    let once = counted(log);
    let coord = |name: &str| -> Option<Arc<NumericCoord>> {
        let col = rel.coords_named(name).find(|c| c.held(i))?;
        envelopes.then(|| row_coord(col, i, rel.defs.get(col.def.value(i))))?
    };
    let named = hintable(log);
    let mut out = Hints::default();
    let mut local: Vec<Arc<str>> = vec![];
    let put = |trim: &mut Vec<(Arc<str>, Hint)>, name: &Arc<str>, hint: Hint| {
        trim.retain(|(n, _)| n != name);
        trim.push((name.clone(), hint));
    };
    for (s, sel) in log.iter().enumerate() {
        let mut restated = vec![];
        if sel.samples {
            for (name, range) in &sel.coords {
                if !named.contains(&&**name) || !matches!(range, Sel::Samples(..)) {
                    continue;
                }
                let Some(c) = coord(name) else { continue };
                let col = rel.coords_named(name).find(|c| c.held(i));
                let units = col.and_then(|c| c.units.is_valid(i).then(|| c.units.value(i)));
                let family = col.map(|c| c.family).expect("a held coordinate");
                if let Some(picked) = select(&c, range, family, units)
                    && picked.len().is_ok_and(|n| n > 0)
                {
                    restated.push((name.clone(), picked));
                }
            }
        }
        for (name, _) in &restated {
            if !local.contains(name) {
                put(&mut out.trim, name, Hint::Restated(s));
            }
        }
        let rest = sel
            .coords
            .iter()
            .enumerate()
            .filter(|(_, (n, _))| !restated.iter().any(|(r, _)| r == n));
        for (k, (name, _)) in rest {
            if sel.samples || sel.relative {
                local.push(name.clone());
            } else if !local.contains(name) && sel.bare[k] {
                put(&mut out.trim, name, Hint::Given(s));
            }
        }
        out.restated.push(restated);
    }
    // a coordinate a patch-local selection owns, or one the row cannot
    // describe, replays on the loaded patch instead
    out.trim.retain(|(name, _)| {
        let described =
            coord(name).is_some() || (envelopes && once[&**name] == 1 && spans(rel, i, name));
        !local.contains(name) && described
    });
    out
}

/// How many selections name each coordinate.
fn counted(log: &[Selection]) -> HashMap<&str, usize> {
    let mut once: HashMap<&str, usize> = HashMap::new();
    for s in log {
        for (name, _) in &s.coords {
            *once.entry(name).or_default() += 1;
        }
    }
    once
}

/// The coordinates a reader may be told of (`_hintable_names`): those whose
/// only selection is a sample range, or whose selections are all bare
/// value ranges.
pub fn hintable(log: &[Selection]) -> Vec<&str> {
    let once = counted(log);
    let (mut named, mut barred): (Vec<&str>, Vec<&str>) = (vec![], vec![]);
    for sel in log {
        for (k, (name, _)) in sel.coords.iter().enumerate() {
            if sel.samples && once[&**name] == 1 {
                named.push(name);
            } else if sel.samples || sel.relative || !sel.bare[k] {
                barred.push(name);
            } else if !barred.contains(&&**name) {
                named.push(name);
            }
        }
    }
    named.retain(|n| !barred.contains(n));
    named
}

/// Whether a row's untrimmed envelope of a coordinate spans two values
/// (`_extremes_coord`).
fn spans(rel: &Relation, i: usize, name: &str) -> bool {
    let Some(col) = rel.coords_named(name).find(|c| c.held(i)) else {
        return false;
    };
    let def = rel.defs.get(col.def.value(i));
    match (&def.min, &def.max) {
        (Some(lo), Some(hi)) => lo < hi,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::codec::tests::sample;

    fn selection(sel: Sel, samples: bool, relative: bool) -> Selection {
        Selection {
            coords: vec![(Arc::from("distance"), sel)],
            samples,
            relative,
            bare: vec![true],
        }
    }

    #[test]
    fn a_sample_range_is_restated_on_the_row() {
        let rel = sample();
        let log = [selection(Sel::Samples(Some(1), None), true, false)];
        let found = hints(&log, &rel, 0, true);
        let picked = &found.restated[0][0].1;
        assert_eq!(picked.len().unwrap(), 2);
        assert_eq!(found.trim, vec![(Arc::from("distance"), Hint::Restated(0))]);
        // without the untrimmed coordinate nothing is restated or hinted
        let found = hints(&log, &rel, 0, false);
        assert!(found.restated[0].is_empty() && found.trim.is_empty());
    }

    #[test]
    fn a_patch_local_selection_owns_its_coordinate() {
        let rel = sample();
        let given = selection(Sel::Opaque, false, false);
        let found = hints(std::slice::from_ref(&given), &rel, 0, true);
        assert_eq!(found.trim, vec![(Arc::from("distance"), Hint::Given(0))]);
        let local = selection(Sel::Opaque, false, true);
        let found = hints(&[local.clone(), given.clone()], &rel, 0, true);
        assert!(found.trim.is_empty());
        // one after the range takes it back too
        assert!(hints(&[given, local], &rel, 0, true).trim.is_empty());
        // a range with units is not given to the reader
        let unitful = Selection {
            bare: vec![false],
            ..selection(Sel::Opaque, false, false)
        };
        let found = hints(&[unitful], &rel, 0, true);
        assert!(found.trim.is_empty());
    }

    #[test]
    fn only_a_hintable_sample_range_picking_samples_is_restated() {
        let rel = sample();
        // past the row's three samples: the loaded patch takes it
        let past = [selection(Sel::Samples(Some(5), None), true, false)];
        let found = hints(&past, &rel, 0, true);
        assert!(found.restated[0].is_empty() && found.trim.is_empty());
        // a coordinate selected again is not restated, nor given after
        let again = [
            selection(Sel::Samples(Some(1), None), true, false),
            selection(Sel::Opaque, false, false),
        ];
        let found = hints(&again, &rel, 0, true);
        assert!(found.restated[0].is_empty() && found.trim.is_empty());
    }

    #[test]
    fn the_last_of_two_value_ranges_is_given() {
        let range = || selection(Sel::Opaque, false, false);
        let found = hints(&[range(), range()], &sample(), 0, true);
        assert_eq!(found.trim, vec![(Arc::from("distance"), Hint::Given(1))]);
    }

    #[test]
    fn a_row_describes_a_coordinate_by_its_grid_or_its_two_ends() {
        // the sample's distance stating no step: no grid to rebuild
        let mut uneven = sample();
        let mut defs = (*uneven.defs).clone();
        defs.items[0].exact = false;
        uneven.defs = Arc::new(defs);
        let range = [selection(Sel::Opaque, false, false)];
        let given = vec![(Arc::from("distance"), Hint::Given(0))];
        // selected once, its least and greatest labels tell it
        assert_eq!(hints(&range, &uneven, 0, true).trim, given);
        // without the untrimmed envelopes, neither describes it
        assert!(hints(&range, &uneven, 0, false).trim.is_empty());
        assert!(hints(&range, &sample(), 0, false).trim.is_empty());
    }

    #[test]
    fn a_coordinate_selected_twice_by_samples_or_relatively_is_not_hintable() {
        let samples = || selection(Sel::Samples(Some(1), None), true, false);
        assert_eq!(hintable(&[samples()]), ["distance"]);
        assert!(hintable(&[samples(), samples()]).is_empty());
        assert!(hintable(&[selection(Sel::Opaque, false, true)]).is_empty());
    }
}
