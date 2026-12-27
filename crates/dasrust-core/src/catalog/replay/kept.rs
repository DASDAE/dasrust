//! The samples a row keeps along one dimension (`_kept_samples`).
//!
//! `Patch.select` cuts every coordinate on a dimension by the same samples,
//! one selection after another. So where a row tells a coordinate's labels,
//! a selection of it says which samples stay of them all. One of a
//! coordinate known by its ends alone cuts samples nothing here can name:
//! it narrows those ends, and nothing after it counts from either end.

use std::collections::HashMap;
use std::sync::Arc;

use super::Sel;
use super::rebuild::{between, extremes, known, picked};
use crate::coords::index::{Span, slice_runs};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::relation::Relation;
use crate::relation::defs::{Bound, Terms};

/// One coordinate's part of a selection, which may cut a row.
#[derive(Clone, Copy)]
pub struct Cut<'a> {
    /// The coordinate's column.
    pub column: usize,
    pub sel: &'a Sel,
    /// It picks samples by position.
    pub samples: bool,
}

/// What a row keeps along a dimension. Ends and grids are by column.
#[derive(Clone, Default)]
pub struct Kept {
    /// The least and greatest label left of each coordinate they are told
    /// for.
    pub ends: Vec<(usize, (Bound, Bound))>,
    /// The exact grid of the samples left of each coordinate on one.
    pub grids: Vec<(usize, Terms)>,
    /// The coordinates of which a sample may be missing between their ends,
    /// as a cut went by another one, or by positions, nothing here names.
    pub holed: Vec<usize>,
    /// Every sample stays.
    pub whole: bool,
    /// A range cut some, not positions alone.
    pub trimmed: bool,
    /// None stays, and whether a range left none or met none.
    pub empty: bool,
    pub gone: bool,
}

/// What rows keep along a dimension, made once for those that share the
/// definitions of all their coordinates on it, as the files of an archive
/// mostly do but along the time.
pub struct Shared<'a> {
    rel: &'a Relation,
    /// How many rows hold each definition.
    holders: Vec<usize>,
    /// What the first of them keeps, by the dimension, the columns with their
    /// definitions, and the parts of the selections.
    first: HashMap<Alike<'a>, (usize, Kept)>,
}

type Alike<'a> = (&'a str, Vec<(usize, u32)>, Vec<(usize, *const Sel)>);

impl<'a> Shared<'a> {
    pub fn of(rel: &'a Relation) -> Shared<'a> {
        let mut holders = vec![0; rel.defs.items.len()];
        for code in rel.coords.iter().flat_map(|c| c.def.iter().flatten()) {
            holders[code as usize] += 1;
        }
        Shared {
            rel,
            holders,
            first: HashMap::new(),
        }
    }

    /// `kept` of row `i`.
    pub fn kept(&mut self, i: usize, axis: &'a str, on: &[usize], cuts: &[Cut<'_>]) -> Kept {
        let rel = self.rel;
        let held = on.iter().map(|&c| (c, rel.coords[c].def.value(i)));
        if held
            .clone()
            .any(|(_, code)| self.holders[code as usize] == 1)
        {
            return kept(rel, i, axis, on, cuts);
        }
        let by = cuts.iter().map(|x| (x.column, std::ptr::from_ref(x.sel)));
        let first = self.first.entry((axis, held.collect(), by.collect()));
        let (j, one) = first.or_insert_with(|| (i, kept(rel, i, axis, on, cuts)));
        // a row may state a part of what its definition tells
        match on.iter().all(|&c| rel.coords[c].alike(i, *j)) {
            true => one.clone(),
            false => kept(rel, i, axis, on, cuts),
        }
    }
}

/// A coordinate's samples from `start` to `stop`: itself, where those are
/// all `size` of them.
fn part(
    coord: &Arc<NumericCoord>,
    (start, stop): (i64, i64),
    size: i64,
) -> Option<Arc<NumericCoord>> {
    if (start, stop) == (0, size) {
        return Some(coord.clone());
    }
    let step = 1;
    slice_runs(coord, Span { start, stop, step }).ok()
}

/// What the cuts leave of the coordinates in the columns `on`, all those row
/// `i` holds along the dimension `axis`.
pub fn kept(rel: &Relation, i: usize, axis: &str, on: &[usize], cuts: &[Cut<'_>]) -> Kept {
    let is_axis = |c: usize| &*rel.coords[c].name == axis;
    let told = on.iter().filter_map(|&c| {
        let coord = known(rel, c, i)?;
        let n = coord.len().ok()? as i64;
        Some((c, coord, n))
    });
    let mut told: Vec<(usize, Arc<NumericCoord>, i64)> = told.collect();
    let own = told.iter().find(|(c, ..)| is_axis(*c)).or(told.first());
    let size = own.map_or(0, |(_, _, n)| *n);
    told.retain(|(_, _, n)| *n == size);

    let (mut start, mut stop) = (0, size);
    let mut narrowed: Vec<(usize, (Bound, Bound))> = vec![];
    // whether these are the samples that load, or those are among them; and
    // then the one coordinate beside the dimension's own still told
    let (mut sure, mut stands) = (true, None);
    let (mut trimmed, mut gone) = (false, false);
    let mut holed = vec![];
    for &Cut {
        column,
        sel,
        samples,
    } in cuts
    {
        let ranged = matches!(sel, Sel::Range(_));
        let whole = sure && stop - start == size;
        if gone || (size > 0 && start == stop) {
            gone |= !samples;
            continue;
        }
        let of = told.iter().find(|(c, ..)| *c == column);
        // positions are the same on every coordinate of the dimension
        let follows = of.or(told.first().filter(|_| samples));
        if let Some((_, coord, _)) = follows.filter(|_| sure || ranged) {
            let left = part(coord, (start, stop), size);
            let left = left.and_then(|x| picked(&x, sel, &rel.coords[column], i));
            sure &= left.is_some();
            let follows = |c: usize| c == column && left.is_some();
            holed.extend(on.iter().filter(|&&c| !sure && !follows(c)));
            let before = stop - start;
            if let Some(left) = left {
                (start, stop) = (start + left.start, start + left.stop.max(left.start));
            }
            if !sure || stop - start < before {
                (trimmed, stands) = (trimmed || !samples, Some(column));
            }
            gone = start == stop && !samples;
            continue;
        }
        let ends = narrowed.iter().position(|(c, _)| *c == column);
        let new = match of.is_none() && !samples && (whole || ranged) {
            false => None,
            true => {
                let col = &rel.coords[column];
                let old = match ends {
                    Some(k) => narrowed[k].1.clone(),
                    None => match (col.lo.get(i), col.hi.get(i)) {
                        (Some(lo), Some(hi)) => (lo, hi),
                        _ => continue,
                    },
                };
                let new = between(&old, sel, col, i);
                if new.as_ref() == Some(&old) {
                    continue; // it keeps every label
                }
                new
            }
        };
        (sure, trimmed) = (false, trimmed || !samples);
        stands = new.is_some().then_some(column);
        holed.extend(on.iter().filter(|&&c| stands != Some(c)));
        if let Some(new) = new {
            gone = new.0 > new.1;
            match ends {
                Some(k) => narrowed[k].1 = new,
                None => narrowed.push((column, new)),
            }
        }
    }
    let empty = gone || (size > 0 && start == stop);
    let mut out = Kept {
        whole: sure && !empty && stop - start == size,
        trimmed,
        empty,
        gone,
        holed,
        ..Kept::default()
    };
    if empty {
        return out;
    }
    // where no coordinate is told, each keeps the range it was given
    let stated = |c: usize| sure || size == 0 || is_axis(c) || stands == Some(c);
    out.ends = narrowed.into_iter().filter(|(c, _)| stated(*c)).collect();
    for (c, coord, _) in told.into_iter().filter(|(c, ..)| stated(*c)) {
        let Some(left) = part(&coord, (start, stop), size) else {
            continue;
        };
        out.ends.extend(extremes(&left).map(|ends| (c, ends)));
        if let [Run::Exact(grid)] = left.runs() {
            out.grids.push((c, Terms::of(grid, stop - start)));
        }
    }
    out
}
