//! Members a selection left holding no sample, which a plan leaves out
//! (`_drop_emptied`): one a sample selection emptied, and one a value or
//! relative selection cut to an envelope between two samples of its
//! lattice. A row whose lattice is not known is kept.

use std::collections::HashSet;

use arrow_array::Array;

use crate::coords::lattice::tick_label;
use crate::plan::along::Origin;
use crate::relation::defs::Bound;
use crate::relation::{Bounds, CoordCol, Relation};
use crate::values::tolerance::GRID_SNAP_RTOL;

/// Per row, whether a plan keeps it. What places a trimmed row's lattice:
/// where its samples count from `along` the plan's dimension, where that is
/// selected; and the source's first label on each of the `known` names,
/// selected ones whose untrimmed envelopes the frame keeps.
pub fn kept(rel: &Relation, along: Option<(&str, &[Origin])>, known: &[&str]) -> Vec<bool> {
    let rows = &rel.rows;
    let mut keep: Vec<bool> = (0..rel.len()).map(|i| !rows.emptied.value(i)).collect();
    let named = known.iter().map(|&name| (name, None));
    for (name, origins) in along
        .map(|(name, o)| (name, Some(o)))
        .into_iter()
        .chain(named)
    {
        for col in rel.coords_named(name) {
            for (i, k) in keep.iter_mut().enumerate() {
                let trimmed = col.held(i) && rows.modified.value(i) && rel.has_dim(i, name);
                let origin = origins.map_or(&Origin::Source, |o| &o[i]);
                if *k && trimmed && holds_none(rel, col, i, origin) {
                    *k = false;
                }
            }
        }
    }
    keep
}

/// The trimmed rows holding a selected coordinate with no step, each with
/// the name: the index holds only such a coordinate's ends, so whether the
/// selection emptied one is judged by its labels as it loads.
pub fn stepless<'a>(rel: &Relation, names: &[&'a str]) -> Vec<(usize, &'a str)> {
    let (mut out, mut met) = (vec![], HashSet::new());
    for &name in names {
        for col in rel.coords_named(name) {
            for i in (0..rel.len()).filter(|&i| col.held(i) && rel.rows.modified.value(i)) {
                let placed = col.dims.is_valid(i) && !col.dims.value(i).is_empty();
                if col.step.is_blank(i) && placed && met.insert((i, name)) {
                    out.push((i, name));
                }
            }
        }
    }
    out
}

/// Whether a trimmed row's envelope, narrower than two steps, holds no
/// label of the lattice its step lays from `origin` (`_holds_no_sample`).
fn holds_none(rel: &Relation, col: &CoordCol, i: usize, origin: &Origin) -> bool {
    let def = rel.defs.get(col.def.value(i));
    let base = match origin {
        Origin::Source => &def.min,
        Origin::Label(first) => &Some(first.clone()),
        Origin::Unplaced => &None,
    };
    match (&col.lo, &col.hi, &col.step, base) {
        (Bounds::Ticks(lo), Bounds::Ticks(hi), Bounds::Ticks(step), Some(Bound::Ticks(base))) => {
            if !(lo.is_valid(i) && hi.is_valid(i) && step.is_valid(i)) {
                return false;
            }
            let (lo, hi, width) = (lo.value(i), hi.value(i), step.value(i).unsigned_abs());
            if i128::from(hi) - i128::from(lo) >= 2 * i128::from(width) {
                return false; // an envelope two steps wide holds a sample
            }
            let (mut stride, mut den, mut phase) = (width as i64, 1, 0);
            if let Some(g) = def.grid().filter(|g| g.den > 1) {
                stride = g.num.abs();
                den = g.den;
                phase = g.first_phase();
            }
            let first = tick_label(lo, *base, stride.max(1), den, phase, false);
            let last = hi
                .checked_add(1)
                .and_then(|x| tick_label(x, *base, stride.max(1), den, phase, true));
            stride > 0 && matches!((first, last), (Some(f), Some(l)) if f > l)
        }
        (Bounds::Num(lo), Bounds::Num(hi), Bounds::Num(step), Some(Bound::Num(base))) => {
            if !(lo.is_valid(i) && hi.is_valid(i) && step.is_valid(i)) {
                return false;
            }
            let (lo, hi, stride) = (lo.value(i), hi.value(i), step.value(i).abs());
            if (hi - lo).partial_cmp(&(2.0 * stride)) != Some(std::cmp::Ordering::Less) {
                return false;
            }
            let first = ((lo - base) / stride - GRID_SNAP_RTOL).ceil();
            let last = ((hi - base) / stride + GRID_SNAP_RTOL).floor();
            stride > 0.0 && first > last
        }
        _ => false,
    }
}
