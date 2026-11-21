//! An absolute range on one coordinate, classified on each row's envelope
//! (`adjust_segments`): a row lacking the coordinate stands, one outside
//! the range drops, and one a bound cuts keeps what lies inside.

use super::State;
use super::ends::Ends;
use crate::catalog::pred::{CoordRange, overlaps};
use crate::relation::Bounds;
use crate::relation::defs::Bound;

fn less(col: &Bounds, i: usize, b: &Bound) -> bool {
    match (col, b) {
        (Bounds::Num(a), Bound::Num(x)) => a.value(i) < *x,
        (Bounds::Ticks(a), Bound::Ticks(x)) => a.value(i) < *x,
        (Bounds::Str(a), Bound::Str(x)) => a.value(i) < &**x,
        _ => false,
    }
}

fn more(col: &Bounds, i: usize, b: &Bound) -> bool {
    match (col, b) {
        (Bounds::Num(a), Bound::Num(x)) => a.value(i) > *x,
        (Bounds::Ticks(a), Bound::Ticks(x)) => a.value(i) > *x,
        (Bounds::Str(a), Bound::Str(x)) => a.value(i) > &**x,
        _ => false,
    }
}

pub fn replay(state: &mut State, name: &str, range: &CoordRange) {
    use arrow_array::Array;
    let n = state.len();
    let mut keep = vec![true; n];
    let mut modified = state.modified();
    let mut coords = state.rel.coords.clone();
    for (c, col) in coords.iter_mut().enumerate() {
        if &*col.name != name {
            continue;
        }
        let shown = state.shows(&state.rel.coords[c]);
        let mut lo = Ends::of(&col.lo);
        let mut hi = Ends::of(&col.hi);
        for i in (0..n).filter(|&i| col.held(i)) {
            let units = col.units.is_valid(i).then(|| col.units.value(i));
            // a family the frame does not show has no envelope to meet
            let span = match (shown && col.family == range.family, range.span(units)) {
                (true, Some(span)) if overlaps(col, i, span) => span,
                _ => {
                    keep[i] = false;
                    continue;
                }
            };
            if let Some(b) = &span.lo
                && less(&col.lo, i, b)
            {
                lo.set(i, b);
                modified[i] = true;
            }
            if let Some(b) = &span.hi
                && more(&col.hi, i, b)
            {
                hi.set(i, b);
                modified[i] = true;
            }
        }
        col.lo = lo.finish();
        col.hi = hi.finish();
    }
    state.rel.coords = coords;
    state.set_modified(modified);
    state.keep(&keep);
}
