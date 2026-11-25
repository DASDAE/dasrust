//! A value or relative range's ends moved onto the samples each row keeps
//! (`_snap_to_samples`). A bound between two samples is no label, so a
//! row states the first and last samples inside it: on its tick lattice
//! for times, on its float grid for numbers. An end stays the bound where
//! neither is known, an exact fractional grid was trimmed before, a
//! relative selection cut it without knowing where, or its labels are
//! stored narrower than float64 off a grid the index records. A row
//! holding no sample inside is dropped, since it loads none.

use std::collections::{HashMap, HashSet};

use arrow_array::Array;

use super::State;
use super::ends::Ends;
use crate::plan::lattice::{
    exact_grid, grid_scale, outward, precision_of, recorded_samples, sharp, tick_label,
};
use crate::relation::defs::Bound;
use crate::relation::{Bounds, CoordCol, Family, Relation};
use crate::values::DType;

/// Each named column's ends, by column and by the row's position before
/// any selection.
pub type Held = HashMap<(usize, usize), (Bound, Bound)>;

/// The ends of these names' presented columns now.
pub fn ends_of(state: &State, names: &[&str]) -> Held {
    let mut out = HashMap::new();
    for &name in names {
        for c in state.columns(name) {
            let col = &state.rel.coords[c];
            for i in (0..state.len()).filter(|&i| col.held(i)) {
                if let (Some(lo), Some(hi)) = (col.lo.get(i), col.hi.get(i)) {
                    out.insert((c, state.at[i]), (lo, hi));
                }
            }
        }
    }
    out
}

/// What the rows were before one selection: their ends, and whether a
/// selection had cut them, by their position before any selection.
pub struct Before {
    ends: Held,
    modified: HashMap<usize, bool>,
}

impl Before {
    pub fn of(state: &State, names: &[&str]) -> Before {
        Before {
            ends: ends_of(state, names),
            modified: state.at.iter().copied().zip(state.modified()).collect(),
        }
    }
}

/// Move a named coordinate's ends a selection drew onto the samples its
/// rows keep, dropping the rows holding none. `source` holds the rows'
/// ends before any selection, where the frame keeps the name's untrimmed
/// envelopes; `unsure` the rows a relative selection could not place.
pub fn snap(
    state: &mut State,
    name: &str,
    before: &Before,
    source: Option<&Held>,
    unsure: Option<&HashSet<usize>>,
) {
    let mut keep = vec![true; state.len()];
    for c in state.columns(name) {
        let col = &state.rel.coords[c];
        let (mut lo, mut hi) = (Ends::of(&col.lo), Ends::of(&col.hi));
        for i in (0..state.len()).filter(|&i| col.held(i)) {
            let at = state.at[i];
            if unsure.is_some_and(|s| s.contains(&at)) {
                continue;
            }
            let Some(was) = before.ends.get(&(c, at)) else {
                continue;
            };
            let (Some(now_lo), Some(now_hi)) = (col.lo.get(i), col.hi.get(i)) else {
                continue;
            };
            let moved = (now_lo != was.0, now_hi != was.1);
            if !(moved.0 || moved.1) {
                continue;
            }
            let row = Row {
                whole: !before.modified.get(&at).copied().unwrap_or(false),
                was: was.clone(),
                untrimmed: source.and_then(|s| s.get(&(c, at))).cloned(),
            };
            let found = match (&now_lo, &now_hi) {
                (Bound::Ticks(a), Bound::Ticks(b)) => ticks(state, c, i, &row, (*a, *b))
                    .map(|(x, y)| (Bound::Ticks(x), Bound::Ticks(y))),
                (Bound::Num(a), Bound::Num(b)) => {
                    floats(state, c, i, &row, (*a, *b)).map(|(x, y)| (Bound::Num(x), Bound::Num(y)))
                }
                _ => None,
            };
            let (new_lo, new_hi) = match found {
                Some((a, b)) => (
                    if moved.0 { a } else { now_lo },
                    if moved.1 { b } else { now_hi },
                ),
                None => (now_lo, now_hi),
            };
            keep[i] = new_lo <= new_hi;
            lo.set(i, &new_lo);
            hi.set(i, &new_hi);
        }
        state.rel.coords[c].lo = lo.finish();
        state.rel.coords[c].hi = hi.finish();
    }
    state.keep(&keep);
}

/// A row as it stood before the selection.
struct Row {
    whole: bool,
    was: (Bound, Bound),
    /// Its ends before any selection, where the frame keeps them.
    untrimmed: Option<(Bound, Bound)>,
}

/// A time row's first and last lattice labels inside `(lo, hi)`: its
/// source's first label and step, the terms of an exact fractional grid it
/// holds whole (`_sample_lattices`, `_lattice_label`); None where its
/// lattice is unknown.
fn ticks(state: &State, c: usize, i: usize, row: &Row, (lo, hi): (i64, i64)) -> Option<(i64, i64)> {
    let col = &state.rel.coords[c];
    let base = match (&row.was.0, &row.untrimmed) {
        (Bound::Ticks(x), _) if row.whole => *x,
        (_, Some((Bound::Ticks(x), _))) => *x,
        _ => return None,
    };
    let Bounds::Ticks(steps) = &col.step else {
        return None;
    };
    let mut stride = if steps.is_valid(i) {
        steps.value(i).checked_abs()?
    } else {
        0
    };
    let (mut den, mut phase) = (1, 0);
    if let Some(g) = state.rel.defs.get(col.def.value(i)).grid()
        && g.den > 1
    {
        if !row.whole {
            return None; // its phase and the source's origin may part
        }
        stride = g.num.abs();
        den = g.den;
        // a descending grid's first label is its last position's
        phase = (g.num.min(0) * (g.count - 1) + g.phase).rem_euclid(g.den);
    }
    if stride == 0 {
        return None;
    }
    let first = tick_label(lo, base, stride, den, phase, false)?;
    let last = tick_label(hi.checked_add(1)?, base, stride, den, phase, true)?;
    Some((first, last))
}

/// A number row's labels at or inside `(lo, hi)`, as `Grid.labels` makes
/// them (`_float_samples`). Loading takes a bound within twice the float
/// allowance of a label, in the dtype the labels are stored in, as that
/// label, so each end first moves out by that and one allowance more. The
/// labels are those of the grid the index records for the row's source
/// (`recorded_samples`), short of its precision (`sharp`). Otherwise the
/// grid is the row's own while it is whole and its untrimmed envelope's
/// after a trim, which only float64 labels restate: first label, `(last -
/// first) / (count - 1)` spacing, last label exact, a label between its
/// ends moved out as a rider's is (`outward`) unless the grid needs no
/// rounding.
fn floats(
    state: &State,
    c: usize,
    i: usize,
    row: &Row,
    (lo, hi): (f64, f64),
) -> Option<(f64, f64)> {
    let col = &state.rel.coords[c];
    let (low, high) = match (&row.was, &row.untrimmed) {
        ((Bound::Num(a), Bound::Num(b)), _) if row.whole => (*a, *b),
        (_, Some((Bound::Num(a), Bound::Num(b)))) => (*a, *b),
        _ => return None,
    };
    let Bounds::Num(steps) = &col.step else {
        return None;
    };
    let step = if steps.is_valid(i) {
        steps.value(i)
    } else {
        f64::NAN
    };
    let stored = if col.dtype.is_valid(i) {
        col.dtype.value(i)
    } else {
        ""
    };
    let def = state.rel.defs.get(col.def.value(i));
    if !(low + high + step).is_finite() || step == 0.0 || def.grid().is_some() {
        return None;
    }
    let narrow = stored == "float32";
    let allowance = if stored.starts_with("int") || stored.starts_with("uint") {
        0.0
    } else {
        precision_of(false, step.abs(), narrow, low, high)
    };
    let recorded = def
        .float_grid()
        .zip(DType::named(stored))
        .filter(|(g, _)| sharp(step, narrow, (low, high), grid_scale(g)));
    if let Some((grid, dtype)) = recorded {
        return recorded_samples(&grid, &dtype, (lo, hi), 3.0 * allowance);
    }
    let (origin, last) = if step > 0.0 { (low, high) } else { (high, low) };
    let count = ((high - low) / step.abs()).round_ties_even() + 1.0;
    // one sample has no spacing to count by (and NaN no count at all), and
    // labels stored narrower than float64 are rounded copies of the grid's
    let several = count.partial_cmp(&1.0) == Some(std::cmp::Ordering::Greater);
    if !several || matches!(stored, "float16" | "float32") {
        return None;
    }
    let width = (last - origin) / (count - 1.0);
    let loose = !exact_grid(origin, step, count, false);
    let scale = low.abs().max(high.abs());
    let label = |end: f64, sign: f64| {
        let at = (end + sign * 3.0 * allowance - origin) / width;
        // the label at or inside the end, whichever way the grid runs
        let k = if (sign < 0.0) == (width > 0.0) {
            at.ceil()
        } else {
            at.floor()
        };
        let k = k.clamp(0.0, count - 1.0);
        let label = if k == count - 1.0 {
            last
        } else {
            k * width + origin
        };
        match loose && k > 0.0 && k < count - 1.0 {
            true => outward(label, scale, step, false, sign),
            false => label,
        }
    };
    Some((label(lo, -1.0), label(hi, 1.0)))
}

/// Whether the frame holds a name's ends as objects a replay does not split
/// by kind, which have no lattice (`_snap_to_samples` skips them): the
/// candidates type no column of them (several kinds, or none), and the
/// rows replayed state each in one kind.
pub fn untyped(candidates: &Relation, rows: &Relation, name: &str) -> bool {
    if candidates.hot(name).is_some() || typed(candidates, name, 0) {
        return false;
    }
    let split = (0..3).any(|w| !typed(candidates, name, w) && kinds(rows, name, w).len() > 1);
    !split
}

/// Whether rows type one of a name's columns (0 min, 1 max, 2 step):
/// numbers where every row holding it holds numbers, else one kind.
fn typed(rel: &Relation, name: &str, which: usize) -> bool {
    let held: Vec<Family> = rel
        .coords_named(name)
        .filter(|c| (0..rel.len()).any(|i| c.held(i)))
        .map(|c| c.family)
        .collect();
    let numbers = !held.is_empty() && held.iter().all(|f| *f == Family::Num);
    numbers || kinds(rel, name, which).len() == 1
}

/// The kinds of the values rows state in one of a name's columns:
/// numbers, instants, durations or text.
fn kinds(rel: &Relation, name: &str, which: usize) -> Vec<u8> {
    fn bound(c: &CoordCol, which: usize) -> &Bounds {
        match which {
            0 => &c.lo,
            1 => &c.hi,
            _ => &c.step,
        }
    }
    let mut out = vec![];
    for c in rel.coords_named(name) {
        let kind = match c.family {
            Family::Num => 0,
            Family::Time if which < 2 => 1,
            Family::Time | Family::Dur => 2,
            Family::Str => 3,
        };
        if !out.contains(&kind) && (0..rel.len()).any(|i| c.held(i) && !bound(c, which).is_blank(i))
        {
            out.push(kind);
        }
    }
    out
}
