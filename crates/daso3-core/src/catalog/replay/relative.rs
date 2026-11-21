//! A relative range: each row's ends recovered where an earlier selection
//! of the coordinate cut them (`_relative_endpoints`), then the row's
//! window resolved from them (`_adjust_relative_envelopes`).

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::Array;

use super::ends::{Ends, get};
use super::rebuild::{extremes, row_coord, select};
use super::{Amount, Rel, Sel, Selection, State, named};
use crate::relation::defs::Bound;

/// The rows, by position before any selection, whose ends a relative
/// selection of each name could not recover.
pub type Uncertain = Vec<(Arc<str>, HashSet<usize>)>;

/// Recover each row's ends from the coordinate its untrimmed envelope
/// states, the earlier selections of the name replayed on it. A row
/// lying across other dimensions than the ones selected, or one stating
/// no evenly sampled coordinate, is uncertain; one an earlier selection
/// empties is marked empty.
pub fn endpoints(state: &mut State, previous: &[Selection], selection: &Selection) -> Uncertain {
    let before = named(previous);
    if before.is_empty() {
        return vec![];
    }
    // relative windows mark what they cut, so an unmarked row is whole
    let all_relative = previous.iter().all(|s| s.relative && !s.samples);
    let whole: Vec<bool> = state
        .modified()
        .iter()
        .map(|m| all_relative && !m)
        .collect();
    let mut out = vec![];
    for (name, _) in &selection.coords {
        let columns = state.columns(name);
        if columns.is_empty() {
            continue;
        }
        let earlier: Vec<&Sel> = previous
            .iter()
            .flat_map(|s| s.coords.iter().filter(|(n, _)| n == name).map(|(_, x)| x))
            .collect();
        let mut unknown = HashSet::new();
        let mut ends: Vec<(usize, Ends, Ends)> = columns
            .iter()
            .map(|&c| {
                let col = &state.rel.coords[c];
                (c, Ends::of(&col.lo), Ends::of(&col.hi))
            })
            .collect();
        for (i, &whole) in whole.iter().enumerate() {
            if whole {
                continue;
            }
            let dims: HashSet<&str> = state.rel.rows.dims.value(i).split(',').collect();
            if !dims.contains(&**name) || before.iter().any(|n| !dims.contains(&**n)) {
                unknown.insert(state.at[i]);
                continue;
            }
            if earlier.is_empty() {
                continue;
            }
            let Some(c) = state.holding(&columns, i) else {
                unknown.insert(state.at[i]);
                continue;
            };
            let col = &state.rel.coords[c];
            let def = state.rel.defs.get(col.def.value(i));
            let units = col.units.is_valid(i).then(|| col.units.value(i));
            let mut coord = row_coord(col, i, def);
            for sel in &earlier {
                coord = match coord {
                    Some(x) if !x.is_empty() => select(&x, sel, col.family, units),
                    other => other,
                };
            }
            let Some(coord) = coord else {
                unknown.insert(state.at[i]);
                continue;
            };
            match extremes(&coord) {
                Some((lo, hi)) if !coord.is_empty() => {
                    let (_, l, h) = ends.iter_mut().find(|(x, _, _)| *x == c).expect("listed");
                    l.set(i, &lo);
                    h.set(i, &hi);
                }
                _ => state.emptied[i] = true,
            }
        }
        for (c, lo, hi) in ends {
            state.rel.coords[c].lo = lo.finish();
            state.rel.coords[c].hi = hi.finish();
        }
        out.push((name.clone(), unknown));
    }
    out
}

/// A window end resolved for one row: its value (the open end where it
/// is open or cannot be resolved), whether it could not be, and whether
/// it counts from the start.
struct Resolved<T> {
    value: T,
    unresolved: bool,
    from_start: Option<bool>,
}

/// What a family's numbers need for a window.
trait Scalar: Copy + PartialOrd {
    fn plus(self, other: Self) -> Self;
    fn percent(min: Self, max: Self, p: f64) -> Self;
    /// What an offset adds to a row of these units, None where it cannot
    /// be added (the arithmetic would fail).
    fn offset(amount: &Amount, units: Option<&str>, mixed: bool) -> Option<Self>;
    /// Whether an infinite offset leaves the end open.
    const TIME: bool;
}

impl Scalar for f64 {
    const TIME: bool = false;
    fn plus(self, o: f64) -> f64 {
        self + o
    }
    fn percent(min: f64, max: f64, p: f64) -> f64 {
        (if p >= 0.0 { min } else { max }) + p / 100.0 * (max - min)
    }
    fn offset(amount: &Amount, units: Option<&str>, _: bool) -> Option<f64> {
        match amount {
            Amount::Number { num, .. } => Some(*num),
            Amount::Duration(_) => None,
            Amount::Quantity { by_unit, .. } => {
                let units = units.filter(|u| !u.is_empty())?;
                by_unit.iter().find(|(u, _)| &**u == units).map(|(_, m)| *m)
            }
        }
    }
}

/// A float32 coordinate's ends, which dascore's arithmetic keeps at
/// float32, a Python number cast to it.
impl Scalar for f32 {
    const TIME: bool = false;
    fn plus(self, o: f32) -> f32 {
        self + o
    }
    fn percent(min: f32, max: f32, p: f64) -> f32 {
        (if p >= 0.0 { min } else { max }) + (p / 100.0) as f32 * (max - min)
    }
    fn offset(amount: &Amount, units: Option<&str>, mixed: bool) -> Option<f32> {
        f64::offset(amount, units, mixed).map(|x| x as f32)
    }
}

impl Scalar for i128 {
    const TIME: bool = true;
    fn plus(self, o: i128) -> i128 {
        self + o
    }
    fn percent(min: i128, max: i128, p: f64) -> i128 {
        (if p >= 0.0 { min } else { max }) + ((max - min) as f64 * (p / 100.0)) as i128
    }
    fn offset(amount: &Amount, _: Option<&str>, mixed: bool) -> Option<i128> {
        // a frame of mixed families adds the value itself, which only a
        // duration does to a time
        match amount {
            Amount::Duration(t) => Some(*t as i128),
            Amount::Number { ticks, .. } | Amount::Quantity { ticks, .. } if !mixed => {
                ticks.map(|t| t as i128)
            }
            _ => None,
        }
    }
}

fn resolve<T: Scalar>(
    end: &Rel,
    (min, max, open): (T, T, T),
    units: Option<&str>,
    mixed: bool,
) -> Resolved<T> {
    let open_end = |unresolved| Resolved {
        value: open,
        unresolved,
        from_start: None,
    };
    match end {
        Rel::Open => open_end(false),
        Rel::Unresolved => open_end(true),
        Rel::Percent(p) => Resolved {
            value: T::percent(min, max, *p),
            unresolved: false,
            from_start: None,
        },
        Rel::Offset(o) if T::TIME && !mixed && !o.finite => open_end(false),
        Rel::Offset(o) => match T::offset(&o.amount, units, mixed) {
            Some(offset) => Resolved {
                value: if o.from_start { min } else { max }.plus(offset),
                unresolved: false,
                from_start: Some(o.from_start),
            },
            None => open_end(true),
        },
    }
}

/// One row's window: its new ends, whether it keeps the row, and whether
/// the window moved or could not be resolved.
fn window<T: Scalar>(
    (lo, hi): (&Rel, &Rel),
    (min, max): (T, T),
    (units, mixed, uncertain): (Option<&str>, bool, bool),
    tiny: impl Fn(T, T) -> bool,
) -> (T, T, bool, bool) {
    let left = resolve(lo, (min, max, min), units, mixed);
    let right = resolve(hi, (min, max, max), units, mixed);
    let unresolved = left.unresolved || right.unresolved || uncertain;
    let same = left.from_start.is_some() && left.from_start == right.from_start;
    let min_to_max = left.from_start == Some(true) && right.from_start == Some(false);
    let (l, r) = (left.value, right.value);
    let crossed = l > r && (same || min_to_max) && !tiny(l, r);
    let (new_min, new_max) = if unresolved { (min, max) } else { (l, r) };
    let fits = new_min <= new_max && new_min <= max && new_max >= min;
    let kept = (fits || unresolved) && !crossed;
    let moved = unresolved || !kept || new_min > min || new_max < max;
    let clamp = |x: T| {
        if x < min {
            min
        } else if x > max {
            max
        } else {
            x
        }
    };
    (clamp(new_min), clamp(new_max), kept, moved)
}

/// Resolve each row's window; rows whose window is empty or crossed, or
/// whose patch an earlier selection emptied, drop.
pub fn replay(state: &mut State, selection: &Selection, uncertain: &Uncertain) {
    let sizes = &state.rel.rows.data_size;
    let keep: Vec<bool> = (0..state.len())
        .map(|i| !(sizes.is_valid(i) && sizes.value(i) == 0))
        .collect();
    state.keep(&keep);
    for (name, sel) in &selection.coords {
        let n = state.len();
        let mut modified = state.modified();
        let columns = state.columns(name);
        let Sel::Relative(lo, hi) = sel else {
            modified.iter_mut().for_each(|m| *m = true);
            state.set_modified(modified);
            continue;
        };
        if columns.is_empty() {
            modified.iter_mut().for_each(|m| *m = true);
            state.set_modified(modified);
            continue;
        }
        let mixed = state.mixed(name);
        let blind = uncertain
            .iter()
            .find(|(x, _)| x == name)
            .map(|(_, rows)| rows);
        let mut keep = vec![true; n];
        let mut ends: Vec<(usize, Ends, Ends)> = columns
            .iter()
            .map(|&c| {
                let col = &state.rel.coords[c];
                (c, Ends::of(&col.lo), Ends::of(&col.hi))
            })
            .collect();
        for i in 0..n {
            keep[i] = !state.emptied[i];
            let found = state.holding(&columns, i);
            let Some((c, l, h)) = found.and_then(|c| ends.iter_mut().find(|(x, _, _)| *x == c))
            else {
                modified[i] = true;
                continue;
            };
            let col = &state.rel.coords[*c];
            let narrow =
                col.dtype.is_valid(i) && matches!(col.dtype.value(i), "float16" | "float32");
            modified[i] |= narrow;
            let units = col.units.is_valid(i).then(|| col.units.value(i));
            let doubt = blind.is_some_and(|b| b.contains(&state.at[i]));
            let how = (units, mixed, doubt);
            match (get(&col.lo, i), get(&col.hi, i)) {
                (Some(Bound::Num(min)), Some(Bound::Num(max))) if narrow => {
                    let (min, max) = (min as f32, max as f32);
                    let tiny = |l: f32, r: f32| {
                        let extent = l.abs().max(r.abs()) + (max - min).abs();
                        l - r <= 4.0 * f32::EPSILON * extent
                    };
                    let (x, y, kept, moved) = window((lo, hi), (min, max), how, tiny);
                    keep[i] &= kept;
                    modified[i] |= moved;
                    l.set(i, &Bound::Num(x as f64));
                    h.set(i, &Bound::Num(y as f64));
                }
                (Some(Bound::Num(min)), Some(Bound::Num(max))) => {
                    let tiny = |l: f64, r: f64| {
                        let extent = l.abs().max(r.abs()) + (max - min).abs();
                        l - r <= 4.0 * f64::EPSILON * extent
                    };
                    let (x, y, kept, moved) = window((lo, hi), (min, max), how, tiny);
                    keep[i] &= kept;
                    modified[i] |= moved;
                    l.set(i, &Bound::Num(x));
                    h.set(i, &Bound::Num(y));
                }
                (Some(Bound::Ticks(min)), Some(Bound::Ticks(max))) => {
                    let (min, max) = (min as i128, max as i128);
                    let (x, y, kept, moved) = window((lo, hi), (min, max), how, |_, _| false);
                    keep[i] &= kept;
                    modified[i] |= moved;
                    l.set(i, &Bound::Ticks(x as i64));
                    h.set(i, &Bound::Ticks(y as i64));
                }
                _ => modified[i] = true,
            }
        }
        for (c, l, h) in ends {
            state.rel.coords[c].lo = l.finish();
            state.rel.coords[c].hi = h.finish();
        }
        state.set_modified(modified);
        state.keep(&keep);
    }
}
