//! A sample range on one coordinate: positions counted from each row's
//! envelope by its step, the stop excluded, or from the samples the row
//! is known to keep where they are followed. It never drops a row; a row
//! it empties states no envelope and is marked empty.

use arrow_array::Array;

use super::ends::Ends;
use super::track::Tracker;
use super::{Sel, State};
use crate::relation::defs::Bound;

/// Python's slice clamping of one end against a count, as dascore counts
/// it from an envelope: a negative index from the end, at least zero.
fn position(index: Option<i64>, count: f64) -> Option<f64> {
    index.map(|i| {
        if i >= 0 {
            i as f64
        } else {
            (count + i as f64).max(0.0)
        }
    })
}

/// A row's new ends, counted from its envelope; None where its count
/// cannot be told.
fn counted(
    lo: f64,
    hi: f64,
    step: f64,
    (start, stop): (Option<i64>, Option<i64>),
) -> Option<(f64, f64)> {
    let width = step.abs();
    let count = ((hi - lo) / width).round_ties_even() + 1.0;
    if count.is_nan() {
        return None;
    }
    let first = position(start, count).map(|p| p * width);
    let last = position(stop, count).map(|p| (p - 1.0) * width);
    Some(if step < 0.0 {
        (last.map_or(lo, |l| hi - l), first.map_or(hi, |f| hi - f))
    } else {
        (first.map_or(lo, |f| lo + f), last.map_or(hi, |l| lo + l))
    })
}

/// The same in ticks, exactly.
fn counted_ticks(
    lo: i64,
    hi: i64,
    step: i64,
    (start, stop): (Option<i64>, Option<i64>),
) -> (i128, i128) {
    let (lo, hi, width) = (lo as i128, hi as i128, (step as i128).abs());
    // counted in seconds, as dascore's `to_float` gives durations
    let seconds = |ns: i128| ns as f64 / 1e9;
    let count = (seconds(hi - lo) / seconds(width)).round_ties_even() + 1.0;
    let first = position(start, count).map(|p| p as i128 * width);
    let last = position(stop, count).map(|p| (p as i128 - 1) * width);
    if step < 0 {
        (last.map_or(lo, |l| hi - l), first.map_or(hi, |f| hi - f))
    } else {
        (first.map_or(lo, |f| lo + f), last.map_or(hi, |l| lo + l))
    }
}

pub fn replay(state: &mut State, tracker: &mut Tracker, name: &str, sel: &Sel) {
    let columns = state.columns(name);
    let n = state.len();
    let stepped = |state: &State, c: usize| {
        (0..n).any(|i| state.rel.coords[c].held(i) && !state.rel.coords[c].step.is_null(i))
    };
    let Sel::Samples(start, stop) = sel else {
        tracker.lose(state, name);
        return;
    };
    if !columns.iter().any(|&c| stepped(state, c)) {
        tracker.lose(state, name);
        return;
    }
    let lost = tracker.lost(state, name);
    tracker.by_samples(state, name, (*start, *stop));
    let followed = tracker.sample_ends(state, name);
    for c in columns {
        let col = &state.rel.coords[c];
        let (mut los, mut his, mut steps) =
            (Ends::of(&col.lo), Ends::of(&col.hi), Ends::of(&col.step));
        let mut grids = vec![];
        for i in (0..n).filter(|&i| col.held(i)) {
            let ends = (col.lo.get(i), col.hi.get(i), col.step.get(i));
            let (new, old) = match ends {
                _ if lost[i] => continue,
                (Some(Bound::Num(lo)), Some(Bound::Num(hi)), Some(Bound::Num(step))) => {
                    let Some((a, b)) = counted(lo, hi, step, (*start, *stop)) else {
                        continue;
                    };
                    (
                        (Bound::Num(a), Bound::Num(b)),
                        (Bound::Num(lo), Bound::Num(hi)),
                    )
                }
                (Some(Bound::Ticks(lo)), Some(Bound::Ticks(hi)), Some(Bound::Ticks(step))) => {
                    let (a, b) = counted_ticks(lo, hi, step, (*start, *stop));
                    let (a, b) = (
                        a.clamp(i64::MIN as i128, i64::MAX as i128),
                        b.clamp(i64::MIN as i128, i64::MAX as i128),
                    );
                    (
                        (Bound::Ticks(a as i64), Bound::Ticks(b as i64)),
                        (Bound::Ticks(lo), Bound::Ticks(hi)),
                    )
                }
                _ => continue,
            };
            // a row whose samples are followed ends on the ones it keeps,
            // and states their exact grid where it stated one
            let ((a, b), grid) = followed.get(&state.at[i]).cloned().unwrap_or((new, None));
            if !(a <= b && a <= old.1 && old.0 <= b) {
                los.clear(i);
                his.clear(i);
                steps.clear(i);
                state.emptied[i] = true;
                continue;
            }
            if let Some(g) = grid.filter(|_| col.num.is_valid(i)) {
                grids.push((i, g));
            }
            los.set(i, &clamp(a, &old));
            his.set(i, &clamp(b, &old));
        }
        let col = &mut state.rel.coords[c];
        col.lo = los.finish();
        col.hi = his.finish();
        col.step = steps.finish();
        col.restate_grids(&grids);
    }
}

/// A bound held within a row's old ends.
fn clamp(b: Bound, (lo, hi): &(Bound, Bound)) -> Bound {
    match (b, lo, hi) {
        (Bound::Num(x), Bound::Num(l), Bound::Num(h)) => Bound::Num(x.max(*l).min(*h)),
        (Bound::Ticks(x), Bound::Ticks(l), Bound::Ticks(h)) => Bound::Ticks(x.max(*l).min(*h)),
        (b, _, _) => b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_as_python_slices() {
        // five samples 0..=4 by 1
        assert_eq!(counted(0.0, 4.0, 1.0, (Some(1), Some(3))), Some((1.0, 2.0)));
        assert_eq!(counted(0.0, 4.0, 1.0, (Some(-2), None)), Some((3.0, 4.0)));
        assert_eq!(counted(0.0, 4.0, 1.0, (None, Some(-1))), Some((0.0, 3.0)));
        assert_eq!(counted(0.0, 4.0, 1.0, (Some(-9), None)), Some((0.0, 4.0)));
        // positions past the end are not clamped: the row is emptied
        assert_eq!(counted(0.0, 4.0, 1.0, (Some(7), None)), Some((7.0, 4.0)));
        // a descending grid counts from its greatest label
        assert_eq!(
            counted(0.0, 4.0, -1.0, (Some(1), Some(3))),
            Some((2.0, 3.0))
        );
        assert_eq!(counted(f64::NAN, 4.0, 1.0, (Some(1), None)), None);
    }

    #[test]
    fn counts_by_the_step_from_the_first_label() {
        // five samples 10..=18 by 2, as dascore's frame counts them
        assert_eq!(
            counted(10.0, 18.0, 2.0, (Some(1), Some(3))),
            Some((12.0, 14.0))
        );
        assert_eq!(
            counted(10.0, 18.0, 2.0, (Some(-2), None)),
            Some((16.0, 18.0))
        );
        assert_eq!(
            counted(10.0, 18.0, -2.0, (Some(1), Some(3))),
            Some((14.0, 16.0))
        );
        // six ticks 100..=120 by 4, either way
        assert_eq!(counted_ticks(100, 120, 4, (Some(1), Some(3))), (104, 108));
        assert_eq!(counted_ticks(100, 120, -4, (Some(1), Some(3))), (112, 116));
    }

    #[test]
    fn counts_ticks_in_float_seconds() {
        // 350 ms by 100 ms is 3.4999999999999996 steps in seconds: four
        // samples, the last at 300 ms
        let start = 1_704_153_600_000_000_000;
        let (lo, hi) = counted_ticks(start, start + 350_000_000, 100_000_000, (Some(-1), None));
        let start = start as i128;
        assert_eq!((lo, hi), (start + 300_000_000, start + 350_000_000));
    }

    #[test]
    fn counts_round_half_to_even() {
        // an envelope cut between samples: 2.5 steps round to 2, as numpy does
        assert_eq!(counted(0.0, 2.5, 1.0, (Some(-1), None)), Some((2.0, 2.5)));
    }

    #[test]
    fn counts_ticks_exactly() {
        let start = 1_704_153_600_000_000_000;
        let (lo, hi) = counted_ticks(start, start + 9, 1, (Some(-2), None));
        assert_eq!((lo, hi), (start as i128 + 8, start as i128 + 9));
    }
}
