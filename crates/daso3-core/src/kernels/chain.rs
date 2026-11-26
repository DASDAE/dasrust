//! A chain of steps run on an array in one engine call. Steps along one
//! axis that keep finite data finite run fused, a block of lanes a job on
//! the engine's pool, so each lane is read once for all of them; any other
//! step is a pass of its own.

use super::dense::Dense;
use super::ops::{Along, Float, Step};

/// Whether a step may run fused with the step along the same axis before
/// it: one that cannot make a finite lane NaN, which the next step's
/// numpy kernel would treat by its NaN rules.
fn fusable(step: &Step) -> Option<(usize, &Along)> {
    match step {
        Step::Along { axis, op } if !matches!(op, Along::Standardize) => Some((*axis, op)),
        _ => None,
    }
}

/// The steps the engine ran on `input`, of `float`, in order, and the
/// array they made: all of them, or those before the first it declined.
pub fn run(steps: &[Step], input: Dense, mut float: Float) -> (usize, Dense) {
    let (mut at, mut held) = (0, input);
    while at < steps.len() {
        let first = fusable(&steps[at]);
        let mut ops = vec![];
        if let Some((axis, _)) = first {
            ops.extend(
                steps[at..]
                    .iter()
                    .map_while(|s| fusable(s).filter(|(a, _)| *a == axis).map(|(_, op)| op)),
            );
        }
        let (n, out) = match (first, ops.len()) {
            (Some((axis, _)), 2..) => (ops.len(), Step::fused(axis, &ops, &held, float)),
            _ => (1, steps[at].run(&held, float)),
        };
        match out {
            Some(made) => {
                float = steps[at..at + n].iter().fold(float, |f, s| s.float_out(f));
                held = made;
                at += n;
            }
            None => break,
        }
    }
    (at, held)
}

/// Whether a step runs in place on a slab: one along an axis, or on each
/// sample alone keeping its float.
pub fn in_place_step(step: &Step) -> bool {
    match step {
        Step::Arith(arith) => !arith.widens(),
        _ => matches!(
            step,
            Step::Along { .. } | Step::Filter { .. } | Step::Map(_) | Step::Gain(_)
        ),
    }
}

/// The steps, each along an axis, run in place on the C-ordered `values`
/// of `shape`, those along one axis that may fuse in one pass; false where
/// the engine declined one, the values then part written.
pub fn in_place(steps: &[Step], values: &mut [u8], shape: &[usize], float: Float) -> bool {
    let mut at = 0;
    while at < steps.len() {
        let done = match &steps[at] {
            Step::Filter { axis, sections } => {
                Some(Step::filter_in_place(*axis, sections, values, shape, float))
            }
            Step::Map(map) => Some(Step::map_in_place(*map, values, shape, float)),
            Step::Arith(arith) => Some(Step::arith_in_place(*arith, values, shape, float)),
            Step::Gain(gains) => Some(Step::gain_in_place(gains, values, shape, float)),
            _ => None,
        };
        if let Some(done) = done {
            if !done {
                return false;
            }
            at += 1;
            continue;
        }
        let Step::Along { axis, op } = &steps[at] else {
            return false;
        };
        let mut ops = vec![op];
        if fusable(&steps[at]).is_some() {
            ops.extend(
                steps[at + 1..]
                    .iter()
                    .map_while(|s| fusable(s).filter(|(a, _)| a == axis).map(|(_, op)| op)),
            );
        }
        if !Step::fused_in_place(*axis, &ops, values, shape, float) {
            return false;
        }
        at += ops.len();
    }
    true
}
