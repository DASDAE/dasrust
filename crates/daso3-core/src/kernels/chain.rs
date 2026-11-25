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

/// The steps the engine ran on `input`, in order, and the array they made:
/// all of them, or those before the first it declined.
pub fn run(steps: &[Step], input: Dense, float: Float) -> (usize, Dense) {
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
                held = made;
                at += n;
            }
            None => break,
        }
    }
    (at, held)
}
