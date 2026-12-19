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

#[cfg(test)]
mod tests {
    use arrow_buffer::MutableBuffer;

    use super::*;
    use crate::kernels::calculus::Spacing;
    use crate::kernels::ops::Reduction;
    use crate::kernels::pointwise::{Arith, Map, Term};

    /// `values` in memory aligned for float64.
    fn held(values: &[f64]) -> MutableBuffer {
        MutableBuffer::from(values.to_vec())
    }

    fn product(value: f64) -> Step {
        let term = Term {
            add: false,
            value,
            wide: false,
        };
        Step::Arith(Arith::new(&[term]).unwrap())
    }

    fn demean(axis: usize) -> Step {
        Step::Along {
            axis,
            op: Along::Demean,
        }
    }

    #[test]
    fn steps_in_place_run_in_turn() {
        // |x|, doubled, each row's mean taken out: numpy's values
        let mut values = held(&[-1.0, 2.0, -3.0, 4.0]);
        let steps = [Step::Map(Map::Abs), product(2.0), demean(1)];
        assert!(in_place(&steps, values.as_slice_mut(), &[2, 2], Float::F64));
        assert_eq!(values.typed_data::<f64>(), [-1.0, 1.0, -1.0, 1.0]);
    }

    #[test]
    fn steps_in_place_decline_what_numpy_runs() {
        // a product past the float, a lane holding NaN, a reduction
        let mut values = held(&[10.0, 1.0, 1.0, 1.0]);
        let past = [product(1e308)];
        assert!(!in_place(&past, values.as_slice_mut(), &[2, 2], Float::F64));
        let mut values = held(&[f64::NAN, 1.0, 1.0, 1.0]);
        let along = [demean(1)];
        assert!(!in_place(
            &along,
            values.as_slice_mut(),
            &[2, 2],
            Float::F64
        ));
        let mean = Step::Reduce {
            op: Reduction::Mean,
            axes: vec![(0, true)],
        };
        let mut values = held(&[1.0; 4]);
        assert!(!in_place(
            &[mean],
            values.as_slice_mut(),
            &[2, 2],
            Float::F64
        ));
    }

    #[test]
    fn in_place_steps_refuse_bytes_not_of_the_shape() {
        // bytes for three samples, of a shape of four; an empty array; a
        // derivative a row at a time across a lane holding NaN
        let derivative = Along::Differentiate {
            spacing: Spacing {
                dx: 1.0,
                wide: false,
            },
            step: 1,
        };
        let mut three = held(&[1.0; 3]);
        let bytes = three.as_slice_mut();
        assert!(!Step::map_in_place(Map::Abs, bytes, &[4], Float::F64));
        assert!(!Step::fused_in_place(
            0,
            &[&Along::Demean],
            bytes,
            &[4],
            Float::F64
        ));
        assert!(!Step::fused_in_place(
            0,
            &[&Along::Demean],
            &mut [],
            &[0, 2],
            Float::F64
        ));
        let mut values = held(&[1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0]);
        let ops = [&derivative];
        assert!(!Step::fused_in_place(
            0,
            &ops,
            values.as_slice_mut(),
            &[3, 2],
            Float::F64
        ));
    }
}
