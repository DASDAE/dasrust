//! The operations along an axis on data `Step::run` leaves to numpy, for a
//! caller with no numpy: arrays holding NaN or infinity, or none at all, and
//! lanes whose float64 fit leaves the range of float64. Each lane is
//! computed as dascore's numpy kernels compute it there: a NaN is a missing
//! sample, left out of a norm, a mean, a fit and an integral, and stays NaN;
//! an infinity is a value like any other.

use ndarray::{Array1, ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1};

use super::calculus::{self, Gaps};
use super::dense::Dense;
use super::lanes::{Sample, dense_of, like, map_lanes, view};
use super::ops::{self, Along, Float, Norm, Step};
use super::sum::{self, Order};

/// `op` along an axis of an array of `float`, whatever it holds; None where
/// the array is not `float`'s to read in place.
pub fn along(op: &Along, axis: usize, input: &Dense, float: Float) -> Option<Dense> {
    let op = op.clone();
    let step = Step::Along { axis, op };
    step.run(input, float).or_else(|| {
        let Step::Along { op, .. } = &step else {
            unreachable!("a step along an axis")
        };
        match float {
            Float::F32 => each::<f32>(op, axis, input),
            Float::F64 => each::<f64>(op, axis, input),
            Float::C64 | Float::C128 => None,
        }
    })
}

fn each<T: Sample>(op: &Along, axis: usize, input: &Dense) -> Option<Dense> {
    let x = view::<T>(input)?;
    if x.is_empty() {
        return Some(dense_of(like(&x)));
    }
    let order = Order::along(&x, axis);
    let missing = any_nan(&x);
    Some(dense_of(map_lanes(&x, axis, |lane, out| {
        one(op, lane, out, order, missing)
    })))
}

/// Whether a sample is missing, which dascore asks of the whole array, not
/// of each lane.
pub fn any_nan<T: Sample>(x: &ArrayViewD<'_, T>) -> bool {
    x.iter().any(|v| v.is_nan())
}

/// Each lane of an array with samples missing less its least-squares line,
/// or its mean where not `linear` (`_nan_detrend`).
pub fn detrended<T: Sample>(x: &ArrayViewD<'_, T>, axis: usize, linear: bool) -> ArrayD<T> {
    let order = Order::along(x, axis);
    map_lanes(x, axis, |lane, out| fitted(lane, out, order, linear))
}

fn one<T: Sample>(
    op: &Along,
    x: ArrayView1<'_, T>,
    mut out: ArrayViewMut1<'_, T>,
    order: Order,
    missing: bool,
) {
    match op {
        Along::Detrend if missing => fitted(x, out, order, true),
        Along::Detrend => scaled(x, out, order),
        Along::Demean => {
            let (m, _) = sum::valid_moments(x, order);
            out.zip_mut_with(&x, |o, &v| *o = v - m);
        }
        Along::Standardize => {
            let (m, s) = sum::valid_moments(x, order);
            out.zip_mut_with(&x, |o, &v| *o = (v - m) / s);
        }
        Along::Normalize(norm @ (Norm::L1 | Norm::L2)) => {
            let divisor = match norm {
                Norm::L1 => sum::valid_of(x, order, |v| v.abs()),
                _ => sum::valid_of(x, order, |v| v.abs() * v.abs()).sqrt(),
            };
            out.zip_mut_with(&x, |o, &v| *o = ops::divided(v, divisor));
        }
        Along::Integrate(spacing) => {
            calculus::cumulative(x, out, Gaps::Even(spacing.dx), missing);
        }
        _ => ops::along(op, x, out, order),
    }
}

/// The lane less the least-squares line, or the mean, of its samples but
/// NaN, fitted in float64, a missing one adding zero to each sum in its
/// turn as numpy adds it: NaN throughout where they are too few to fit.
fn fitted<T: Sample>(
    x: ArrayView1<'_, T>,
    mut out: ArrayViewMut1<'_, T>,
    order: Order,
    linear: bool,
) {
    let total = |f: &dyn Fn(f64, f64) -> f64| {
        let term = |(i, v): (usize, &T)| {
            if v.is_nan() {
                0.0
            } else {
                f(i as f64, v.wide())
            }
        };
        let terms: Array1<f64> = x.iter().enumerate().map(term).collect();
        sum::lane(terms.view(), order)
    };
    let count = total(&|_, _| 1.0);
    let mean = total(&|_, v| v) / count;
    if !linear {
        out.zip_mut_with(&x, |o, v| *o = T::narrow(v.wide() - mean));
        return;
    }
    let middle = total(&|i, _| i) / count;
    let spread = total(&|i, _| (i - middle) * (i - middle));
    let slope = total(&|i, v| (i - middle) * v) / spread;
    for (i, (o, v)) in out.iter_mut().zip(x).enumerate() {
        *o = T::narrow(v.wide() - (mean + slope * (i as f64 - middle)));
    }
}

/// The linear detrend of a lane scaled, where its samples are too small or
/// too large for the fit's float64, by a power of two that brings them in
/// range, and back.
fn scaled<T: Sample>(x: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, order: Order) {
    let largest = ops::largest_magnitude(x).wide();
    let scale = match largest {
        x if x > 0.0 && x < 1e-150 => 2f64.powi(500),
        x if x > 1e150 => 2f64.powi(-500),
        _ => return ops::along(&Along::Detrend, x, out, order),
    };
    let within = x.mapv(|v| v.wide() * scale);
    let mut fitted = within.clone();
    ops::along(&Along::Detrend, within.view(), fitted.view_mut(), order);
    out.zip_mut_with(&fitted, |o, v| *o = T::narrow(v / scale));
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    fn run(op: &Along, rows: [[f64; 4]; 2]) -> Vec<f64> {
        let x = dense_of(arr2(&rows).into_dyn());
        let out = along(op, 1, &x, Float::F64).unwrap();
        view::<f64>(&out).unwrap().iter().copied().collect()
    }

    fn assert_close(got: &[f64], expected: &[f64]) {
        for (g, e) in got.iter().zip(expected) {
            let same = g.is_nan() && e.is_nan() || (g - e).abs() < 1e-12;
            assert!(same, "{got:?} against {expected:?}");
        }
    }

    #[test]
    fn a_nan_is_a_missing_sample() {
        let nan = f64::NAN;
        let rows = [[1.0, nan, 3.0, 5.0], [nan, nan, 2.0, nan]];
        let means = run(&Along::Demean, rows);
        assert_close(&means, &[-2.0, nan, 0.0, 2.0, nan, nan, 0.0, nan]);
        let norms = run(&Along::Normalize(Norm::L1), rows);
        assert_close(
            &norms,
            &[1.0 / 9.0, nan, 1.0 / 3.0, 5.0 / 9.0, nan, nan, 1.0, nan],
        );
        // the line through the three: 0.857 + 1.286 i
        let lines = run(&Along::Detrend, rows);
        let (a, b) = (6.0 / 7.0, 9.0 / 7.0);
        let line = [1.0 - a, nan, 3.0 - a - 2.0 * b, 5.0 - a - 3.0 * b];
        assert_close(&lines[..4], &line);
        assert!(lines[4..].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn a_mean_is_taken_out_in_float64() {
        let nan = f32::NAN;
        let x = arr2(&[
            [1e6f32, 1e6 + 0.125, 1e6 + 0.125, nan],
            [nan, 1e38, 2e38, 1e38],
        ]);
        let out = detrended(&x.view().into_dyn(), 1, false);
        assert_eq!(out[[0, 0]], -0.083333336);
        assert_eq!(out[[0, 1]], 0.041666668);
        assert!(out.iter().filter(|v| v.is_nan()).count() == 2 && out[[1, 2]].is_finite());
    }

    #[test]
    fn lanes_at_the_ends_of_float64_are_detrended() {
        let high = [0.0, 1e308, 0.0, 1.5e308];
        let low = [0.0, 1e-320, 0.0, 4e-320];
        let out = run(&Along::Detrend, [high, low]);
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        // the residuals of 0, 1, 0, 1.5 about 0.1 + 0.35 i
        let line = [-0.1, 0.55, -0.8, 0.35].map(|v| v * 1e308);
        for (got, expected) in out.iter().zip(line) {
            assert!((got - expected).abs() < 1e294, "{out:?}");
        }
        assert!(out[4..].iter().any(|v| *v != 0.0));
    }

    #[test]
    fn no_samples_are_none() {
        let x = dense_of(ArrayD::<f32>::zeros(vec![0, 4]));
        let out = along(&Along::Detrend, 1, &x, Float::F32).unwrap();
        assert_eq!(out.shape(), [0, 4]);
    }
}
