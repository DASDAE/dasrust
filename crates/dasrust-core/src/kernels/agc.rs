//! Samples divided by the norm of a window centred on each
//! (`Patch.normalize` with a window, automatic gain control), as dascore's
//! numpy kernel computes it: each window's mean of the samples' powers
//! summed on its own in scipy's order, so a loud sample leaves nothing
//! behind it, or its largest magnitude. A window running off an end reads
//! the samples reflected there. A sample not finite counts in no window.

use ndarray::{ArrayD, ArrayViewD, Zip};

use super::correlate::{Correlation, correlated};
use super::edges::Mode;
use super::lanes::Sample;
use super::ops::{Norm, Reduction};
use super::windows::{self, Windows};

/// Each sample over the norm of the `window` samples centred on it, an odd
/// number, along `axis`; None for `Norm::Bit`, which has no window, for no
/// samples, and for the largest of more than a lane has.
pub fn scaled<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    norm: Norm,
    window: usize,
) -> Option<ArrayD<T>> {
    let filled = x.mapv(|v| if v.is_finite() { v.abs() } else { T::zero() });
    let norms = match norm {
        Norm::Bit => return None,
        Norm::Max => extremes(&filled.view(), axis, window)?,
        Norm::L1 => means(x, &filled, axis, window)?,
        Norm::L2 => means(x, &filled.mapv(|v| v * v), axis, window)?.mapv(T::sqrt),
    };
    let mut out = norms;
    Zip::from(&mut out).and(x).for_each(|o, &v| {
        // a mean of zeros can come a hair below zero
        let divisor = if *o <= T::zero() { T::one() } else { *o };
        *o = v / divisor;
    });
    Some(out)
}

/// The mean of the finite samples' `powers` in the window of each sample.
fn means<T: Sample>(
    x: &ArrayViewD<'_, T>,
    powers: &ArrayD<T>,
    axis: usize,
    window: usize,
) -> Option<ArrayD<T>> {
    let weight = T::narrow(1.0 / window as f64).wide();
    let passes = [Correlation {
        axis,
        weights: vec![weight; window],
        mode: Mode::Reflect,
        cval: 0.0,
        ends: None,
    }];
    let marked = |test: &dyn Fn(T) -> bool, of: &ArrayViewD<'_, T>| {
        let marks = of.mapv(|v| if test(v) { T::one() } else { T::zero() });
        correlated(&passes, &marks.view())
    };
    // a power past the data's float takes the mean of its windows with it
    let past = |v: T| v.is_infinite();
    let mut out = if powers.iter().any(|&v| past(v)) {
        let held = powers.mapv(|v| if past(v) { T::zero() } else { v });
        let mut out = correlated(&passes, &held.view())?;
        Zip::from(&mut out)
            .and(&marked(&past, &powers.view())?)
            .for_each(|sum, &over| {
                if over > T::zero() {
                    *sum = T::infinity();
                }
            });
        out
    } else {
        correlated(&passes, &powers.view())?
    };
    let counts = marked(&|v| v.is_finite(), x)?;
    Zip::from(&mut out).and(&counts).for_each(|sum, &count| {
        // a window of no samples sums to zero as well
        *sum = *sum / if count == T::zero() { T::one() } else { count };
    });
    Some(out)
}

/// The largest magnitude in the window of each sample. A reflected sample
/// is one its window holds already, so a window is cut at the ends.
fn extremes<T: Sample>(
    magnitudes: &ArrayViewD<'_, T>,
    axis: usize,
    window: usize,
) -> Option<ArrayD<T>> {
    let n = *magnitudes.shape().get(axis)?;
    let windows = Windows {
        op: Reduction::Max,
        size: window,
        step: 1,
        before: window / 2,
        first: window / 2,
        valid: (n + 1).checked_sub(window)?,
        total: n,
        partial: true,
        across: false,
    };
    Some(windows::reduce(magnitudes, axis, &windows)?.mapv(T::narrow))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn each_sample_is_scaled_by_its_window() {
        let x = arr2(&[[1.0, -2.0, 4.0, 0.0, 0.0, 0.0]]).into_dyn();
        let run = |norm| -> Vec<f64> {
            let out = scaled(&x.view(), 1, norm, 3).unwrap();
            out.iter().copied().collect()
        };
        // windows 1 1 2, 1 2 4, 2 4 0, 4 0 0, then zeros, left as they are
        assert_eq!(run(Norm::Max), [0.5, -0.5, 1.0, 0.0, 0.0, 0.0]);
        let means = [4.0 / 3.0, 7.0 / 3.0, 2.0, 4.0 / 3.0, 1.0, 1.0];
        for ((got, x), mean) in run(Norm::L1).iter().zip(&x).zip(means) {
            assert!((got - x / mean).abs() < 1e-15);
        }
        assert!(scaled(&x.view(), 1, Norm::Bit, 3).is_none());
    }

    #[test]
    fn a_square_past_the_float_takes_its_windows_to_zero() {
        let x = arr2(&[[1e20f32, 1.0, 1.0, 1.0]]).into_dyn();
        let out = scaled(&x.view(), 1, Norm::L2, 3).unwrap();
        assert_eq!(out.as_slice(), Some(&[0.0, 0.0, 1.0, 1.0][..]));
    }

    #[test]
    fn a_sample_not_finite_counts_in_no_window() {
        let x = arr2(&[[2.0f32, f32::NAN, 2.0, f32::INFINITY]]).into_dyn();
        let out = scaled(&x.view(), 1, Norm::L2, 3).unwrap();
        assert!((out[[0, 0]] - 1.0).abs() < 1e-6 && (out[[0, 2]] - 1.0).abs() < 1e-6);
        assert!(out[[0, 1]].is_nan() && out[[0, 3]] == f32::INFINITY);
    }
}
