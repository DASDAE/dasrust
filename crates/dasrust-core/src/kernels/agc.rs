//! Samples divided by the norm of a window centred on each
//! (`Patch.normalize` with a window, automatic gain control), as dascore's
//! numpy kernel computes it: each window's mean of the samples' powers
//! summed on its own in scipy's order, so a loud sample leaves nothing
//! behind it, or its largest magnitude. A window running off an end reads
//! the samples reflected there. A sample not finite counts in no window.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Zip};
use std::collections::VecDeque;

use super::correlate::{Correlation, correlated};
use super::edges::Mode;
use super::lanes::{Sample, map_lanes};
use super::ops::Norm;

/// Each sample over the norm of the `window` samples centred on it, along
/// `axis`; None for `Norm::Bit`, which has no window, no samples, or squares
/// past the data's float.
pub fn scaled<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    norm: Norm,
    window: usize,
) -> Option<ArrayD<T>> {
    let filled = x.mapv(|v| if v.is_finite() { v.abs() } else { T::zero() });
    let norms = match norm {
        Norm::Bit => return None,
        Norm::Max => map_lanes(&filled.view(), axis, |lane, out| {
            extremes(lane, out, window)
        }),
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
    let counts = x.mapv(|v| if v.is_finite() { T::one() } else { T::zero() });
    let mut out = correlated(&passes, &powers.view())?;
    let counts = correlated(&passes, &counts.view())?;
    Zip::from(&mut out).and(&counts).for_each(|sum, &count| {
        // a window of no samples sums to zero as well
        *sum = *sum / if count == T::zero() { T::one() } else { count };
    });
    Some(out)
}

/// The largest sample in the window of each, the lane reflected past its
/// ends.
fn extremes<T: Sample>(x: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, window: usize) {
    let (n, before) = (x.len(), (window / 2) as isize);
    let sample = |at: isize| x[Mode::Reflect.source(at, n).expect("a sample reflected")];
    // the samples of the window none after them reaches, the largest first
    let mut held: VecDeque<(isize, T)> = VecDeque::new();
    for at in -before..n as isize + (window as isize - 1 - before) {
        let v = sample(at);
        while held.back().is_some_and(|&(_, h)| h <= v) {
            held.pop_back();
        }
        held.push_back((at, v));
        let centre = at - (window as isize - 1 - before);
        if centre < 0 {
            continue;
        }
        while held.front().is_some_and(|&(k, _)| k < centre - before) {
            held.pop_front();
        }
        out[centre as usize] = held.front().expect("a sample in the window").1;
    }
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
    fn a_sample_not_finite_counts_in_no_window() {
        let x = arr2(&[[2.0f32, f32::NAN, 2.0, f32::INFINITY]]).into_dyn();
        let out = scaled(&x.view(), 1, Norm::L2, 3).unwrap();
        assert!((out[[0, 0]] - 1.0).abs() < 1e-6 && (out[[0, 2]] - 1.0).abs() < 1e-6);
        assert!(out[[0, 1]].is_nan() && out[[0, 3]] == f32::INFINITY);
    }
}
