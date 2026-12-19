//! Derivatives and integrals along an axis, as numpy computes dascore's:
//! `gradient` with second-order ends (`Patch.differentiate`), over samples
//! evenly spaced or at labels of their own, the trapezoids summed in turn
//! or all together (`Patch.integrate`), and the difference of samples a
//! gauge apart
//! (`Patch.velocity_to_strain_rate_edgeless`). Each operation is numpy's, in
//! its order and precision, so the results are numpy's bit for bit; dascore
//! integrates float32 data in float64 and divides their differences by a
//! float64 gauge, then casts the result back.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, Slice, Zip};

use super::lanes::{Sample, k_order, laid, lanes_into, like, map_lanes, reduce_lanes};
use super::sum::{self, Order};

/// A coordinate's step as dascore hands it to numpy: a float64 scalar
/// (`wide`), with which numpy computes float32 data in float64, or a Python
/// float, which numpy first rounds to the data's float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spacing {
    pub dx: f64,
    pub wide: bool,
}

/// What lies between a lane's samples: one step, or each its own, the
/// first between the first two.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gaps<'a> {
    Even(f64),
    Each(&'a [f64]),
}

impl Gaps<'_> {
    /// The gap before sample `k`.
    fn before(self, k: usize) -> f64 {
        match self {
            Gaps::Even(dx) => dx,
            Gaps::Each(gaps) => gaps[k - 1],
        }
    }
}

/// A sample of the data's float `T` in the float `C` numpy computes in.
#[inline(always)]
pub(super) fn up<T: Sample, C: Sample>(v: T) -> C {
    C::narrow(v.wide())
}

/// A value numpy computed in `C`, stored in the data's float `T`.
#[inline(always)]
pub(super) fn down<C: Sample, T: Sample>(v: C) -> T {
    T::narrow(v.wide())
}

/// numpy's derivative of each `step`-th sample of a lane in turn
/// (`gradient` with `edge_order=2`, the step `step` times the spacing);
/// every such run is three samples long at least.
pub fn derivative<T: Sample>(
    x: ArrayView1<'_, T>,
    mut out: ArrayViewMut1<'_, T>,
    spacing: Spacing,
    step: usize,
) {
    let d = spacing.dx * step as f64;
    for r in 0..step {
        let run = Slice::new(r as isize, None, step as isize);
        let (y, o) = (x.slice_axis(Axis(0), run), out.slice_axis_mut(Axis(0), run));
        match spacing.wide {
            true => gradient::<T, f64>(y, o, d),
            false => gradient::<T, T>(y, o, d),
        }
    }
}

/// `gradient` of a lane of three samples or more in the float `C`: central
/// differences inside, second-order one-sided differences at the ends.
fn gradient<T: Sample, C: Sample>(y: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, d: f64) {
    let m = y.len();
    let twice = C::narrow(2.0 * d);
    for k in 1..m - 1 {
        out[k] = down(up::<T, C>(y[k + 1] - y[k - 1]) / twice);
    }
    let ends = |a: f64, b: f64, c: f64, at: usize| -> T {
        let [a, b, c] = [a / d, b / d, c / d].map(C::narrow);
        down(a * up(y[at]) + b * up(y[at + 1]) + c * up(y[at + 2]))
    };
    out[0] = ends(-1.5, 2.0, -0.5, 0);
    out[m - 1] = ends(0.5, -2.0, 1.5, m - 3);
}

/// `gradient` of samples at labels of their own, `edge_order=2`, computed in
/// float64: the slope at each of the parabola through it and its neighbours.
/// A lane is three samples long at least; `gaps` are the differences of its
/// labels, which numpy reads as even where they are all one.
pub fn gradient_over<T: Sample>(y: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, gaps: &[f64]) {
    if gaps.iter().all(|gap| *gap == gaps[0]) {
        return gradient::<T, f64>(y, out, gaps[0]);
    }
    let m = y.len();
    let at = |first: usize, [a, b, c]: [f64; 3]| -> T {
        let [x, y, z] = [y[first], y[first + 1], y[first + 2]].map(T::wide);
        T::narrow(a * x + b * y + c * z)
    };
    for k in 1..m - 1 {
        let (d, e) = (gaps[k - 1], gaps[k]);
        let weights = [-e / (d * (d + e)), (e - d) / (d * e), d / (e * (d + e))];
        out[k] = at(k - 1, weights);
    }
    let (d, e) = (gaps[0], gaps[1]);
    let (near, middle, far) = (
        -(2.0 * d + e) / (d * (d + e)),
        (d + e) / (d * e),
        -d / (e * (d + e)),
    );
    out[0] = at(0, [near, middle, far]);
    let (d, e) = (gaps[m - 3], gaps[m - 2]);
    let (far, middle, near) = (
        e / (d * (d + e)),
        -(e + d) / (d * e),
        (2.0 * e + d) / (e * (d + e)),
    );
    out[m - 1] = at(m - 3, [far, middle, near]);
}

/// numpy's indefinite integral of a lane: zero, then the running sum of the
/// trapezoids between neighbours (`cumsum`), in float64 of the samples
/// widened, each sum stored in the data's float. Where samples may be
/// missing (`skip`), a trapezoid which is NaN adds nothing and a NaN sample
/// stays one.
pub fn cumulative<T: Sample>(
    y: ArrayView1<'_, T>,
    mut out: ArrayViewMut1<'_, T>,
    gaps: Gaps<'_>,
    skip: bool,
) {
    let kept = |y: T, sum: f64| match skip && y.is_nan() {
        true => y,
        false => T::narrow(sum),
    };
    out[0] = kept(y[0], 0.0);
    let mut held: Option<f64> = None;
    for k in 1..y.len() {
        let mut area = (y[k].wide() + y[k - 1].wide()) * (gaps.before(k) / 2.0);
        if skip && area.is_nan() {
            area = 0.0;
        }
        let sum = held.map_or(area, |h| h + area);
        out[k] = kept(y[k], sum);
        held = Some(sum);
    }
}

/// Each lane's derivative along `axis` at labels of its own (`gradient_over`),
/// of each `step`-th sample in turn.
pub fn derivative_over<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    labels: &[f64],
    step: usize,
) -> ArrayD<T> {
    let gaps: Vec<Vec<f64>> = (0..step)
        .map(|r| {
            let run: Vec<f64> = labels.iter().skip(r).step_by(step).copied().collect();
            run.windows(2).map(|w| w[1] - w[0]).collect()
        })
        .collect();
    map_lanes(x, axis, |lane, mut out| {
        for (r, gaps) in gaps.iter().enumerate() {
            let run = Slice::new(r as isize, None, step as isize);
            let lane = lane.slice_axis(Axis(0), run);
            gradient_over(lane, out.slice_axis_mut(Axis(0), run), gaps);
        }
    })
}

/// Each lane's indefinite integral along `axis` (`cumulative`).
pub fn indefinite<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    gaps: Gaps<'_>,
    skip: bool,
) -> ArrayD<T> {
    if x.is_empty() {
        return like(x);
    }
    map_lanes(x, axis, |lane, out| cumulative(lane, out, gaps, skip))
}

/// numpy's definite integral along `axis` (`trapezoid`): the trapezoids of
/// the samples widened to float64, laid out as the data are, summed in
/// numpy's order, the axis kept at length one, stored in the data's float.
/// Where samples may be missing (`skip`), a trapezoid which is NaN adds
/// nothing, and each is multiplied out in dascore's order, not numpy's
/// (`_get_trapezoids`).
pub fn definite<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    gaps: Gaps<'_>,
    skip: bool,
) -> ArrayD<T> {
    let mut shape = x.shape().to_vec();
    if shape[axis] < 2 || x.is_empty() {
        // no trapezoids: numpy's sum of none, zero
        shape[axis] = 1;
        return laid::<T>(&shape, &k_order(x.strides()));
    }
    shape[axis] -= 1;
    let area = |d: f64, e: T, b: T| match skip {
        false => d * (b.wide() + e.wide()) / 2.0,
        true => Some((b.wide() + e.wide()) * (d / 2.0))
            .filter(|area| !area.is_nan())
            .unwrap_or(0.0),
    };
    let mut areas: ArrayD<f64> = laid(&shape, &k_order(x.strides()));
    lanes_into(x, &mut areas, axis, |lane, out| {
        let earlier = lane.slice_axis(Axis(0), Slice::from(..-1));
        let later = lane.slice_axis(Axis(0), Slice::from(1..));
        let zip = Zip::from(out).and(&earlier).and(&later);
        match gaps {
            Gaps::Even(d) => zip.for_each(|a, &e, &b| *a = area(d, e, b)),
            Gaps::Each(gaps) => {
                let gaps = ArrayView1::from(gaps);
                zip.and(&gaps).for_each(|a, &e, &b, &d| *a = area(d, e, b));
            }
        }
    });
    let order = Order::along(&areas.view(), axis);
    let mut out = reduce_lanes(&areas.view(), axis, |lane| sum::lane(lane, order));
    out.insert_axis_inplace(Axis(axis));
    out.mapv(T::narrow)
}

/// The difference of samples `lag` apart along `axis` over the gauge
/// length (`(x[lag:] - x[:-lag]) / gauge`, dascore's edgeless strain rate),
/// into `out`, of `x`'s shape with `lag` fewer samples along `axis`, which
/// the engine hands it: the difference in the data's float `T`, divided in
/// float64, stored in `T`; false where a result is not finite (a sample was
/// not, the difference overflowed, or its cast back did), which numpy warns
/// of.
pub fn staggered<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    lag: usize,
    gauge: f64,
    out: ArrayViewMutD<'_, T>,
) -> bool {
    let n = x.len_of(Axis(axis));
    let ahead = x.slice_axis(Axis(axis), Slice::from(lag..));
    let behind = x.slice_axis(Axis(axis), Slice::from(..n - lag));
    let large = crate::pool::splits(out.len());
    let zip = Zip::from(out).and(&ahead).and(&behind);
    let each = |finite: bool, o: &mut T, &a: &T, &b: &T| {
        *o = T::narrow((a - b).wide() / gauge);
        finite & o.is_finite()
    };
    #[cfg(threaded)]
    if large {
        return crate::pool::install(|| zip.par_fold(|| true, each, |a, b| a & b));
    }
    let _ = large;
    zip.fold(true, each)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, arr1};

    fn derived(values: &[f64], dx: f64, step: usize) -> Vec<f64> {
        let x = arr1(values);
        let mut out = Array1::zeros(values.len());
        let spacing = Spacing { dx, wide: false };
        derivative(x.view(), out.view_mut(), spacing, step);
        out.to_vec()
    }

    #[test]
    fn a_square_is_differentiated_exactly() {
        // second-order differences are exact for a quadratic, ends included
        let x: Vec<f64> = (0..6).map(|i| f64::from(i * i)).collect();
        assert_eq!(derived(&x, 1.0, 1), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
        // every second sample: each run is x(2k + r) with a step of two
        assert_eq!(derived(&x, 1.0, 2), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
    }

    #[test]
    fn an_integral_runs_from_zero() {
        let x = arr1(&[1.0f64, 3.0, 5.0]);
        let mut out = Array1::zeros(3);
        cumulative(x.view(), out.view_mut(), Gaps::Even(2.0), false);
        assert_eq!(out.to_vec(), [0.0, 4.0, 12.0]);
        let whole = definite(&x.view().into_dyn(), 0, Gaps::Even(2.0), false);
        assert_eq!(whole, arr1(&[12.0]).into_dyn());
        let gaps = Gaps::Each(&[2.0, 4.0]);
        cumulative(x.view(), out.view_mut(), gaps, false);
        assert_eq!(out.to_vec(), [0.0, 4.0, 20.0]);
        let whole = definite(&x.view().into_dyn(), 0, gaps, false);
        assert_eq!(whole, arr1(&[20.0]).into_dyn());
    }

    #[test]
    fn a_missing_sample_adds_nothing_to_an_integral() {
        let x = arr1(&[1.0, f64::NAN, 3.0, 5.0]);
        let mut out = Array1::zeros(4);
        cumulative(x.view(), out.view_mut(), Gaps::Even(1.0), true);
        assert!(out[1].is_nan() && out[0] == 0.0 && out[2] == 0.0 && out[3] == 4.0);
        let whole = definite(&x.view().into_dyn(), 0, Gaps::Even(1.0), true);
        assert_eq!(whole, arr1(&[4.0]).into_dyn());
    }

    #[test]
    fn a_square_on_uneven_labels_is_differentiated_exactly() {
        let labels = [0.0, 1.0, 3.0, 4.0, 8.0, 9.0];
        let x = arr1(&labels.map(|t: f64| t * t)).into_dyn();
        let close = |out: ArrayD<f64>| {
            let mut apart = out.iter().zip(&labels).map(|(o, t)| (o - 2.0 * t).abs());
            assert!(out.len() == 6 && apart.all(|by| by < 1e-12), "{out}");
        };
        close(derivative_over(&x.view(), 0, &labels, 1));
        close(derivative_over(&x.view(), 0, &labels, 2));
        // labels an even step apart give what that step gives
        let even = derivative_over(&x.view(), 0, &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0], 1);
        assert_eq!(even.iter().copied().collect::<Vec<_>>(), {
            let x: Vec<f64> = x.iter().copied().collect();
            derived(&x, 2.0, 1)
        });
    }

    #[test]
    fn a_staggered_difference_is_numpys() {
        // (x[2:] - x[:-2]) / 0.3 along either axis, divided in float64
        let x = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j * j) as f32).into_dyn();
        for axis in 0..2 {
            let mut shape = x.shape().to_vec();
            shape[axis] -= 2;
            let mut out = ArrayD::<f32>::zeros(shape);
            assert!(staggered(&x.view(), axis, 2, 0.3, out.view_mut()));
            let n = x.len_of(Axis(axis));
            let a = x.slice_axis(Axis(axis), Slice::from(2..));
            let b = x.slice_axis(Axis(axis), Slice::from(..n - 2));
            let expected = (&a - &b).mapv(|v| (f64::from(v) / 0.3) as f32);
            assert_eq!(out, expected);
        }
        let mut out = ArrayD::<f32>::zeros(vec![4, 4]);
        let infinite = x.mapv(|v| if v == 4.0 { f32::INFINITY } else { v });
        assert!(!staggered(&infinite.view(), 1, 1, 0.5, out.view_mut()));
    }
}
