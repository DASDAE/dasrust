//! Derivatives and integrals along an axis of evenly sampled data, as
//! numpy computes dascore's: `gradient` with second-order ends
//! (`Patch.differentiate`), the trapezoids summed in turn or all together
//! (`Patch.integrate`), and the difference of samples a gauge apart
//! (`Patch.velocity_to_strain_rate_edgeless`). Each operation is numpy's, in
//! its order and precision, so the results are numpy's bit for bit.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, Slice, Zip};

use super::dense::Dense;
use super::lanes::{Sample, dense_of, k_order, laid};
use super::ops::Reduction;

/// A coordinate's step as dascore hands it to numpy: a float64 scalar
/// (`wide`), with which numpy computes float32 data in float64, or a Python
/// float, which numpy first rounds to the data's float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spacing {
    pub dx: f64,
    pub wide: bool,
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

/// numpy's indefinite integral of a lane: zero, then the running sum of the
/// trapezoids between neighbours (`cumsum`), in the float the trapezoids
/// are made in.
pub fn cumulative<T: Sample>(x: ArrayView1<'_, T>, out: ArrayViewMut1<'_, T>, spacing: Spacing) {
    match spacing.wide {
        true => running::<T, f64>(x, out, spacing.dx),
        false => running::<T, T>(x, out, spacing.dx),
    }
}

fn running<T: Sample, C: Sample>(y: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, d: f64) {
    let half = C::narrow(d / 2.0);
    out[0] = T::zero();
    let mut held: Option<C> = None;
    for k in 1..y.len() {
        let area = up::<T, C>(y[k] + y[k - 1]) * half;
        let sum = held.map_or(area, |h| h + area);
        out[k] = down(sum);
        held = Some(sum);
    }
}

/// numpy's definite integral along `axis` (`trapezoid`): the trapezoids
/// laid out as the data are, summed in numpy's order, the axis kept at
/// length one; in float64 where a float64 step widens float32 data. None
/// where a sum overflows, which numpy warns of.
pub fn definite<T: Sample>(x: &ArrayViewD<'_, T>, axis: usize, spacing: Spacing) -> Option<Dense> {
    match spacing.wide {
        true => definite_in::<T, f64>(x, axis, spacing.dx).map(dense_of),
        false => definite_in::<T, T>(x, axis, spacing.dx).map(dense_of),
    }
}

fn definite_in<T: Sample, C: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    d: f64,
) -> Option<ArrayD<C>> {
    let later = x.slice_axis(Axis(axis), Slice::from(1..));
    let earlier = x.slice_axis(Axis(axis), Slice::from(..-1));
    if later.is_empty() {
        // no trapezoids: numpy's sum of none, zero
        let mut shape = x.shape().to_vec();
        shape[axis] = 1;
        return Some(laid(&shape, &k_order(x.strides())));
    }
    let mut areas: ArrayD<C> = laid(later.shape(), &k_order(x.strides()));
    let (d, two) = (C::narrow(d), C::narrow(2.0));
    Zip::from(&mut areas)
        .and(&later)
        .and(&earlier)
        .for_each(|a, &b, &e| *a = d * up::<T, C>(b + e) / two);
    let mut out = super::ops::reduced(Reduction::Sum, &areas.view(), axis)?;
    out.insert_axis_inplace(Axis(axis));
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// The difference of samples `lag` apart along `axis` over the gauge
/// length (`(x[lag:] - x[:-lag]) / gauge`, dascore's edgeless strain rate),
/// into `out`, of `x`'s shape with `lag` fewer samples along `axis`, which
/// the engine hands it: the difference in the data's float `T`, divided in
/// `U`, float64 where the gauge is numpy's float64, as numpy promotes;
/// false where a result is not finite (a sample was not, or the difference
/// overflowed), which numpy warns of.
pub fn staggered<T: Sample, U: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    lag: usize,
    gauge: f64,
    out: ArrayViewMutD<'_, U>,
) -> bool {
    let n = x.len_of(Axis(axis));
    let ahead = x.slice_axis(Axis(axis), Slice::from(lag..));
    let behind = x.slice_axis(Axis(axis), Slice::from(..n - lag));
    let gauge = U::narrow(gauge);
    let large = crate::pool::splits(out.len());
    let zip = Zip::from(out).and(&ahead).and(&behind);
    let each = |finite: bool, o: &mut U, &a: &T, &b: &T| {
        *o = up::<T, U>(a - b) / gauge;
        finite & o.is_finite()
    };
    #[cfg(not(target_family = "wasm"))]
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
        let spacing = Spacing {
            dx: 2.0,
            wide: false,
        };
        cumulative(x.view(), out.view_mut(), spacing);
        assert_eq!(out.to_vec(), [0.0, 4.0, 12.0]);
        let whole = definite(&x.view().into_dyn(), 0, spacing).unwrap();
        assert_eq!(whole.shape, [1]);
        assert_eq!(whole.values::<f64>(), Some(&[12.0][..]));
    }

    #[test]
    fn a_staggered_difference_is_numpys() {
        // (x[2:] - x[:-2]) / 0.5 along either axis, in float64 for a wide gauge
        let x = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j * j) as f32).into_dyn();
        for axis in 0..2 {
            let mut shape = x.shape().to_vec();
            shape[axis] -= 2;
            let mut out = ArrayD::<f64>::zeros(shape);
            assert!(staggered(&x.view(), axis, 2, 0.5, out.view_mut()));
            let n = x.len_of(Axis(axis));
            let a = x.slice_axis(Axis(axis), Slice::from(2..));
            let b = x.slice_axis(Axis(axis), Slice::from(..n - 2));
            let expected = (&a - &b).mapv(|v| f64::from(v) / 0.5);
            assert_eq!(out, expected);
        }
        let mut out = ArrayD::<f32>::zeros(vec![4, 4]);
        let infinite = x.mapv(|v| if v == 4.0 { f32::INFINITY } else { v });
        assert!(!staggered(&infinite.view(), 1, 1, 0.5, out.view_mut()));
    }
}
