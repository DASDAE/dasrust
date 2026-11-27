//! Operations along an axis strided in memory (distance, of a patch laid
//! out distance by time) run a row at a time: each row of the output is
//! made from the rows of the input it needs, read in memory's order, as
//! numpy's whole-array slices read them. A lane at a time would read one
//! sample per row. Each sample is computed as the lane kernels compute it,
//! so the results are theirs, and numpy's, bit for bit.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use ndarray::{ArrayViewD, ArrayViewMutD, Axis, Zip};

use super::calculus::{Spacing, down, up};
use super::lanes::Sample;
use super::ops::Along;
use super::samples::Ramps;

/// `op` along `axis` of `x`, a row at a time, into `out`, of `x`'s shape,
/// which the engine hands it; false for an op that runs a lane at a time
/// only, or for lags whose quotients are not all finite.
pub fn along<T: Sample>(
    op: &Along,
    x: &ArrayViewD<'_, T>,
    axis: usize,
    mut out: ArrayViewMutD<'_, T>,
) -> bool {
    let n = x.len_of(Axis(axis));
    let row = |k: usize| x.index_axis(Axis(axis), k);
    let out = &mut out;
    match op {
        Along::Differentiate { spacing, step } => {
            each_row(out, axis, |k, o| derivative(&row, n, k, o, *spacing, *step));
        }
        Along::Taper(ramps) => each_row(out, axis, |k, o| tapered(&row, n, k, o, ramps)),
        Along::Roll(shift) => {
            let s = shift.rem_euclid(n as i64) as usize;
            each_row(out, axis, |k, mut o| o.assign(&row((k + n - s) % n)));
        }
        Along::Lagged(step) => {
            let (s, d) = (n / 2, T::narrow(*step));
            // each row's quotients checked as they are made, so a sample
            // not finite (in the data, or an overflow numpy warns of) is
            // numpy's with no pass over the array before or after
            let finite = AtomicBool::new(true);
            each_row(out, axis, |k, mut o| {
                let x = row((k + n - s) % n);
                let ok = match (o.as_slice_mut(), x.as_slice()) {
                    (Some(o), Some(x)) => (o.iter_mut().zip(x)).fold(true, |ok, (o, &v)| {
                        *o = v / d;
                        ok & o.is_finite()
                    }),
                    _ => {
                        Zip::from(&mut o).and(&x).for_each(|o, &v| *o = v / d);
                        o.iter().all(|v| v.is_finite())
                    }
                };
                if !ok {
                    finite.store(false, Relaxed);
                }
            });
            return finite.into_inner();
        }
        _ => return false,
    }
    true
}

/// `f(k, row)` for each row `k` of `out` along `axis`; on the engine's
/// pool once the array is large.
fn each_row<T: Sample>(
    out: &mut ArrayViewMutD<'_, T>,
    axis: usize,
    f: impl Fn(usize, ArrayViewMutD<'_, T>) + Sync + Send,
) {
    let large = crate::pool::splits(out.len());
    let zip = Zip::indexed(out.axis_iter_mut(Axis(axis)));
    #[cfg(not(target_family = "wasm"))]
    if large {
        crate::pool::install(|| zip.par_for_each(&f));
        return;
    }
    let _ = large;
    zip.for_each(f);
}

/// Row `k` of numpy's `gradient` (second-order ends) of every `step`-th
/// row in turn, its run's step `step` times the spacing; each run is three
/// rows long at least.
fn derivative<'a, T: Sample>(
    row: &impl Fn(usize) -> ArrayViewD<'a, T>,
    n: usize,
    k: usize,
    out: ArrayViewMutD<'_, T>,
    spacing: Spacing,
    step: usize,
) {
    let d = spacing.dx * step as f64;
    match spacing.wide {
        true => gradient_row::<T, f64>(row, n, k, out, d, step),
        false => gradient_row::<T, T>(row, n, k, out, d, step),
    }
}

fn gradient_row<'a, T: Sample, C: Sample>(
    row: &impl Fn(usize) -> ArrayViewD<'a, T>,
    n: usize,
    k: usize,
    out: ArrayViewMutD<'_, T>,
    d: f64,
    step: usize,
) {
    // the run row k is in, its place there and its length
    let (j, m) = (k / step, (n - k % step).div_ceil(step));
    let ends = |coefficients: [f64; 3], first: usize, out: ArrayViewMutD<'_, T>| {
        let [a, b, c] = coefficients.map(|v| C::narrow(v / d));
        let (r0, r1, r2) = (row(first), row(first + step), row(first + 2 * step));
        Zip::from(out)
            .and(&r0)
            .and(&r1)
            .and(&r2)
            .for_each(|o, &x0, &x1, &x2| {
                *o = down(a * up(x0) + b * up(x1) + c * up(x2));
            });
    };
    if j == 0 {
        ends([-1.5, 2.0, -0.5], k, out);
    } else if j == m - 1 {
        ends([0.5, -2.0, 1.5], k - 2 * step, out);
    } else {
        let twice = C::narrow(2.0 * d);
        let (later, earlier) = (row(k + step), row(k - step));
        Zip::from(out)
            .and(&later)
            .and(&earlier)
            .for_each(|o, &a, &b| *o = down(up::<T, C>(a - b) / twice));
    }
}

/// Row `k` of a taper: scaled by its ramp in float64, rounded to the
/// data's float, where it is one of the ends; as it is between them.
fn tapered<'a, T: Sample>(
    row: &impl Fn(usize) -> ArrayViewD<'a, T>,
    n: usize,
    k: usize,
    mut out: ArrayViewMutD<'_, T>,
    ramps: &Ramps,
) {
    let tail = n - ramps.tail.len();
    let r = match k {
        k if k < ramps.head.len() => ramps.head[k],
        k if k >= tail => ramps.tail[k - tail],
        _ => return out.assign(&row(k)),
    };
    Zip::from(out)
        .and(&row(k))
        .for_each(|o, &x| *o = T::narrow(x.wide() * r));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::lanes::map_lanes;
    use ndarray::{Array2, ArrayD, ShapeBuilder};

    /// The op a lane at a time, as the lane kernels run it.
    fn by_lanes(op: &Along, x: &ArrayViewD<'_, f32>, axis: usize) -> ArrayD<f32> {
        map_lanes(x, axis, |lane, out| match op {
            Along::Differentiate { spacing, step } => {
                super::super::calculus::derivative(lane, out, *spacing, *step)
            }
            Along::Taper(ramps) => super::super::samples::tapered(lane, out, ramps),
            Along::Roll(shift) => super::super::samples::rolled(lane, out, *shift),
            _ => unreachable!(),
        })
    }

    #[test]
    fn rows_are_the_lanes_bit_for_bit() {
        let values: Vec<f32> = (0..7 * 5)
            .map(|i| ((i * 37 % 11) as f32).sin() * 3.0)
            .collect();
        let c = Array2::from_shape_vec((7, 5), values.clone())
            .unwrap()
            .into_dyn();
        let f = Array2::from_shape_vec((7, 5).f(), values)
            .unwrap()
            .into_dyn();
        let ops = [
            Along::Differentiate {
                spacing: Spacing {
                    dx: 0.3,
                    wide: false,
                },
                step: 1,
            },
            Along::Differentiate {
                spacing: Spacing {
                    dx: 0.3,
                    wide: true,
                },
                step: 2,
            },
            Along::Taper(Ramps {
                head: vec![0.1, 0.7],
                tail: vec![0.4],
            }),
            Along::Roll(-9),
        ];
        for x in [c.view(), f.view(), c.view().reversed_axes()] {
            for axis in 0..2 {
                for op in &ops {
                    if x.len_of(Axis(axis)) < 6
                        && matches!(op, Along::Differentiate { step: 2, .. })
                    {
                        continue;
                    }
                    let mut rows = crate::kernels::lanes::like(&x);
                    assert!(along(op, &x, axis, rows.view_mut()));
                    let lanes = by_lanes(op, &x, axis);
                    let bits = |a: &ArrayD<f32>| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&rows), bits(&lanes), "{op:?} along {axis}");
                    assert_eq!(rows.strides(), lanes.strides());
                }
            }
        }
    }
}
