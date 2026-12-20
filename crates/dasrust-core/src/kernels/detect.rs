//! dascore's detection transforms along one axis: `stalta`, the ratio of
//! two uncentred rolling means (the window reductions' sums, §5 of
//! `docs/design/kernels.md`, so within their bound), and `kurtosis`, the
//! recursive pseudo-kurtosis or the kurtosis of moving windows, each as
//! dascore's numba loops compute it in float64, bit for bit: each lane's
//! recursion run eight lanes side by side, each window's sums from the
//! first sample in turn, eight windows side by side.

use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis, Zip};

use super::lanes::{Sample, all_finite, k_order, laid, lanes_into};
use super::sum::{self, Order};
use super::windows::{self, rolling};

/// Lanes a recursion runs side by side, or windows summed side by side.
const SIDE: usize = 8;

/// `stalta`: the short-term rolling mean over the long-term one, both
/// scaled first where the data's units carry a scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Stalta {
    pub short: usize,
    pub long: usize,
    pub scale: Option<f64>,
}

impl Stalta {
    /// The ratio along `axis`, float64, C-ordered; None where a lane is not
    /// finite, or a long-term mean lies within its own bound of zero: numpy's
    /// mean may be zero there, which it divides by, and warns.
    pub fn ratio<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<f64>> {
        let n = x.shape()[axis];
        let (short, long) = (rolling(n, self.short, 1)?, rolling(n, self.long, 1)?);
        let mut ratio = windows::reduce(x, axis, &short)?;
        let lta = windows::reduce(x, axis, &long)?;
        // the window means' bound (§5): log2 of the length plus three
        // epsilons of the data's float times their largest magnitude
        let top = x.iter().fold(0.0f64, |a, v| a.max(v.wide().abs()));
        let scale = self.scale.unwrap_or(1.0).abs();
        let floor = ((self.long as f64).log2() + 3.0) * T::epsilon().wide() * top * scale;
        let mut near = false;
        Zip::from(&mut ratio).and(&lta).for_each(|s, &l| {
            let (short, long) = self.scaled(*s, l);
            near |= long.abs() <= floor;
            *s = short / long;
        });
        (!near).then_some(ratio)
    }

    /// `ratio` of what it leaves to numpy too, for a caller with none. The
    /// mean of a window holding NaN, or infinities of both signs, is NaN,
    /// and that of one holding infinities of one sign is that infinity, or
    /// NaN where `alone` (pandas, which dascore rolls a lone trace with,
    /// counts an infinity as NaN). A long-term mean of zero divides as
    /// IEEE 754 does. None where a window holds no sample or more than a
    /// lane has, or the samples of one sum past float64.
    pub fn ratio_any<T: Sample>(
        &self,
        x: &ArrayViewD<'_, T>,
        axis: usize,
        alone: bool,
    ) -> Option<ArrayD<f64>> {
        let held = x.mapv(|v| if v.is_finite() { v.wide() } else { 0.0 });
        let n = *x.shape().get(axis)?;
        let mean = |size: usize| {
            let mut means = windows::reduce(&held.view(), axis, &rolling(n, size, 1)?)?;
            if !all_finite(x) {
                lanes_into(x, &mut means, axis, |lane, out| {
                    marked(lane, out, size, alone)
                });
            }
            Some(means)
        };
        let (mut ratio, long) = (mean(self.short)?, mean(self.long)?);
        Zip::from(&mut ratio).and(&long).for_each(|s, &l| {
            let (short, long) = self.scaled(*s, l);
            *s = short / long;
        });
        Some(ratio)
    }

    /// The two means, in the data's units.
    fn scaled(&self, short: f64, long: f64) -> (f64, f64) {
        match self.scale {
            Some(k) => (short * k, long * k),
            None => (short, long),
        }
    }
}

/// The means of windows of `size` ending at each sample, over those that
/// hold a sample not finite.
fn marked<T: Sample>(
    lane: ArrayView1<'_, T>,
    mut means: ArrayViewMut1<'_, f64>,
    size: usize,
    alone: bool,
) {
    // how many samples in the window are NaN, infinity and its opposite
    let mut held = [0usize; 3];
    let kind = |v: T| match v {
        v if v.is_finite() => None,
        v if v.is_nan() || alone => Some(0),
        v => Some(if v > T::zero() { 1 } else { 2 }),
    };
    for at in 0..lane.len() {
        if let Some(k) = kind(lane[at]) {
            held[k] += 1;
        }
        if at >= size
            && let Some(k) = kind(lane[at - size])
        {
            held[k] -= 1;
        }
        if at + 1 >= size {
            match held {
                [0, 0, 0] => {}
                [0, _, 0] => means[at] = f64::INFINITY,
                [0, 0, _] => means[at] = f64::NEG_INFINITY,
                _ => means[at] = f64::NAN,
            }
        }
    }
}

/// `kurtosis` along an axis: the recursive pseudo-kurtosis, its memory
/// `1 - step / (window * step)`, or that of moving windows of `window`
/// samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Kurtosis {
    pub window: usize,
    pub step: f64,
    pub recursive: bool,
}

impl Kurtosis {
    /// Whether it runs on data of `shape`: two axes at most, the window two
    /// samples or more.
    pub fn fits(&self, shape: &[usize], axis: usize) -> bool {
        shape.len() <= 2 && shape[axis] > 0 && self.window >= 2
    }

    /// The kurtosis along `axis`, float64, laid out as dascore's numba
    /// kernel lays it (the axis fastest where the float64 data are
    /// contiguous with it fastest, else slowest); None where a sample is
    /// not finite. `single` data are float32, which dascore copies to
    /// float64 first (contiguous).
    pub fn of<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<f64>> {
        if !self.fits(x.shape(), axis) || x.is_empty() || !all_finite(x) {
            return None;
        }
        let order = k_order(x.strides());
        let contiguous =
            size_of::<T>() == 4 || x.is_standard_layout() || x.t().is_standard_layout();
        let fastest = order.last() == Some(&axis);
        let laid_as: Vec<usize> = match contiguous && fastest {
            true => order,
            false => std::iter::once(axis)
                .chain((0..x.ndim()).filter(|&a| a != axis))
                .collect(),
        };
        let mut out = laid::<f64>(x.shape(), &laid_as);
        let refused = AtomicBool::new(false);
        match self.recursive {
            true => self.recursions(x, axis, &mut out),
            false => lanes_into(x, &mut out, axis, |lane, out| {
                if !self.windowed(lane, out) {
                    refused.store(true, Ordering::Relaxed);
                }
            }),
        }
        (!refused.into_inner()).then_some(out)
    }

    /// The recursions, `SIDE` lanes side by side, each lane's variance as
    /// numpy's `var` sums it.
    fn recursions<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize, out: &mut ArrayD<f64>) {
        let order = Order::along(x, axis);
        let ins: Vec<ArrayView1<'_, T>> = x.lanes(Axis(axis)).into_iter().collect();
        let mut outs: Vec<ArrayViewMut1<'_, f64>> = out.lanes_mut(Axis(axis)).into_iter().collect();
        let c = 1.0 - self.step / (self.window as f64 * self.step);
        let group = |(ins, outs): (&[ArrayView1<'_, T>], &mut [ArrayViewMut1<'_, f64>])| {
            recursion(ins, outs, c, order)
        };
        #[cfg(threaded)]
        if crate::pool::splits(x.len()) {
            use rayon::prelude::*;
            crate::pool::install(|| {
                (ins.par_chunks(SIDE).zip(outs.par_chunks_mut(SIDE))).for_each(group)
            });
            return;
        }
        ins.chunks(SIDE).zip(outs.chunks_mut(SIDE)).for_each(group);
    }

    /// One lane's kurtosis of moving windows into `out`: the windows
    /// centred, clipped at the ends; their sums of the samples' powers from
    /// each window's first sample in turn, `SIDE` windows side by side.
    /// False where a variance's square underflows to zero, which numba's
    /// division refuses with ZeroDivisionError: dascore's kernel then.
    fn windowed<T: Sample>(
        &self,
        lane: ArrayView1<'_, T>,
        mut out: ArrayViewMut1<'_, f64>,
    ) -> bool {
        let n = lane.len();
        let x: Vec<f64> = lane.iter().map(|v| v.wide()).collect();
        // numba's powers of a constant exponent: products, by squaring
        let squares = x.iter().map(|v| v * v).collect();
        let cubes = x.iter().map(|v| v * (v * v)).collect();
        let fourths = x.iter().map(|v| (v * v) * (v * v)).collect();
        let powers: [Vec<f64>; 4] = [x, squares, cubes, fourths];
        let left = self.window / 2;
        let right = self.window - left;
        let span = |i: usize| (i.saturating_sub(left), (i + right).min(n));
        let mut i = 0;
        while i < n {
            let count = SIDE.min(n - i);
            let mut sums = [[0.0f64; SIDE]; 4];
            let spans: Vec<(usize, usize)> = (i..i + count).map(span).collect();
            let longest = spans.iter().map(|(a, b)| b - a).max().unwrap_or(0);
            for (p, values) in powers.iter().enumerate() {
                for t in 0..longest {
                    for (k, &(a, b)) in spans.iter().enumerate() {
                        if a + t < b {
                            sums[p][k] += values[a + t];
                        }
                    }
                }
            }
            for (k, &(a, b)) in spans.iter().enumerate() {
                let count = (b - a) as f64;
                let [m1, m2, m3, m4] = [0, 1, 2, 3].map(|p| sums[p][k] / count);
                let mu2 = m2 - m1 * m1;
                let m1_4 = (m1 * m1) * (m1 * m1);
                let mu4 = m4 - 4.0 * m1 * m3 + 6.0 * (m1 * m1) * m2 - 3.0 * m1_4;
                out[i + k] = match mu2 > 0.0 {
                    true if mu2 * mu2 == 0.0 => return false,
                    true => mu4 / (mu2 * mu2),
                    false => f64::NAN,
                };
            }
            i += count;
        }
        true
    }
}

/// The recursive pseudo-kurtosis of up to `SIDE` lanes side by side, as
/// dascore's numba loop runs it, each operation in its order.
fn recursion<T: Sample>(
    ins: &[ArrayView1<'_, T>],
    outs: &mut [ArrayViewMut1<'_, f64>],
    c: f64,
    order: Order,
) {
    let lanes = ins.len();
    let n = ins[0].len();
    let mut varx = [0.0f64; SIDE];
    for (k, lane) in ins.iter().enumerate() {
        let wide: Vec<f64> = lane.iter().map(|v| v.wide()).collect();
        let wide = ArrayView1::from(&wide[..]);
        let m = sum::lane(wide, order) / n as f64;
        varx[k] = sum::lane_of(wide, order, |x| (x - m) * (x - m)) / n as f64;
    }
    let (mut mean, mut var, mut kurt) = ([0.0f64; SIDE], [0.0f64; SIDE], [0.0f64; SIDE]);
    let one = 1.0 - c;
    for i in 0..n {
        for k in 0..lanes {
            let xi = ins[k][i].wide();
            mean[k] = c * mean[k] + one * xi;
            let d = xi - mean[k];
            var[k] = c * var[k] + one * (d * d);
            let norm = match var[k] > varx[k] {
                true => var[k] * var[k],
                false => varx[k] * varx[k],
            };
            kurt[k] = match norm > 0.0 {
                true => c * kurt[k] + one * ((d * d) * (d * d)) / norm,
                false => f64::NAN,
            };
            outs[k][i] = kurt[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn samples_not_finite_reach_their_windows() {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        let x = arr2(&[[1.0, 3.0, inf, 4.0, nan, 6.0, 2.0]]).into_dyn();
        let op = Stalta {
            short: 1,
            long: 2,
            scale: None,
        };
        let shown = |alone| {
            format!(
                "{:?}",
                op.ratio_any(&x.view(), 1, alone).unwrap().as_slice()
            )
        };
        let expected = [nan, 1.5, nan, 0.0, nan, nan, 0.5];
        assert_eq!(shown(false), format!("{:?}", Some(&expected[..])));
        // pandas reads an infinity as NaN
        let expected = [nan, 1.5, nan, nan, nan, nan, 0.5];
        assert_eq!(shown(true), format!("{:?}", Some(&expected[..])));
        let none = Stalta { long: 8, ..op };
        assert!(none.ratio_any(&x.view(), 1, false).is_none());
    }
}
