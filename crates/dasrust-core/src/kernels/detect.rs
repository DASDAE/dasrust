//! dascore's detection transforms along one axis: `stalta`, the ratio of
//! two uncentred rolling means (the window reductions' sums, §5 of
//! `docs/design/kernels.md`, so within their bound), and `kurtosis`, the
//! recursive pseudo-kurtosis or the kurtosis of moving windows, each as
//! dascore's numba loops compute it in float64, bit for bit: each lane's
//! recursion run eight lanes side by side, each window's sums from the
//! first sample in turn, eight windows side by side.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis};

use super::lanes::{Sample, all_finite, k_order, laid, lanes_into, slices_into};
use super::sum::{self, Order};
use super::windows::{self, MADE, Sums, rolling};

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
    /// The ratio along `axis`, its means in float64; None where a lane is
    /// not finite, a window's sum could pass the data's float, or a
    /// long-term mean lies within its own bound of zero: numpy's mean may be
    /// zero there, which it divides by, and warns.
    pub fn ratio<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<T>> {
        let (ratio, seen) = self.ratios(x, axis, false)?;
        // the window means' bound (§5): log2 of the length plus three
        // epsilons of the data's float times their largest magnitude
        let scale = self.scale.unwrap_or(1.0).abs();
        let floor = ((self.long as f64).log2() + 3.0) * T::epsilon().wide() * seen.largest * scale;
        let summed = seen.largest * self.longest() as f64 <= T::max_value().wide();
        (seen.finite && summed && seen.least > floor).then_some(ratio)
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
    ) -> Option<ArrayD<T>> {
        let (ratio, seen) = self.ratios(x, axis, alone)?;
        (seen.largest * self.longest() as f64 <= f64::MAX).then_some(ratio)
    }

    /// The ratio of the means of the squares of a lane's samples into
    /// `out`, as long as it; NaN until both windows are full, and where one
    /// holds a sample not finite or more than float64 holds. False where a
    /// window holds no sample or more than the lane has.
    pub fn of_squares<T: Sample>(&self, lane: &[T], out: &mut [T]) -> bool {
        self.of_squares_apart(lane, lane, out)
    }

    /// `of_squares` with the short windows over one lane and the long ones
    /// over another; both are as long as `out`. Of two parts of a lane the
    /// windows end apart: with `&x[gap..]`, `&x[..x.len() - gap]` and
    /// `&mut out[gap..]` each sample of `out` has the short window that ends
    /// at it and the long one that ends `gap` samples before, as in the
    /// delayed STA/LTA.
    pub fn of_squares_apart<T: Sample>(&self, short: &[T], long: &[T], out: &mut [T]) -> bool {
        assert_eq!(short.len(), out.len());
        assert_eq!(long.len(), out.len());
        if self.short.min(self.long) == 0 || self.longest() > out.len() {
            return false;
        }
        let mut short = Sums::<T, true>::new(short, self.short);
        let mut long = Sums::<T, true>::new(long, self.long);
        // of the sums, so one division a sample
        let sizes = self.long as f64 / self.short as f64;
        for (k, out) in out.chunks_mut(MADE).enumerate() {
            if k > 0 {
                short.advance();
                long.advance();
            }
            for ((o, short), long) in out.iter_mut().zip(short.made()).zip(long.made()) {
                let held = short.is_finite() & long.is_finite();
                let ratio = *short / *long * sizes;
                *o = T::narrow(if held { ratio } else { f64::NAN });
            }
        }
        out[..self.longest() - 1].fill(T::nan());
        true
    }

    fn longest(&self) -> usize {
        self.short.max(self.long)
    }

    /// The ratio of every lane, laid out as a rolling mean of the longest
    /// windows, and what was seen on the way; None where a window fits no
    /// lane.
    fn ratios<T: Sample>(
        &self,
        x: &ArrayViewD<'_, T>,
        axis: usize,
        alone: bool,
    ) -> Option<(ArrayD<T>, Seen)> {
        let n = *x.shape().get(axis)?;
        rolling(n, self.short.min(self.long), 1)?;
        // dascore divides one mean by the other: C-ordered where either is
        let mut out = windows::made(x, axis, &rolling(n, self.longest(), 1)?);
        let seen = Mutex::new(Seen {
            finite: true,
            largest: 0.0,
            least: f64::INFINITY,
        });
        let buffers = || ();
        slices_into(x, &mut out, axis, buffers, |(), lane, out| {
            let lane = self.lane(lane, out, alone);
            let mut seen = seen.lock().expect("no lane panics");
            *seen = Seen {
                finite: seen.finite && lane.finite,
                largest: seen.largest.max(lane.largest),
                least: seen.least.min(lane.least),
            };
        });
        Some((out, seen.into_inner().expect("no lane panics")))
    }

    /// One lane's ratio into `out`.
    fn lane<T: Sample>(&self, lane: &[T], out: &mut [T], alone: bool) -> Seen {
        let finite = lane.iter().fold(true, |all, v| all & v.is_finite());
        let zeroed = |v: &T| if v.is_finite() { *v } else { T::zero() };
        let held: Option<Vec<T>> = (!finite).then(|| lane.iter().map(zeroed).collect());
        let values = held.as_deref().unwrap_or(lane);
        let of = |size| Means {
            size,
            scale: self.scale.unwrap_or(1.0),
            sums: Sums::new(values, size),
            marks: (!finite).then(|| Marks::new(lane, size, alone)),
        };
        let (mut short, mut long) = (of(self.short), of(self.long));
        let mut least = f64::INFINITY;
        // samples to the first whose windows are full
        let mut empty = self.longest() - 1;
        for (k, out) in out.chunks_mut(MADE).enumerate() {
            let (short, long) = (short.after(k * MADE), long.after(k * MADE));
            for ((o, short), long) in out.iter_mut().zip(short).zip(long) {
                *o = T::narrow(short / long);
            }
            let unfilled = empty.min(out.len());
            out[..unfilled].fill(T::nan());
            empty -= unfilled;
            let full = &long[unfilled..out.len()];
            least = full.iter().fold(least, |least, v| least.min(v.abs()));
        }
        Seen {
            finite,
            largest: long.sums.largest,
            least,
        }
    }
}

/// What a lane's ratio, or every lane's, showed: whether its samples are
/// finite, the largest magnitude of those that are, and the least of its
/// long-term means.
struct Seen {
    finite: bool,
    largest: f64,
    least: f64,
}

/// The means of a lane's windows of `size` samples, times `scale`.
struct Means<'a, T> {
    size: usize,
    scale: f64,
    sums: Sums<'a, T, false>,
    marks: Option<Marks<'a, T>>,
}

impl<T: Sample> Means<'_, T> {
    /// Those of the windows ending at sample `from` and after it, `MADE` at
    /// a time.
    fn after(&mut self, from: usize) -> &[f64; MADE] {
        if from > 0 {
            self.sums.advance();
        }
        let means = self.sums.made();
        means.iter_mut().for_each(|sum| *sum /= self.size as f64);
        if let Some(marks) = &mut self.marks {
            marks.over(from, means);
        }
        means.iter_mut().for_each(|mean| *mean *= self.scale);
        means
    }
}

/// The samples not finite of the window of `size` ending at each sample of
/// a lane in turn: how many are NaN (infinities too where `alone`),
/// infinity and its opposite.
struct Marks<'a, T> {
    lane: &'a [T],
    size: usize,
    alone: bool,
    held: [usize; 3],
}

impl<'a, T: Sample> Marks<'a, T> {
    fn new(lane: &'a [T], size: usize, alone: bool) -> Marks<'a, T> {
        Marks {
            lane,
            size,
            alone,
            held: [0; 3],
        }
    }

    /// The means of the windows ending at sample `from` and after it, over
    /// those that hold a sample not finite.
    fn over(&mut self, from: usize, means: &mut [f64]) {
        let kind = |v: T| match v {
            v if v.is_finite() => None,
            v if v.is_nan() || self.alone => Some(0),
            v => Some(if v > T::zero() { 1 } else { 2 }),
        };
        for (mean, at) in means.iter_mut().zip(from..self.lane.len()) {
            if let Some(k) = kind(self.lane[at]) {
                self.held[k] += 1;
            }
            if at >= self.size
                && let Some(k) = kind(self.lane[at - self.size])
            {
                self.held[k] -= 1;
            }
            match self.held {
                [0, 0, 0] => {}
                [0, _, 0] => *mean = f64::INFINITY,
                [0, 0, _] => *mean = f64::NEG_INFINITY,
                _ => *mean = f64::NAN,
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
    use ndarray::{Array2, ShapeBuilder, arr2};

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

    /// The ratio of the mean squares, each window summed on its own; NaN
    /// until both are full.
    fn squares_by_window<T: Sample>(op: &Stalta, x: &[T]) -> Vec<f64> {
        let mean = |size: usize, k: usize| {
            let window = &x[k + 1 - size..=k];
            window.iter().map(|v| v.wide() * v.wide()).sum::<f64>() / size as f64
        };
        (0..x.len())
            .map(|k| match k + 1 < op.longest() {
                true => f64::NAN,
                false => mean(op.short, k) / mean(op.long, k),
            })
            .collect()
    }

    #[test]
    fn squares_add_up_whatever_came_before() {
        let op = Stalta {
            short: 50,
            long: 1000,
            scale: None,
        };
        // each window's sum has half an epsilon a sample, as has the one it
        // is compared with
        let bound = (op.short + op.long + 8) as f64 * f64::EPSILON;
        for (event, after) in [(1e3, 1.0), (1e6, 1.0), (1e6, 1e-3), (1e-6, 1e3)] {
            let x: Vec<f64> = (0..12_000)
                .map(|k| {
                    let noise = ((k * 7919) % 1009) as f64 / 1009.0 - 0.5;
                    noise * [1.0, event, after][(k >= 3000) as usize + (k >= 5000) as usize]
                })
                .collect();
            let mut out = vec![0.0; x.len()];
            assert!(op.of_squares(&x, &mut out));
            for (k, (a, b)) in out.iter().zip(squares_by_window(&op, &x)).enumerate() {
                assert!(
                    a.is_nan() && b.is_nan() || (a - b).abs() <= bound * b,
                    "{k}"
                );
            }
        }
    }

    #[test]
    fn squares_of_windows_apart() {
        let op = Stalta {
            short: 50,
            long: 600,
            scale: None,
        };
        let bound = (op.short + op.long + 8) as f64 * f64::EPSILON;
        let mean = |window: &[f64]| window.iter().map(|v| v * v).sum::<f64>() / window.len() as f64;
        // an event a million times the noise, and quieter noise after it
        let x: Vec<f64> = (0..6000)
            .map(|k| {
                let noise = ((k * 7919) % 1009) as f64 / 1009.0 - 0.5;
                noise * [1.0, 1e6, 1e-3][(k >= 2000) as usize + (k >= 2500) as usize]
            })
            .collect();
        for gap in [0, 1, 51, 700, 5400] {
            let n = x.len() - gap;
            let mut out = vec![0.0; n];
            assert!(op.of_squares_apart(&x[gap..], &x[..n], &mut out));
            for (k, ratio) in out.iter().enumerate() {
                if k + 1 < op.long {
                    assert!(ratio.is_nan(), "{gap} {k}");
                    continue;
                }
                let end = k + 1 + gap;
                let expected = mean(&x[end - op.short..end]) / mean(&x[k + 1 - op.long..=k]);
                assert!(
                    (ratio - expected).abs() <= bound * expected,
                    "{gap} {k}: {ratio} {expected}"
                );
            }
        }
    }

    #[test]
    fn squares_of_any_windows() {
        let x: Vec<f32> = (0..1500).map(|k| ((k * 37) % 64) as f32 - 31.5).collect();
        let mut missing = x.clone();
        (missing[300], missing[700]) = (f32::NAN, f32::INFINITY);
        for (short, long) in [(1, 1), (1, 2), (3, 7), (6, 5), (9, 512), (64, 1499)] {
            let op = Stalta {
                short,
                long,
                scale: None,
            };
            for n in [op.longest(), 513, 1500] {
                let mut out = vec![0.0f32; n];
                assert_eq!(op.of_squares(&x[..n], &mut out), op.longest() <= n);
                if op.longest() > n {
                    continue;
                }
                // quarters add up exactly: a float32's rounding is left
                for (a, b) in out.iter().zip(squares_by_window(&op, &x[..n])) {
                    assert!(a.is_nan() && b.is_nan() || (a - b as f32).abs() <= 1e-6 * *a);
                }
            }
            let mut out = vec![0.0f32; 1500];
            assert!(op.of_squares(&missing, &mut out));
            for (k, v) in out.iter().enumerate() {
                let held = |at: usize| (at..at + op.longest()).contains(&k);
                assert_eq!(v.is_nan(), k + 1 < op.longest() || held(300) || held(700));
            }
        }
    }

    #[test]
    fn the_ratio_lies_as_dascores() {
        // numpy divides a mean whose first windows are incomplete, so C-ordered
        let x = Array2::from_shape_fn((3, 4).f(), |(i, j)| (i + j) as f64).into_dyn();
        let strides = |long| {
            let op = Stalta {
                short: 1,
                long,
                scale: None,
            };
            op.ratio_any(&x.view(), 1, false)
                .unwrap()
                .strides()
                .to_vec()
        };
        assert_eq!((strides(2), strides(1)), (vec![4, 1], vec![1, 3]));
    }

    #[test]
    fn an_event_is_gone_with_its_windows() {
        // noise about one, an event a hundred thousand times it, and a gap
        let value = |(i, lane): (usize, usize)| match (i, lane) {
            (900, 1) => f64::NAN,
            (400..450, _) => ((i * 7919 + lane) % 1000) as f64 * 100.0 + 1e4,
            _ => ((i * 7919 + lane) % 1000) as f64 * 1e-3 + 0.1,
        };
        let x = Array2::from_shape_fn((2000, 3), value);
        let op = Stalta {
            short: 7,
            long: 600,
            scale: Some(2.0),
        };
        let along = x.t().as_standard_layout().into_owned().into_dyn();
        let along = op.ratio_any(&along.view(), 1, false).unwrap();
        let across = op.ratio_any(&x.view().into_dyn(), 0, false).unwrap();
        for ((i, lane), _) in x.indexed_iter() {
            let found = along[[lane, i]];
            assert_eq!(found.to_bits(), across[[i, lane]].to_bits());
            let mean = |size: usize| {
                let start = (i + 1).checked_sub(size)?;
                let window = x.slice(ndarray::s![start..=i, lane]);
                Some(window.iter().sum::<f64>() / size as f64)
            };
            match mean(op.long).and_then(|long| Some(mean(op.short)? / long)) {
                Some(ratio) if !ratio.is_nan() => {
                    assert!(
                        (found / ratio - 1.0).abs() < 1e-12,
                        "{lane} {i}: {found} {ratio}"
                    )
                }
                _ => assert!(found.is_nan(), "{lane} {i}: {found}"),
            }
        }
    }
}
