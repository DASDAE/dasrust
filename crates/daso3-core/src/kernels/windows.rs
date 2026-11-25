//! Windows along one axis as engine steps: an operation run in each window
//! and the windows blended back (`Patch.window(...).detrend(...)`), and a
//! reduction of each window (`Patch.window(...).mean()`). dascore's
//! `Windowed` and `WindowReduce` plan the windows and the metadata; the
//! engine computes what each window gives, a lane along the axis at a time
//! on the pool.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use ndarray::{Array1, ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis, IxDyn, Zip};

use super::lanes::{Sample, map_lanes};
use super::ops::{Along, Reduction, along, finite};
use super::sum::Order;

/// How the windows of a blend tile an axis of `length` samples: `count`
/// windows of `size`, `stride` apart, the axis set `before` samples into a
/// stretch of `extent` zeros; of each window's result the `weights.len()`
/// samples from `lead` are blended, under `weights` (the synthesis taper).
#[derive(Clone, Debug, PartialEq)]
pub struct Tiling {
    pub size: usize,
    pub stride: usize,
    pub count: usize,
    pub before: usize,
    pub extent: usize,
    pub lead: usize,
    pub weights: Vec<f64>,
}

/// The reductions of the windows along an axis: window `k` starts `k *
/// step - before` and holds `size` samples; the complete ones are `first`
/// to `first + valid`, and there are `total` outputs, from window `first`
/// where only the complete ones are kept (`total == valid`), else from 0,
/// an incomplete window NaN, or reduced over the samples it has where
/// `partial`.
#[derive(Clone, Debug, PartialEq)]
pub struct Windows {
    pub op: Reduction,
    pub size: usize,
    pub step: usize,
    pub before: usize,
    pub first: usize,
    pub valid: usize,
    pub total: usize,
    pub partial: bool,
}

/// `op` run in each window of each lane along `axis` and the windows
/// blended, as dascore's `Windowed` blends them: summed into a stretch of
/// zeros in window order, each under the taper in the data's precision.
/// None where a lane is not finite, or a blend is not, and where `axis` is
/// not the innermost (dascore's result then lies in another order, which
/// the next step's numpy order would follow).
pub fn blend<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    op: &Along,
    tiling: &Tiling,
) -> Option<ArrayD<T>> {
    if Order::along(x, axis) != Order::Pairwise {
        return None;
    }
    let Tiling {
        size,
        stride,
        count,
        before,
        extent,
        lead,
        ..
    } = *tiling;
    let weights: Vec<T> = tiling.weights.iter().map(|&w| T::narrow(w)).collect();
    let n = x.shape()[axis];
    let declined = AtomicBool::new(false);
    let out = map_lanes(x, axis, |lane, mut out| {
        if !finite(lane) {
            declined.store(true, Relaxed);
            return;
        }
        let mut padded = vec![T::zero(); extent];
        padded[before..before + n]
            .iter_mut()
            .zip(lane)
            .for_each(|(p, &v)| *p = v);
        let mut held = vec![T::zero(); extent];
        let mut made = Array1::zeros(size);
        for k in 0..count {
            let at = k * stride;
            let window = ArrayView1::from(&padded[at..at + size]);
            // a window is contiguous, so numpy sums it pairwise
            along(op, window, made.view_mut(), Order::Pairwise);
            let blended = &mut held[at + lead..at + lead + weights.len()];
            let kept = &made.as_slice().expect("an owned lane")[lead..];
            for ((h, &m), &w) in blended.iter_mut().zip(kept).zip(&weights) {
                *h = *h + m * w;
            }
        }
        out.assign(&ArrayView1::from(&held[before..before + n]));
        if !finite(out.view()) {
            declined.store(true, Relaxed);
        }
    });
    (!declined.into_inner()).then_some(out)
}

/// The reduction of each window of each lane along `axis`, in float64 as
/// dascore's are. Sums and extremes are taken from runs within blocks of
/// `size` samples (van Herk and Gil-Werman's way): every window is the
/// end of one block and the start of the next, so each output costs two
/// lookups however long the window. None where a lane is not finite.
pub fn reduce<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    windows: &Windows,
) -> Option<ArrayD<f64>> {
    let mut shape = x.shape().to_vec();
    shape[axis] = windows.total;
    let mut out = ArrayD::<f64>::zeros(IxDyn(&shape));
    let declined = AtomicBool::new(false);
    let zip = Zip::from(out.lanes_mut(Axis(axis))).and(x.lanes(Axis(axis)));
    let each = |out: ArrayViewMut1<'_, f64>, lane: ArrayView1<'_, T>| {
        if !finite(lane) || !reduce_lane(lane, out, windows) {
            declined.store(true, Relaxed);
        }
    };
    #[cfg(not(target_family = "wasm"))]
    if crate::pool::splits(x.len()) {
        crate::pool::install(|| zip.par_for_each(each));
        return (!declined.into_inner()).then_some(out);
    }
    zip.for_each(each);
    (!declined.into_inner()).then_some(out)
}

/// The windows of one lane reduced into `out`; false where a partial
/// window holds no sample.
fn reduce_lane<T: Sample>(
    lane: ArrayView1<'_, T>,
    out: ArrayViewMut1<'_, f64>,
    w: &Windows,
) -> bool {
    // the join chosen once, so the runs' loops are the compiler's to unroll
    match w.op {
        Reduction::Max => windows_of(lane, out, w, f64::max),
        Reduction::Min => windows_of(lane, out, w, f64::min),
        _ => windows_of(lane, out, w, |a, b| a + b),
    }
}

fn windows_of<T: Sample>(
    lane: ArrayView1<'_, T>,
    mut out: ArrayViewMut1<'_, f64>,
    w: &Windows,
    join: impl Fn(f64, f64) -> f64 + Copy,
) -> bool {
    let n = lane.len();
    let runs = Runs::of(lane, w.size, join);
    let skip = if w.total == w.valid { w.first } else { 0 };
    for (o, slot) in out.iter_mut().enumerate() {
        let k = o + skip;
        let start = (k * w.step) as i64 - w.before as i64;
        let complete = k >= w.first && k < w.first + w.valid;
        if !complete && !w.partial {
            *slot = f64::NAN;
            continue;
        }
        let low = start.max(0) as usize;
        let high = ((start + w.size as i64).max(0) as usize).min(n);
        if high <= low {
            return false;
        }
        let joined = runs.over(low, high, join);
        *slot = match w.op {
            Reduction::Mean => joined / (high - low) as f64,
            _ => joined,
        };
    }
    true
}

/// Running sums (or extremes) of a lane, in float64, within blocks of
/// `size` samples: from each sample to its block's end, and from its
/// block's start to it.
struct Runs {
    size: usize,
    to_end: Vec<f64>,
    from_start: Vec<f64>,
}

impl Runs {
    fn of<T: Sample>(lane: ArrayView1<'_, T>, size: usize, join: impl Fn(f64, f64) -> f64) -> Runs {
        let n = lane.len();
        let (mut to_end, mut from_start) = (vec![0.0; n], vec![0.0; n]);
        let wide = |i: usize| lane[i].wide();
        for block in (0..n).step_by(size) {
            let end = (block + size).min(n);
            from_start[block] = wide(block);
            for i in block + 1..end {
                from_start[i] = join(from_start[i - 1], wide(i));
            }
            to_end[end - 1] = wide(end - 1);
            for i in (block..end - 1).rev() {
                to_end[i] = join(wide(i), to_end[i + 1]);
            }
        }
        Runs {
            size,
            to_end,
            from_start,
        }
    }

    /// The join of `[low, high)`, at most `size` samples long: the run to
    /// the end of `low`'s block, and the run in the next to `high`; or,
    /// for a window cut short at the lane's start, the run from it.
    fn over(&self, low: usize, high: usize, join: impl Fn(f64, f64) -> f64) -> f64 {
        let end = (low / self.size + 1) * self.size;
        match high.cmp(&end) {
            std::cmp::Ordering::Greater => join(self.to_end[low], self.from_start[high - 1]),
            _ if high == end || high == self.to_end.len() => self.to_end[low],
            _ => self.from_start[high - 1],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each window's reduction taken directly from its samples.
    fn direct(values: &[f64], w: &Windows) -> Vec<f64> {
        let skip = if w.total == w.valid { w.first } else { 0 };
        (0..w.total)
            .map(|o| {
                let k = o + skip;
                let start = (k * w.step) as i64 - w.before as i64;
                let complete = k >= w.first && k < w.first + w.valid;
                if !complete && !w.partial {
                    return f64::NAN;
                }
                let low = start.max(0) as usize;
                let high = ((start + w.size as i64).max(0) as usize).min(values.len());
                let window = &values[low..high];
                match w.op {
                    Reduction::Max => window.iter().copied().fold(f64::MIN, f64::max),
                    Reduction::Min => window.iter().copied().fold(f64::MAX, f64::min),
                    Reduction::Mean => window.iter().sum::<f64>() / window.len() as f64,
                    _ => window.iter().sum(),
                }
            })
            .collect()
    }

    #[test]
    fn runs_give_each_window() {
        let values: Vec<f64> = (0..53).map(|i| ((i * 37) % 11) as f64 - 4.0).collect();
        let lane = ndarray::arr1(&values).into_dyn();
        for op in [
            Reduction::Sum,
            Reduction::Mean,
            Reduction::Max,
            Reduction::Min,
        ] {
            for (size, step, before) in
                [(5usize, 1usize, 2usize), (8, 3, 7), (4, 4, 0), (53, 2, 26)]
            {
                for partial in [false, true] {
                    let first = before.div_ceil(step);
                    let last = (53 + before - size) / step;
                    let windows = Windows {
                        op,
                        size,
                        step,
                        before,
                        first,
                        valid: last + 1 - first,
                        total: 53usize.div_ceil(step),
                        partial,
                    };
                    let got = reduce(&lane.view(), 0, &windows).expect("finite");
                    let expected = direct(&values, &windows);
                    for (g, e) in got.iter().zip(&expected) {
                        assert!(g == e || (g.is_nan() && e.is_nan()), "{op:?} {size} {step}");
                    }
                }
            }
        }
    }
}
