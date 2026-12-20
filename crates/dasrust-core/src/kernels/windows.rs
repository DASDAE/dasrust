//! Windows along one axis as engine steps: an operation run in each window
//! and the windows blended back (`Patch.window(...).detrend(...)`), and a
//! reduction of each window (`Patch.window(...).mean()`). dascore's
//! `Windowed` and `WindowReduce` plan the windows and the metadata; the
//! engine computes what each window gives, a lane along the axis at a time
//! on the pool.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use ndarray::{Array1, ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1};

use super::lanes::{Plain, Sample, k_order, laid, lanes_into};
use super::ops::{Along, Reduction, along, finite, picked};
use super::sum::Order;
use super::window_rows;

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
/// `partial`. Where `across`, they are reduced across rows only, read
/// whole, so sums are numpy's (`window_rows`), and declined in any other
/// layout.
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
    pub across: bool,
}

impl Windows {
    /// The samples output `o` of a lane of `n` reduces, `[low, high)`
    /// (empty for a partial window holding none), None for an incomplete
    /// window, which is NaN.
    #[inline(always)]
    pub(super) fn span(&self, o: usize, n: usize) -> Option<(usize, usize)> {
        let k = o + if self.total == self.valid {
            self.first
        } else {
            0
        };
        let start = (k * self.step) as i64 - self.before as i64;
        let complete = k >= self.first && k < self.first + self.valid;
        if !complete && !self.partial {
            return None;
        }
        let low = start.max(0) as usize;
        let high = ((start + self.size as i64).max(0) as usize).min(n);
        Some((low, high))
    }
}

/// `op` run in each window of each lane along `axis` and the windows
/// blended, as dascore's `Windowed` blends them: summed into a stretch of
/// zeros in window order, each under the taper in the data's precision.
/// None where a lane is not finite, or is subnormal for a detrend
/// (`ops::subnormal`), or a blend is not finite, and where `axis` is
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
    // laid out as dascore's blend: the other axes in order, the windowed one
    // innermost
    let order: Vec<usize> = (0..x.ndim()).filter(|&a| a != axis).chain([axis]).collect();
    let mut out = laid(x.shape(), &order);
    lanes_into(x, &mut out, axis, |lane, mut out| {
        if !finite(lane) || super::ops::subnormal(op, lane) {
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

/// An array for the windows' reductions, laid out as dascore's numpy
/// kernel lays it out: as the windows it reduces where every output is a
/// complete window, else in C order.
pub(super) fn made<T, U: Plain>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    windows: &Windows,
) -> ArrayD<U> {
    let mut shape = x.shape().to_vec();
    shape[axis] = windows.total;
    let order = match windows.total == windows.valid {
        // the windows numpy reduces step along the axis
        true => {
            let mut strides = x.strides().to_vec();
            strides[axis] *= windows.step as isize;
            k_order(&strides)
        }
        false => (0..x.ndim()).collect(),
    };
    laid(&shape, &order)
}

/// The reduction of each window of each lane along `axis`, in float64 as
/// dascore's are, laid out as `made` does. Extremes of windows far enough
/// apart on a contiguous lane are each read whole (`whole`). Other extremes
/// (`Runs`) and sums (`Sums`) are taken from runs within blocks of `size`
/// samples (van Herk and Gil-Werman's way): every window is the end of one
/// block and the start of the next, so each output costs two lookups
/// however long the window. None where a lane is not finite, or its sums
/// could overflow the data's dtype, as numpy's would.
pub fn reduce<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    windows: &Windows,
) -> Option<ArrayD<f64>> {
    let mut out = made::<T, f64>(x, axis, windows);
    if let Some(placed) = window_rows::reduce(x, &mut out, axis, windows) {
        return placed.then_some(out);
    }
    if windows.across {
        return None;
    }
    let declined = AtomicBool::new(false);
    lanes_into(x, &mut out, axis, |lane, out| {
        if !finite(lane) || !reduce_lane(lane, out, windows) {
            declined.store(true, Relaxed);
        }
    });
    (!declined.into_inner()).then_some(out)
}

/// The windows of one lane reduced into `out`; false where a partial
/// window holds no sample, or the lane's sums could overflow its dtype.
fn reduce_lane<T: Sample>(
    lane: ArrayView1<'_, T>,
    out: ArrayViewMut1<'_, f64>,
    w: &Windows,
) -> bool {
    let n = lane.len();
    let max = w.op == Reduction::Max;
    if matches!(w.op, Reduction::Max | Reduction::Min)
        && SETUP + w.size < RUNS * w.step
        && let Some(values) = lane.as_slice()
    {
        return match max {
            true => whole::<T, true>(values, out, w),
            false => whole::<T, false>(values, out, w),
        };
    }
    // the join chosen once, so the runs' loops are the compiler's to unroll
    match w.op {
        Reduction::Max => {
            let runs = Runs::extremes(lane, w.size, f64::max);
            settled(lane, out, w, runs.joins(f64::max))
        }
        Reduction::Min => {
            let runs = Runs::extremes(lane, w.size, f64::min);
            settled(lane, out, w, runs.joins(f64::min))
        }
        _ => {
            let held = lane.as_standard_layout();
            let values = held.as_slice().expect("in standard layout");
            let size = w.size.clamp(1, n.max(1));
            let mut sums = Sums::<T, false>::new(values, size);
            let placed = windows_of(n, out, w, |low, high| match high < n {
                true => sums.ending(high - 1),
                // at the lane's end, or cut short there
                false => sums.ending(low + size - 1),
            });
            // numpy's sum in the data's dtype could overflow where these
            // do not, or the other way: numpy's to run
            placed && sums.largest * w.size as f64 <= T::max_value().wide()
        }
    }
}

/// The windows' extremes, `over(low, high)` of the samples `[low,
/// high)`; false where one is zero and its window holds zeros of both
/// signs, whose order numpy's own loops choose.
fn settled<T: Sample>(
    lane: ArrayView1<'_, T>,
    out: ArrayViewMut1<'_, f64>,
    w: &Windows,
    mut over: impl FnMut(usize, usize) -> f64,
) -> bool {
    let mut zeros = false;
    let placed = windows_of(lane.len(), out, w, |low, high| {
        let found = over(low, high);
        zeros |= found == 0.0 && both_zeros((low..high).map(|i| lane[i]));
        found
    });
    placed && !zeros
}

/// Whether `samples` hold a zero of each sign.
pub(super) fn both_zeros<T: Sample>(mut samples: impl Iterator<Item = T>) -> bool {
    let zero = T::zero();
    let mut signs = [false; 2];
    samples.any(|v| {
        if v == zero {
            signs[v.is_sign_negative() as usize] = true;
        }
        signs == [true; 2]
    })
}

// A window's extreme read whole costs about `SETUP` samples of its read,
// then one a sample; the runs cost about `RUNS` of those a sample of the
// lane, so windows `step` apart are read whole where `SETUP + size < RUNS
// * step` (measured at one thread, float32 and float64 alike).
const SETUP: usize = 84;
const RUNS: usize = 56;

/// Extremes of a window held at once, joined pairwise at its end.
const HELD: usize = 16;

/// The extremes (the largest for `MAX`) of the windows of a contiguous
/// lane, each window read whole and compared in the data's float; in the
/// processor's wider vectors where it has them.
fn whole<T: Sample, const MAX: bool>(
    values: &[T],
    out: ArrayViewMut1<'_, f64>,
    w: &Windows,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        /// `run` compiled for AVX2.
        #[target_feature(enable = "avx2")]
        fn wide<T: Sample, const MAX: bool>(
            values: &[T],
            out: ArrayViewMut1<'_, f64>,
            w: &Windows,
        ) -> bool {
            run::<T, MAX>(values, out, w)
        }
        // SAFETY: the processor has AVX2.
        return unsafe { wide::<T, MAX>(values, out, w) };
    }
    #[inline(always)]
    fn run<T: Sample, const MAX: bool>(
        values: &[T],
        mut out: ArrayViewMut1<'_, f64>,
        w: &Windows,
    ) -> bool {
        let placed = windows_of(values.len(), out.view_mut(), w, |low, high| {
            extreme_of::<T, MAX>(&values[low..high]).wide()
        });
        // a zero's window holding zeros of both signs is numpy's to order;
        // checked after the reads, which it slows inside their loop
        placed
            && out.iter().enumerate().all(|(o, &v)| {
                v != 0.0
                    || w.span(o, values.len())
                        .is_none_or(|(low, high)| !both_zeros(values[low..high].iter().copied()))
            })
    }
    run::<T, MAX>(values, out, w)
}

/// The extreme of a finite window, `HELD` side by side, then joined
/// pairwise so no comparison waits on more than a few others.
#[inline(always)]
fn extreme_of<T: Sample, const MAX: bool>(window: &[T]) -> T {
    let mut held = [window[0]; HELD];
    let (blocks, rest) = window.as_chunks::<HELD>();
    for block in blocks {
        for k in 0..HELD {
            held[k] = picked::<T, MAX>(held[k], block[k]);
        }
    }
    for (k, &x) in rest.iter().enumerate() {
        held[k] = picked::<T, MAX>(held[k], x);
    }
    let mut half = HELD / 2;
    while half > 0 {
        for k in 0..half {
            held[k] = picked::<T, MAX>(held[k], held[k + half]);
        }
        half /= 2;
    }
    held[0]
}

/// Each window of a lane of `n` samples reduced into `out`, `over(low,
/// high)` the reduction of the samples `[low, high)`; false where a
/// partial window holds no sample.
#[inline(always)]
fn windows_of(
    n: usize,
    mut out: ArrayViewMut1<'_, f64>,
    w: &Windows,
    mut over: impl FnMut(usize, usize) -> f64,
) -> bool {
    for (o, slot) in out.iter_mut().enumerate() {
        let Some((low, high)) = w.span(o, n) else {
            *slot = f64::NAN;
            continue;
        };
        if high <= low {
            return false;
        }
        let joined = over(low, high);
        *slot = match w.op {
            Reduction::Mean => joined / (high - low) as f64,
            _ => joined,
        };
    }
    true
}

/// A sum with the rounding of each addition carried, for float64 data;
/// float32 data, summed in float64, need none.
#[derive(Clone, Copy, Default)]
struct Compensated {
    sum: f64,
    carried: f64,
}

impl Compensated {
    /// The sum with `x` added, its rounding carried.
    #[inline(always)]
    fn add(&mut self, x: f64, carry: bool) -> f64 {
        let next = self.sum + x;
        if carry {
            // what the addition rounded off, whichever is the larger
            let added = next - self.sum;
            self.carried += (self.sum - (next - added)) + (x - added);
        }
        self.sum = next;
        self.total()
    }

    #[inline(always)]
    fn total(&self) -> f64 {
        self.sum + self.carried
    }
}

/// Sums made at once, few enough to stay in cache.
pub(super) const MADE: usize = 512;

/// The sums, in float64, of the windows of `size` samples ending at each
/// sample of a lane in turn, what lies before the lane and past its end
/// zeros. Each is the sum from the window's first sample to the end of its
/// block of `size` samples, and that from the next block's start, held for
/// two blocks at a time: so a sum of its own samples alone, within about two
/// epsilons of float64 times their magnitudes' sum (compensated for float64
/// data).
///
/// Where `SQUARED`, the sums of the samples' squares, not compensated: no
/// sample that left a window is taken off its sum, so squares only add up,
/// and a sum is within half an epsilon a sample of itself, whatever came
/// before the window. `largest` stays zero.
pub(super) struct Sums<'a, T, const SQUARED: bool> {
    values: &'a [T],
    /// From each sample of the block before to its end, and a zero.
    to_end: Vec<f64>,
    /// From this block's start to each of its samples.
    from_start: Vec<f64>,
    /// The samples of this block whose windows are made.
    run: usize,
    /// The sums made last, the first of the window ending at `from`.
    made: [f64; MADE],
    from: usize,
    /// The largest magnitude of the samples summed so far.
    pub(super) largest: f64,
}

impl<'a, T: Sample, const SQUARED: bool> Sums<'a, T, SQUARED> {
    const CARRY: bool = size_of::<T>() == size_of::<f64>();

    pub(super) fn new(values: &'a [T], size: usize) -> Sums<'a, T, SQUARED> {
        let mut sums = Sums {
            values,
            to_end: vec![0.0; size + 1],
            from_start: vec![0.0; size],
            run: 0,
            made: [0.0; MADE],
            from: 0,
            largest: 0.0,
        };
        sums.turn(0);
        sums.make();
        sums
    }

    /// The sum of the window ending at `end`, no earlier a sample than the
    /// last asked for.
    #[inline(always)]
    fn ending(&mut self, end: usize) -> f64 {
        while end >= self.from + MADE {
            self.advance();
        }
        self.made[end - self.from]
    }

    /// The sums made last.
    pub(super) fn made(&mut self) -> &mut [f64; MADE] {
        &mut self.made
    }

    /// The sums of the next `MADE` windows made.
    pub(super) fn advance(&mut self) {
        self.from += MADE;
        self.make();
    }

    fn make(&mut self) {
        let size = self.from_start.len();
        let mut done = 0;
        while done < MADE {
            let count = (size - self.run).min(MADE - done);
            let before = &self.to_end[self.run + 1..][..count];
            let after = &self.from_start[self.run..][..count];
            let made = self.made[done..][..count].iter_mut();
            made.zip(before)
                .zip(after)
                .for_each(|((sum, b), a)| *sum = b + a);
            done += count;
            self.run += count;
            if self.run == size {
                self.turn(self.from + done);
                // the window is the block
                self.made[done - 1] = self.to_end[0];
            }
        }
    }

    /// A new block begun at `start`. The sums of the one before and of this
    /// are run side by side, so neither waits on the other.
    fn turn(&mut self, start: usize) {
        let size = self.from_start.len();
        let ended = within(self.values, start.saturating_sub(size), start);
        let begun = within(self.values, start, start + size);
        if SQUARED {
            squares_to_end(ended, &mut self.to_end);
            squares_from_start(begun, &mut self.from_start);
            self.run = 0;
            return;
        }
        let of = |block: &[T], k: usize| block.get(k).map_or(0.0, |x| x.wide());
        let (mut back, mut ahead) = (Compensated::default(), Compensated::default());
        let mut largest = self.largest;
        for (k, sum) in self.from_start.iter_mut().enumerate() {
            let x = of(begun, k);
            largest = largest.max(x.abs());
            *sum = ahead.add(x, Self::CARRY);
            let k = size - 1 - k;
            self.to_end[k] = back.add(of(ended, k), Self::CARRY);
        }
        (self.run, self.largest) = (0, largest);
    }
}

/// The sums of a block's squares from its start to each sample, the last
/// past its end: four at a time, so that a sum waits on the one four
/// samples before it.
fn squares_from_start<T: Sample>(block: &[T], sums: &mut [f64]) {
    let (sums, past) = sums.split_at_mut(block.len());
    let mut sum = 0.0;
    let (fours, rest) = block.as_chunks::<4>();
    let (fours_sums, rest_sums) = sums.as_chunks_mut::<4>();
    for (x, sums) in fours.iter().zip(fours_sums) {
        let [a, b, c, d] = x.map(|x| x.wide() * x.wide());
        *sums = [a, a + b, (a + b) + c, (a + b) + (c + d)].map(|x| sum + x);
        sum = sums[3];
    }
    for (x, s) in rest.iter().zip(rest_sums) {
        sum += x.wide() * x.wide();
        *s = sum;
    }
    past.fill(sum);
}

/// The sums of a block's squares from each sample to its end, as
/// `squares_from_start`, zero past it.
fn squares_to_end<T: Sample>(block: &[T], sums: &mut [f64]) {
    let (sums, past) = sums.split_at_mut(block.len());
    past.fill(0.0);
    let mut sum = 0.0;
    let (rest, fours) = block.as_rchunks::<4>();
    let (rest_sums, fours_sums) = sums.as_rchunks_mut::<4>();
    for (x, sums) in fours.iter().zip(fours_sums).rev() {
        let [a, b, c, d] = x.map(|x| x.wide() * x.wide());
        *sums = [(a + b) + (c + d), b + (c + d), c + d, d].map(|x| sum + x);
        sum = sums[0];
    }
    for (x, s) in rest.iter().zip(rest_sums).rev() {
        sum += x.wide() * x.wide();
        *s = sum;
    }
}

/// The samples `[low, high)` of a lane, as many as it has.
fn within<T>(values: &[T], low: usize, high: usize) -> &[T] {
    let n = values.len();
    &values[low.min(n)..high.min(n)]
}

/// Running extremes of a lane, in float64, within blocks of `size`
/// samples: from each sample to its block's end, and from its block's
/// start to it.
struct Runs {
    size: usize,
    to_end: Vec<f64>,
    from_start: Vec<f64>,
}

impl Runs {
    /// Running extremes, `pick` the more extreme of two.
    fn extremes<T: Sample>(
        lane: ArrayView1<'_, T>,
        size: usize,
        pick: impl Fn(f64, f64) -> f64,
    ) -> Runs {
        let n = lane.len();
        let (mut to_end, mut from_start) = (vec![0.0; n], vec![0.0; n]);
        let wide = |i: usize| lane[i].wide();
        for block in (0..n).step_by(size) {
            let end = (block + size).min(n);
            from_start[block] = wide(block);
            for i in block + 1..end {
                from_start[i] = pick(from_start[i - 1], wide(i));
            }
            to_end[end - 1] = wide(end - 1);
            for i in (block..end - 1).rev() {
                to_end[i] = pick(wide(i), to_end[i + 1]);
            }
        }
        Runs {
            size,
            to_end,
            from_start,
        }
    }

    /// `join` of the runs over each window `[low, high)` asked for, the
    /// windows in order: the end of `low`'s block kept as they go, so no
    /// window divides to find it.
    fn joins<'a>(
        &'a self,
        join: impl Fn(f64, f64) -> f64 + 'a,
    ) -> impl FnMut(usize, usize) -> f64 + 'a {
        let mut end = self.size;
        move |low, high| {
            while end <= low {
                end += self.size;
            }
            self.over(low, high, end, &join)
        }
    }

    /// The join of `[low, high)`, at most `size` samples long, `end` the
    /// end of `low`'s block: the run to it, and the run in the next to
    /// `high`; or, for a window cut short at the lane's start, the run from
    /// it.
    fn over(&self, low: usize, high: usize, end: usize, join: impl Fn(f64, f64) -> f64) -> f64 {
        match high.cmp(&end) {
            std::cmp::Ordering::Greater => join(self.to_end[low], self.from_start[high - 1]),
            _ if high == end || high == self.to_end.len() => self.to_end[low],
            _ => self.from_start[high - 1],
        }
    }
}

/// The windows of an uncentred rolling mean of `size` samples `step`
/// apart over `n`, as dascore's numpy `rolling` lays them out: each output
/// the window ending at its position, those not yet complete NaN (K8:
/// `fbe`, `stalta`).
pub fn rolling(n: usize, size: usize, step: usize) -> Option<Windows> {
    if size == 0 || size > n || step == 0 {
        return None;
    }
    let first = match size {
        1 => 0,
        _ => 1 + (size - 2) / step,
    };
    let start = first * step - (size - 1);
    let valid = (n + 1 - size).saturating_sub(start).div_ceil(step);
    Some(Windows {
        op: Reduction::Mean,
        size,
        step,
        before: size - 1,
        first,
        valid,
        total: first + valid,
        partial: false,
        across: false,
    })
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
            for (size, step, before) in [
                (5usize, 1usize, 2usize),
                (8, 3, 7),
                (4, 4, 0),
                (53, 2, 26),
                (3, 5, 1),
                (40, 10, 20),
            ] {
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
                        across: false,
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

    #[test]
    fn a_lane_of_no_samples_has_no_sums() {
        let mut none = complete(Reduction::Sum, 1, 1, 1);
        (none.valid, none.total) = (0, 0);
        let empty = ndarray::arr1::<f64>(&[]).into_dyn();
        assert_eq!(reduce(&empty.view(), 0, &none).expect("finite").len(), 0);
    }

    /// Windows of `size` every `step` from the first sample, all complete.
    fn complete(op: Reduction, size: usize, step: usize, n: usize) -> Windows {
        let count = (n - size) / step + 1;
        Windows {
            op,
            size,
            step,
            before: 0,
            first: 0,
            valid: count,
            total: count,
            partial: false,
            across: false,
        }
    }

    #[test]
    fn complete_windows_lie_as_numpys_do() {
        // np.max(sliding_window_view(x, 2, axis=0)[::3], axis=-1) of x of
        // shape (10, 2) is C-ordered
        let x = ndarray::Array2::from_shape_fn((10, 2), |(r, c)| (2 * r + c) as f64);
        let windows = complete(Reduction::Max, 2, 3, 10);
        let out = reduce(&x.into_dyn().view(), 0, &windows).expect("finite");
        assert_eq!(out.strides(), &[2, 1]);
        assert!(out.iter().eq(&[2.0, 3.0, 8.0, 9.0, 14.0, 15.0]));
    }

    #[test]
    fn a_zero_of_either_sign_is_numpys_to_pick() {
        // the windows read whole: [-0.0, 0.0] has no largest the engine picks
        let windows = complete(Reduction::Max, 2, 2, 4);
        let both = ndarray::arr1(&[-0.0, 0.0, 1.0, 2.0]).into_dyn();
        assert!(reduce(&both.view(), 0, &windows).is_none());
        let one = ndarray::arr1(&[0.0, 0.0, 1.0, 2.0]).into_dyn();
        assert!(reduce(&one.view(), 0, &windows).is_some());
    }
}
