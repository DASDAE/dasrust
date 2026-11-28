//! The reductions of windows along an axis strided in memory (distance, of
//! a patch laid out distance by time), a row at a time, as numpy reduces a
//! window across rows: each window's rows read whole, in memory's order,
//! or the runs of `windows` taken across the rows. A lane at a time reads
//! one sample per row.

use ndarray::{ArrayD, ArrayView2, ArrayViewD, ArrayViewMut2, Axis};

use super::lanes::{Sample, around, in_blocks, k_order};
use super::ops::Reduction;
use super::windows::{Windows, both_zeros};

/// Whether windows `step` apart are read whole, rather than from the
/// runs: a window read whole costs a row operation for each of its `size`
/// rows, the runs about `EXTREMES` (or `SUMS`, whose runs widen and carry)
/// for each of the `step` rows a window moves on.
pub fn whole_rows(op: Reduction, size: usize, step: usize) -> bool {
    let runs = match op {
        Reduction::Max | Reduction::Min => EXTREMES,
        _ => SUMS,
    };
    size < runs * step
}

// measured at one thread, float32 and float64 alike (K9)
const EXTREMES: usize = 4;
const SUMS: usize = 24;

/// Bytes of rows a job holds at once, so they stay in the core's cache.
const HELD: usize = 1 << 18;

/// The windows of `w` along `axis` of `x` reduced into `out`, laid out
/// as `windows::reduce` lays it, a row at a time: Some(false) where the
/// engine declines (a window holding NaN, a sum not finite or past what
/// the dtype holds, a zero whose sign is numpy's to pick), None where
/// `axis` is not strided or the two do not lie in rows alike.
pub fn reduce<T: Sample>(
    x: &ArrayViewD<'_, T>,
    out: &mut ArrayD<f64>,
    axis: usize,
    w: &Windows,
) -> Option<bool> {
    let order = k_order(x.strides());
    let at = order.iter().position(|&a| a == axis)?;
    let (outer, n, inner) = around(&order.iter().map(|&a| x.shape()[a]).collect::<Vec<_>>(), at);
    let rows = x.view().permuted_axes(order.clone());
    let made = out.view_mut().permuted_axes(order);
    if inner < 2 || !rows.is_standard_layout() || !made.is_standard_layout() {
        return None;
    }
    let rows = rows.into_shape_with_order((outer, n, inner)).ok()?;
    let made = made.into_shape_with_order((outer, w.total, inner)).ok()?;
    let whole = whole_rows(w.op, w.size, w.step);
    // a window's rows stay in cache while the next window reads them
    // again; windows apart read each row once, in rows as long as the
    // tile allows
    let held = match (whole, w.step >= w.size) {
        (true, true) => size_of::<T>(),
        (true, false) => w.size * size_of::<T>(),
        (false, _) => 4 * w.size * size_of::<f64>(),
    };
    let width = (HELD / held).max(16).min(inner);
    // each job a run of windows, whose rows of the output no other job
    // writes, so a page of it is made by one thread; the columns cut too
    // where the windows are fewer than the jobs
    let parts = match crate::pool::splits(x.len()) {
        true => 2 * crate::pool::threads(),
        false => 1,
    };
    // an empty outer axis makes no jobs, its count read as one
    let outer = outer.max(1);
    let cuts = parts.div_ceil(outer).clamp(1, w.total.max(1));
    let (per, cols) = (
        w.total.div_ceil(cuts).max(1),
        inner.div_ceil(parts.div_ceil(outer * cuts)),
    );
    let mut jobs: Vec<_> = rows
        .into_outer_iter()
        .zip(made.into_outer_iter_mut())
        .flat_map(|(x, out)| {
            let cut = out.into_axis_chunks_iter_mut(Axis(0), per).enumerate();
            cut.flat_map(move |(k, out)| {
                let pieces = x.into_axis_chunks_iter(Axis(1), cols);
                pieces
                    .zip(out.into_axis_chunks_iter_mut(Axis(1), cols))
                    .map(move |(x, out)| (x, out, k * per))
            })
        })
        .collect();
    Some(in_blocks(&mut jobs, 1, x.len(), |_, job| {
        let (x, out, first) = &mut job[0];
        let (x, out) = (x.view(), out.view_mut());
        part(Tiles { x, out, width }, *first, w, whole)
    }))
}

/// The windows from `first` on of one plane of rows into its part of the
/// output, a tile at a time; in the processor's wider vectors where it has
/// them.
fn part<T: Sample>(tiles: Tiles<'_, T>, first: usize, w: &Windows, whole: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        /// `run` compiled for AVX2.
        #[target_feature(enable = "avx2")]
        fn wide<T: Sample>(tiles: Tiles<'_, T>, first: usize, w: &Windows, whole: bool) -> bool {
            run(tiles, first, w, whole)
        }
        // SAFETY: the processor has AVX2.
        return unsafe { wide(tiles, first, w, whole) };
    }
    // forms, not closures, so the loops are inlined where the vectors are
    #[inline(always)]
    fn run<T: Sample>(tiles: Tiles<'_, T>, first: usize, w: &Windows, whole: bool) -> bool {
        let width = tiles.width;
        let blocks = (w.size, width, tiles.x.nrows());
        match (w.op, whole) {
            (Reduction::Max, true) => {
                tiles.reduce(first, w, &mut WholeExtremes::<T, true>::new(width))
            }
            (Reduction::Min, true) => {
                tiles.reduce(first, w, &mut WholeExtremes::<T, false>::new(width))
            }
            (Reduction::Max, false) => {
                tiles.reduce(first, w, &mut RunExtremes::<T, true>::new(blocks))
            }
            (Reduction::Min, false) => {
                tiles.reduce(first, w, &mut RunExtremes::<T, false>::new(blocks))
            }
            (op, true) => tiles.reduce(first, w, &mut WholeSums::new(width, op)),
            (op, false) => tiles.reduce(first, w, &mut RunSums::new(blocks, op)),
        }
    }
    run(tiles, first, w, whole)
}

/// A plane of rows (the axis by the columns) and the windows' rows of the
/// output, cut into tiles of `width` columns.
struct Tiles<'a, T> {
    x: ArrayView2<'a, T>,
    out: ArrayViewMut2<'a, f64>,
    width: usize,
}

impl<T: Sample> Tiles<'_, T> {
    /// Each window from `first` on reduced by `form`, a tile at a time, an
    /// incomplete one NaN; false where `form` declines, or a partial window
    /// holds no row.
    #[inline(always)]
    fn reduce(mut self, first: usize, w: &Windows, form: &mut impl Form<T>) -> bool {
        let (n, inner) = self.x.dim();
        let mut rows: Vec<&[T]> = Vec::with_capacity(n);
        for at in (0..inner).step_by(self.width) {
            let cols = at..(at + self.width).min(inner);
            rows.clear();
            rows.extend(
                self.x
                    .outer_iter()
                    .map(|r| &r.to_slice().expect("a row")[cols.clone()]),
            );
            let outs = self
                .out
                .outer_iter_mut()
                .map(|r| &mut r.into_slice().expect("a row")[cols.clone()]);
            form.tile(cols.len());
            for (o, out) in outs.enumerate() {
                let Some((low, high)) = w.span(first + o, n) else {
                    out.fill(f64::NAN);
                    continue;
                };
                if high <= low || !form.window(&rows, out, low, high) {
                    return false;
                }
            }
        }
        form.holds(w)
    }
}

/// How each window of a tile is reduced.
trait Form<T: Sample> {
    /// A new tile, `width` columns wide.
    fn tile(&mut self, width: usize);

    /// The rows `[low, high)` of the tile's `rows` reduced into `out`;
    /// false where the engine declines.
    fn window(&mut self, rows: &[&[T]], out: &mut [f64], low: usize, high: usize) -> bool;

    /// Whether the windows reduced hold, once all are.
    fn holds(&self, _w: &Windows) -> bool {
        true
    }
}

/// Each window's sum in the data's dtype, its rows added in turn to zero,
/// a mean then divided in float64 and rounded to the dtype, as numpy
/// reduces a window across rows; declined where a sum is not finite (a
/// sample not finite, or numpy's sum overflowing, which it warns of).
struct WholeSums<T> {
    acc: Vec<T>,
    width: usize,
    mean: bool,
}

impl<T: Sample> WholeSums<T> {
    fn new(width: usize, op: Reduction) -> WholeSums<T> {
        let mean = op == Reduction::Mean;
        WholeSums {
            acc: vec![T::zero(); width],
            width,
            mean,
        }
    }
}

impl<T: Sample> Form<T> for WholeSums<T> {
    #[inline(always)]
    fn tile(&mut self, width: usize) {
        self.width = width;
    }

    #[inline(always)]
    fn window(&mut self, rows: &[&[T]], out: &mut [f64], low: usize, high: usize) -> bool {
        let acc = &mut self.acc[..self.width];
        acc.fill(T::zero());
        each_row(acc, &rows[low..high], |a, x| a + x);
        let count = (high - low) as f64;
        let mut finite = true;
        for (o, &a) in out.iter_mut().zip(acc.iter()) {
            *o = match self.mean {
                true => T::narrow(a.wide() / count).wide(),
                false => a.wide(),
            };
            finite &= o.is_finite();
        }
        finite
    }
}

/// Each window's extreme (the largest for `MAX`), its rows compared in
/// turn in the data's float, NaN kept; declined where a window holds NaN.
struct WholeExtremes<T, const MAX: bool> {
    acc: Vec<T>,
    width: usize,
}

impl<T: Sample, const MAX: bool> WholeExtremes<T, MAX> {
    fn new(width: usize) -> WholeExtremes<T, MAX> {
        WholeExtremes {
            acc: vec![T::zero(); width],
            width,
        }
    }
}

impl<T: Sample, const MAX: bool> Form<T> for WholeExtremes<T, MAX> {
    #[inline(always)]
    fn tile(&mut self, width: usize) {
        self.width = width;
    }

    #[inline(always)]
    fn window(&mut self, rows: &[&[T]], out: &mut [f64], low: usize, high: usize) -> bool {
        let acc = &mut self.acc[..self.width];
        acc.copy_from_slice(rows[low]);
        each_row(acc, &rows[low + 1..high], kept::<T, MAX>);
        placed(out, acc, &rows[low..high])
    }
}

/// `acc` made `join(acc, x)` with each of `rows` in turn, four rows to a
/// pass over `acc`.
#[inline(always)]
fn each_row<T: Sample>(acc: &mut [T], rows: &[&[T]], join: impl Fn(T, T) -> T) {
    let n = acc.len();
    let fours = rows.chunks_exact(4);
    let rest = fours.remainder();
    for four in fours {
        let [a, b, c, d] = [four[0], four[1], four[2], four[3]].map(|r| &r[..n]);
        for k in 0..n {
            acc[k] = join(join(join(join(acc[k], a[k]), b[k]), c[k]), d[k]);
        }
    }
    for row in rest {
        for (a, &x) in acc.iter_mut().zip(&row[..n]) {
            *a = join(*a, x);
        }
    }
}

/// `found`, a window's extremes, written to `out`; false where one is NaN
/// (numpy's, by its NaN rules), or zero where its window (`rows`) holds
/// zeros of both signs, whose order numpy's own loops choose.
#[inline(always)]
fn placed<T: Sample>(out: &mut [f64], found: &[T], rows: &[&[T]]) -> bool {
    let (mut zero, mut nan) = (false, false);
    for (o, &v) in out.iter_mut().zip(found) {
        *o = v.wide();
        zero |= v == T::zero();
        nan |= v.is_nan();
    }
    !nan && (!zero
        || found
            .iter()
            .enumerate()
            .all(|(k, &v)| v != T::zero() || !both_zeros(rows.iter().map(|r| r[k]))))
}

/// The more extreme of `held` and `x` (the larger for `MAX`), NaN kept
/// from either, so an extreme over NaN is NaN.
#[inline(always)]
fn kept<T: Sample, const MAX: bool>(held: T, x: T) -> T {
    let wins = if MAX { x > held } else { x < held };
    if wins | x.is_nan() { x } else { held }
}

/// The windows' extremes from the runs across rows: within blocks of
/// `size` rows, from each row to its block's end and from its block's
/// start to it, compared in the data's float.
struct RunExtremes<T, const MAX: bool> {
    runs: Blocks<T>,
    found: Vec<T>,
}

impl<T: Sample, const MAX: bool> RunExtremes<T, MAX> {
    fn new((size, width, n): (usize, usize, usize)) -> RunExtremes<T, MAX> {
        RunExtremes {
            runs: Blocks::new(size, width, n),
            found: vec![T::zero(); width],
        }
    }
}

impl<T: Sample, const MAX: bool> Form<T> for RunExtremes<T, MAX> {
    #[inline(always)]
    fn tile(&mut self, width: usize) {
        self.runs.reset(width);
    }

    #[inline(always)]
    fn window(&mut self, rows: &[&[T]], out: &mut [f64], low: usize, high: usize) -> bool {
        let found = &mut self.found[..self.runs.width];
        match self.runs.over(rows, low, high, &mut Extreme::<MAX>) {
            Join::One(run) => found.copy_from_slice(run),
            Join::Two(a, b) => {
                for ((f, &a), &b) in found.iter_mut().zip(a).zip(b) {
                    *f = kept::<T, MAX>(a, b);
                }
            }
        }
        placed(out, found, &rows[low..high])
    }
}

/// The windows' sums or means from the runs across rows, in float64,
/// each sum's roundings carried for float64 data: the samples' sums of a
/// lane's runs (`windows::Runs::sums`), so a lane's bits; declined where
/// a sum is not finite, or the rows' sums could overflow the data's
/// dtype, as numpy's would.
struct RunSums<T> {
    runs: Blocks<f64>,
    sum: Summed<T>,
    mean: bool,
}

impl<T: Sample> RunSums<T> {
    fn new((size, width, n): (usize, usize, usize), op: Reduction) -> RunSums<T> {
        RunSums {
            runs: Blocks::new(size, width, n),
            sum: Summed::new(width),
            mean: op == Reduction::Mean,
        }
    }
}

impl<T: Sample> Form<T> for RunSums<T> {
    #[inline(always)]
    fn tile(&mut self, width: usize) {
        self.runs.reset(width);
    }

    #[inline(always)]
    fn window(&mut self, rows: &[&[T]], out: &mut [f64], low: usize, high: usize) -> bool {
        let count = if self.mean { (high - low) as f64 } else { 1.0 };
        match self.runs.over(rows, low, high, &mut self.sum) {
            Join::One(run) => out.iter_mut().zip(run).for_each(|(o, &r)| *o = r / count),
            Join::Two(a, b) => {
                for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
                    *o = (a + b) / count;
                }
            }
        }
        let mut finite = true;
        for o in out.iter() {
            finite &= o.is_finite();
        }
        finite
    }

    fn holds(&self, w: &Windows) -> bool {
        let largest = self.sum.largest.iter().fold(0.0f64, |a, &b| a.max(b));
        largest * w.size as f64 <= T::max_value().wide()
    }
}

/// How a block's runs are made from its rows.
trait Run<T, A> {
    /// The runs of `rows`, `width` columns wide, to each row from its
    /// block's end (`to_end`) and from its start (`from_start`).
    fn make(&mut self, rows: &[&[T]], width: usize, to_end: &mut [A], from_start: &mut [A]);
}

/// A block's running extremes (the largest for `MAX`), NaN kept.
struct Extreme<const MAX: bool>;

impl<T: Sample, const MAX: bool> Run<T, T> for Extreme<MAX> {
    #[inline(always)]
    fn make(&mut self, rows: &[&[T]], width: usize, to_end: &mut [T], from_start: &mut [T]) {
        let len = rows.len();
        from_start[..width].copy_from_slice(rows[0]);
        for k in 1..len {
            let (done, next) = from_start.split_at_mut(k * width);
            let held = &done[(k - 1) * width..];
            for ((f, &h), &x) in next[..width].iter_mut().zip(held).zip(rows[k]) {
                *f = kept::<T, MAX>(h, x);
            }
        }
        to_end[(len - 1) * width..len * width].copy_from_slice(rows[len - 1]);
        for k in (0..len - 1).rev() {
            let (here, done) = to_end.split_at_mut((k + 1) * width);
            let held = &done[..width];
            for ((e, &h), &x) in here[k * width..].iter_mut().zip(held).zip(rows[k]) {
                *e = kept::<T, MAX>(h, x);
            }
        }
    }
}

/// A block's running sums in float64, each addition's rounding carried
/// for float64 data (`windows::Compensated`); the largest magnitude of
/// each column kept as the rows are read.
struct Summed<T> {
    sum: Vec<f64>,
    carried: Vec<f64>,
    largest: Vec<f64>,
    _data: std::marker::PhantomData<T>,
}

impl<T: Sample> Summed<T> {
    fn new(width: usize) -> Summed<T> {
        Summed {
            sum: vec![0.0; width],
            carried: vec![0.0; width],
            largest: vec![0.0; width],
            _data: std::marker::PhantomData,
        }
    }

    /// `row` added to the running sums, the sums with what they carry
    /// written to `run`; each sample's magnitude kept where `LARGEST`.
    #[inline(always)]
    fn add<const LARGEST: bool>(&mut self, row: &[T], run: &mut [f64]) {
        let carry = size_of::<T>() == size_of::<f64>();
        let n = run.len();
        let (row, sum, carried) = (&row[..n], &mut self.sum[..n], &mut self.carried[..n]);
        let largest = &mut self.largest[..n];
        for k in 0..n {
            let (x, s) = (row[k].wide(), sum[k]);
            if LARGEST {
                largest[k] = largest[k].max(x.abs());
            }
            let next = s + x;
            if carry {
                carried[k] += match s.abs() >= x.abs() {
                    true => (s - next) + x,
                    false => (x - next) + s,
                };
            }
            sum[k] = next;
            run[k] = next + carried[k];
        }
    }

    /// The running sums and what they carry set to zero.
    #[inline(always)]
    fn restart(&mut self, width: usize) {
        self.sum[..width].fill(0.0);
        self.carried[..width].fill(0.0);
    }
}

impl<T: Sample> Run<T, f64> for Summed<T> {
    #[inline(always)]
    fn make(&mut self, rows: &[&[T]], width: usize, to_end: &mut [f64], from_start: &mut [f64]) {
        self.restart(width);
        for (k, row) in rows.iter().enumerate() {
            self.add::<true>(row, &mut from_start[k * width..(k + 1) * width]);
        }
        self.restart(width);
        for (k, row) in rows.iter().enumerate().rev() {
            self.add::<false>(row, &mut to_end[k * width..(k + 1) * width]);
        }
    }
}

/// What a window joins of the runs: one run, or the run to its first
/// block's end and the run in the next block to its end.
enum Join<'a, A> {
    One(&'a [A]),
    Two(&'a [A], &'a [A]),
}

/// The runs of two blocks of `size` rows, a block's made as the windows
/// first reach it, the one before it kept beside it.
struct Blocks<A> {
    size: usize,
    width: usize,
    n: usize,
    held: [Option<usize>; 2],
    to_end: [Vec<A>; 2],
    from_start: [Vec<A>; 2],
}

impl<A: Copy + Default> Blocks<A> {
    fn new(size: usize, width: usize, n: usize) -> Blocks<A> {
        let run = || vec![A::default(); size * width];
        Blocks {
            size,
            width,
            n,
            held: [None; 2],
            to_end: [run(), run()],
            from_start: [run(), run()],
        }
    }

    /// The runs of a new tile, `width` columns wide, none held.
    fn reset(&mut self, width: usize) {
        self.width = width;
        self.held = [None; 2];
    }

    /// Block `b`'s runs made from `rows` by `run`, unless held.
    #[inline(always)]
    fn fetch<T>(&mut self, rows: &[&[T]], b: usize, run: &mut impl Run<T, A>) {
        let slot = b % 2;
        if self.held[slot] != Some(b) {
            let block = &rows[b * self.size..((b + 1) * self.size).min(self.n)];
            run.make(
                block,
                self.width,
                &mut self.to_end[slot],
                &mut self.from_start[slot],
            );
            self.held[slot] = Some(b);
        }
    }

    /// The runs joined over `[low, high)`, at most `size` rows long, as a
    /// lane's runs join them: the run to the end of `low`'s block and the
    /// run in the next to `high`; or one of them, for a window ending at
    /// its block's end or the axis', or cut short at the axis' start.
    #[inline(always)]
    fn over<T>(
        &mut self,
        rows: &[&[T]],
        low: usize,
        high: usize,
        run: &mut impl Run<T, A>,
    ) -> Join<'_, A> {
        let b = low / self.size;
        let end = (b + 1) * self.size;
        self.fetch(rows, b, run);
        if high > end {
            self.fetch(rows, b + 1, run);
        }
        let to_end = self.row(&self.to_end, b, low);
        match high.cmp(&end) {
            std::cmp::Ordering::Greater => {
                Join::Two(to_end, self.row(&self.from_start, b + 1, high - 1))
            }
            _ if high == end || high == self.n => Join::One(to_end),
            _ => Join::One(self.row(&self.from_start, b, high - 1)),
        }
    }

    /// Row `k`'s run in `runs`, of block `block`, which is held.
    fn row<'a>(&self, runs: &'a [Vec<A>; 2], block: usize, k: usize) -> &'a [A] {
        let at = (k - block * self.size) * self.width;
        &runs[block % 2][at..at + self.width]
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array, ArrayD, IxDyn, ShapeBuilder};

    use super::*;
    use crate::kernels::lanes::Sample;
    use crate::kernels::windows::reduce as by_windows;

    /// The windows of `size`, `step` apart, centred, over `n` samples.
    fn windows(op: Reduction, size: usize, step: usize, n: usize, ends: &str) -> Windows {
        let before = (size - 1) / 2;
        let first = before.div_ceil(step);
        let valid = ((n + before).saturating_sub(size) / step + 1).saturating_sub(first);
        let total = match ends {
            "drop" => valid,
            _ => n.div_ceil(step),
        };
        Windows {
            op,
            size,
            step,
            before,
            first,
            valid,
            total,
            partial: ends == "partial",
            across: false,
        }
    }

    /// Each window's sum in `T`, its samples added in turn to zero, or its
    /// mean divided in float64, as numpy reduces a window across rows.
    fn numpys<T: Sample>(lane: &[T], w: &Windows) -> Vec<f64> {
        (0..w.total)
            .map(|o| {
                let Some((low, high)) = w.span(o, lane.len()) else {
                    return f64::NAN;
                };
                let sum = lane[low..high].iter().fold(T::zero(), |a, &x| a + x);
                match w.op {
                    Reduction::Mean => T::narrow(sum.wide() / (high - low) as f64).wide(),
                    _ => sum.wide(),
                }
            })
            .collect()
    }

    fn bits(a: &ArrayD<f64>) -> Vec<u64> {
        a.iter().map(|v| v.to_bits()).collect()
    }

    fn check<T: Sample>(values: Vec<T>) {
        let (n, inner) = (61, 1100);
        let rows = Array::from_shape_vec((n, inner), values.clone()).unwrap();
        // the same samples with the axis contiguous, reduced a lane at a time
        let lanes = Array::from_shape_vec((n, inner).f(), values).unwrap();
        let lanes = {
            let mut c = lanes;
            c.assign(&rows);
            c
        };
        let ops = [
            Reduction::Sum,
            Reduction::Mean,
            Reduction::Max,
            Reduction::Min,
        ];
        // read whole and from the runs, steps under, at and past the
        // window's length
        let shapes = [
            (1, 1),
            (3, 1),
            (16, 1),
            (37, 1),
            (8, 3),
            (20, 4),
            (5, 4),
            (20, 10),
            (3, 8),
            (55, 2),
        ];
        for op in ops {
            for (size, step) in shapes {
                for ends in ["pad", "drop", "partial"] {
                    let w = windows(op, size, step, n, ends);
                    let r = rows.view().into_dyn();
                    let l = lanes.view().into_dyn();
                    let mut placed = ArrayD::zeros(IxDyn(&[w.total, inner]));
                    assert_eq!(reduce(&r, &mut placed, 0, &w), Some(true));
                    assert_eq!(reduce(&l, &mut placed.clone(), 0, &w), None);
                    let got = by_windows(&r, 0, &w).unwrap();
                    assert_eq!(bits(&got), bits(&placed));
                    let sums = matches!(op, Reduction::Sum | Reduction::Mean);
                    let expected = match whole_rows(op, size, step) && sums {
                        // read whole: numpy's sums
                        true => {
                            let mut e = ArrayD::zeros(got.raw_dim());
                            for k in 0..inner {
                                let lane: Vec<T> = rows.column(k).to_vec();
                                let made = numpys(&lane, &w);
                                e.index_axis_mut(Axis(1), k).assign(&ndarray::arr1(&made));
                            }
                            e
                        }
                        // the runs, or an extreme: a lane's
                        false => by_windows(&l, 0, &w).unwrap(),
                    };
                    let label = format!("{op:?} {size} {step} {ends}");
                    assert_eq!(bits(&got), bits(&expected), "{label}");
                }
            }
        }
    }

    #[test]
    fn rows_are_numpys_or_the_lanes_bit_for_bit() {
        let sample = |i: usize| ((i * 37 % 101) as f64 - 50.0) * 1.37 + (i as f64).sin();
        check::<f32>((0..61 * 1100).map(|i| sample(i) as f32).collect());
        check::<f64>((0..61 * 1100).map(sample).collect());
    }

    #[test]
    fn declined_where_numpy_decides() {
        let ones = Array::<f64, _>::ones((40, 64)).into_dyn();
        let mut placed = ArrayD::zeros(IxDyn(&[40, 64]));
        let w = windows(Reduction::Max, 5, 1, 40, "pad");
        let mut nan = ones.clone();
        nan[[7, 9]] = f64::NAN;
        assert_eq!(reduce(&nan.view(), &mut placed, 0, &w), Some(false));
        // zeros of both signs in a window whose extreme is zero
        let mut zeros = -ones.clone();
        zeros[[7, 9]] = 0.0;
        zeros[[8, 9]] = -0.0;
        assert_eq!(reduce(&zeros.view(), &mut placed, 0, &w), Some(false));
        zeros[[8, 9]] = 0.0;
        assert_eq!(reduce(&zeros.view(), &mut placed, 0, &w), Some(true));
        // float32 sums past the dtype, read whole and from the runs
        let big = Array::<f32, _>::from_elem((40, 64), 3e38).into_dyn();
        for (size, step) in [(3, 1), (30, 1)] {
            let w = windows(Reduction::Sum, size, step, 40, "pad");
            assert_eq!(reduce(&big.view(), &mut placed, 0, &w), Some(false));
        }
    }

    #[test]
    fn rows_of_three_axes() {
        let (a, n, b) = (3, 23, 40);
        let values: Vec<f64> = (0..a * n * b)
            .map(|i| ((i * 13 % 29) as f64).cos())
            .collect();
        let rows = Array::from_shape_vec((a, n, b), values).unwrap().into_dyn();
        // the axis innermost in memory: a lane at a time
        let mut c = Array::<f64, _>::zeros((a, b, n));
        c.assign(&rows.view().permuted_axes(IxDyn(&[0, 2, 1])));
        let lanes = c.view().into_dyn().permuted_axes(IxDyn(&[0, 2, 1]));
        let w = windows(Reduction::Max, 6, 2, n, "partial");
        let mut placed = ArrayD::zeros(IxDyn(&[a, w.total, b]));
        assert_eq!(reduce(&lanes, &mut placed, 1, &w), None);
        let got = by_windows(&rows.view(), 1, &w).unwrap();
        assert_eq!(bits(&got), bits(&by_windows(&lanes, 1, &w).unwrap()));
    }
}
