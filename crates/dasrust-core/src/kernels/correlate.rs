//! Correlations with weights along one axis (`Patch.gaussian_filter`,
//! `sobel_filter`, `savgol_filter`), as scipy's `correlate1d` runs them:
//! each lane read into a line of float64 extended by the boundary mode, each
//! output the weighted sum in scipy's order (paired about the middle for
//! symmetric and antisymmetric weights, else from the first weight but
//! the last), rounded to the data's float. So the results are scipy's bit
//! for bit; the fitted ends of `savgol_filter`'s default mode are within a
//! stated bound (`docs/deviations.md`). Hand-written: no crate sums a
//! correlation in scipy's order.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, Zip};

use super::edges::Mode;
use super::lanes::{Sample, all_finite, laid, lanes_into};

/// Weights two places apart by less than this are equal, as scipy reads a
/// filter's symmetry.
const SYMMETRIC: f64 = f64::EPSILON;

/// The rows of weights that refit each end of a lane: `start[k]` over the
/// first `window` samples gives the k-th sample, `end[k]` over the last
/// `window` gives the k-th of the last `end.len()`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ends {
    pub window: usize,
    pub start: Vec<Vec<f64>>,
    pub end: Vec<Vec<f64>>,
}

/// A correlation along `axis`.
#[derive(Clone, Debug, PartialEq)]
pub struct Correlation {
    pub axis: usize,
    pub weights: Vec<f64>,
    pub mode: Mode,
    /// The value past the ends, for `Mode::Constant`.
    pub cval: f64,
    /// The ends refitted, for `savgol_filter`'s `"interp"` mode.
    pub ends: Option<Ends>,
}

/// How a correlation's weights pair about the middle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Symmetry {
    Even,
    Odd,
    None,
}

impl Correlation {
    fn symmetry(&self) -> Symmetry {
        let w = &self.weights;
        let half = w.len() / 2;
        if w.len().is_multiple_of(2) {
            return Symmetry::None;
        }
        let pairs = |f: fn(f64, f64) -> f64| {
            (1..=half).all(|i| f(w[half + i], w[half - i]).abs() <= SYMMETRIC)
        };
        match (pairs(|a, b| a - b), pairs(|a, b| a + b)) {
            (true, _) => Symmetry::Even,
            (false, true) => Symmetry::Odd,
            _ => Symmetry::None,
        }
    }

    /// Whether the correlation runs on data of `shape`: weights given, a
    /// finite constant, and the ends' window within the lane.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let n = shape.get(self.axis).copied().unwrap_or(0);
        let ends = self
            .ends
            .as_ref()
            .is_none_or(|e| e.window <= n && e.start.len() + e.end.len() <= n);
        !self.weights.is_empty() && self.cval.is_finite() && n > 0 && ends
    }

    /// `out` made the correlation of `x`, or of what it holds; false where a
    /// sample is not finite.
    pub(super) fn run<T: Sample>(
        &self,
        x: Option<&ArrayViewD<'_, T>>,
        out: &mut ArrayViewMutD<'_, T>,
    ) -> bool {
        // a stretch of columns is one thread's work; lanes shorter than the
        // weights would each be extended by more than they hold
        let (n, taps) = (out.len_of(Axis(self.axis)), self.weights.len());
        let wide = out.ndim() == 2 && (out.len_of(Axis(1)) > STRETCH || taps > n);
        if !wide || self.axis != 0 || self.ends.is_some() {
            return self.lanes(x, out);
        }
        match x {
            Some(x) => self.rows(x, out),
            None => {
                let held = out.to_owned();
                self.rows(&held.view(), out)
            }
        }
    }

    /// Each lane of `out` along the axis made the correlation of `x`'s
    /// lane beside it (or its own); false where a lane is not finite.
    fn lanes<T: Sample>(
        &self,
        x: Option<&ArrayViewD<'_, T>>,
        out: &mut ArrayViewMutD<'_, T>,
    ) -> bool {
        let symmetry = self.symmetry();
        let bad = AtomicBool::new(false);
        let lane = |o: ArrayViewMut1<'_, T>, v: Option<ArrayView1<'_, T>>| {
            if !self.lane(o, v, symmetry) {
                bad.store(true, Relaxed);
            }
        };
        let axis = Axis(self.axis);
        let large = crate::pool::splits(out.len() * self.weights.len());
        match x {
            Some(x) => {
                let zip = Zip::from(out.lanes_mut(axis)).and(x.lanes(axis));
                let each = |o, v| lane(o, Some(v));
                #[cfg(threaded)]
                if large {
                    crate::pool::install(|| zip.par_for_each(each));
                    return !bad.into_inner();
                }
                zip.for_each(each);
            }
            None => {
                let zip = Zip::from(out.lanes_mut(axis));
                let each = |o| lane(o, None);
                #[cfg(threaded)]
                if large {
                    crate::pool::install(|| zip.par_for_each(each));
                    return !bad.into_inner();
                }
                zip.for_each(each);
            }
        }
        let _ = large;
        !bad.into_inner()
    }

    /// One lane: read into a line of float64 extended by the mode, then
    /// each output in scipy's order, `BLOCK` outputs side by side (each
    /// summed in its own order, so the block changes no rounding); false
    /// where a sample is not finite.
    fn lane<T: Sample>(
        &self,
        mut out: ArrayViewMut1<'_, T>,
        x: Option<ArrayView1<'_, T>>,
        symmetry: Symmetry,
    ) -> bool {
        let n = out.len();
        let before = self.weights.len() / 2;
        let line = self.line(x.unwrap_or_else(|| out.view()));
        if !line[before..before + n]
            .iter()
            .fold(true, |ok, v| ok & v.is_finite())
        {
            return false;
        }
        let blocks = n / BLOCK * BLOCK;
        let put =
            |out: &mut ArrayViewMut1<'_, T>, l: usize, values: &[f64]| match out.as_slice_mut() {
                Some(o) => (o[l..l + values.len()].iter_mut().zip(values))
                    .for_each(|(o, v)| *o = T::narrow(*v)),
                None => values
                    .iter()
                    .enumerate()
                    .for_each(|(i, v)| out[l + i] = T::narrow(*v)),
            };
        for l in (0..blocks).step_by(BLOCK) {
            let acc = self.block(&line[l..], symmetry);
            put(&mut out, l, &acc);
        }
        for l in blocks..n {
            let one = self.one(&line[l..], symmetry);
            put(&mut out, l, &[one]);
        }
        if let Some(ends) = &self.ends {
            let samples = &line[before..before + n];
            // scipy's fit squares and sums a window's samples, which can
            // overflow where the map does not
            let large = |w: &[f64]| w.iter().any(|v| v.abs() > FIT_LIMIT);
            if large(&samples[..ends.window]) || large(&samples[n - ends.window..]) {
                return false;
            }
            let fit = |rows: &[Vec<f64>], window: &[f64]| -> Vec<f64> {
                let dot = |row: &Vec<f64>| row.iter().zip(window).map(|(c, v)| c * v).sum();
                rows.iter().map(dot).collect()
            };
            put(&mut out, 0, &fit(&ends.start, &samples[..ends.window]));
            let first = n - ends.end.len();
            put(
                &mut out,
                first,
                &fit(&ends.end, &samples[n - ends.window..]),
            );
        }
        true
    }

    /// A lane in float64, extended by the mode as far as the weights reach.
    fn line<T: Sample>(&self, x: ArrayView1<'_, T>) -> Vec<f64> {
        let (n, taps) = (x.len() as isize, self.weights.len() as isize);
        let before = taps / 2;
        let edge = |at: isize| {
            let held = self.mode.source(at, x.len());
            held.map_or(self.cval, |k| x[k].wide())
        };
        let mut line = Vec::with_capacity((n + taps) as usize);
        line.extend((-before..0).map(edge));
        match x.as_slice() {
            Some(values) => line.extend(values.iter().map(|v| v.wide())),
            None => line.extend(x.iter().map(|v| v.wide())),
        }
        line.extend((n..n + taps - before - 1).map(edge));
        line
    }

    /// Every `factor`-th output from the first, whatever the samples hold
    /// (`Patch.decimate`'s FIR filter).
    pub fn thinned<T: Sample>(&self, x: &ArrayViewD<'_, T>, factor: usize) -> ArrayD<T> {
        let mut shape = x.shape().to_vec();
        shape[self.axis] = shape[self.axis].div_ceil(factor);
        let mut out = ArrayD::zeros(shape);
        let symmetry = self.symmetry();
        lanes_into(x, &mut out, self.axis, |lane, mut out| {
            let line = self.line(lane);
            for (k, o) in out.iter_mut().enumerate() {
                *o = T::narrow(self.one(&line[k * factor..], symmetry));
            }
        });
        out
    }

    /// The output whose line starts at `line[0]` (its centre `before` on).
    #[inline(always)]
    fn one(&self, line: &[f64], symmetry: Symmetry) -> f64 {
        let w = &self.weights;
        let (before, after) = (w.len() / 2, w.len() - w.len() / 2 - 1);
        let c = before;
        match symmetry {
            Symmetry::Even => (1..=before).rev().fold(line[c] * w[c], |acc, j| {
                acc + (line[c - j] + line[c + j]) * w[c - j]
            }),
            Symmetry::Odd => (1..=before).rev().fold(line[c] * w[c], |acc, j| {
                acc + (line[c - j] - line[c + j]) * w[c - j]
            }),
            Symmetry::None => (0..before + after).fold(line[c + after] * w[c + after], |acc, k| {
                acc + line[k] * w[k]
            }),
        }
    }

    /// `BLOCK` outputs from the line starting at `line[0]`, side by side.
    #[inline(always)]
    fn block(&self, line: &[f64], symmetry: Symmetry) -> [f64; BLOCK] {
        let w = &self.weights;
        let (before, after) = (w.len() / 2, w.len() - w.len() / 2 - 1);
        let c = before;
        let at = |from: usize| -> &[f64; BLOCK] {
            line[from..from + BLOCK].try_into().expect("a block")
        };
        let mut acc = [0.0; BLOCK];
        match symmetry {
            Symmetry::Even | Symmetry::Odd => {
                let mid = at(c);
                for i in 0..BLOCK {
                    acc[i] = mid[i] * w[c];
                }
                for j in (1..=before).rev() {
                    let (lo, hi, wk) = (at(c - j), at(c + j), w[c - j]);
                    match symmetry {
                        Symmetry::Even => (0..BLOCK).for_each(|i| acc[i] += (lo[i] + hi[i]) * wk),
                        _ => (0..BLOCK).for_each(|i| acc[i] += (lo[i] - hi[i]) * wk),
                    }
                }
            }
            Symmetry::None => {
                let (last, wl) = (at(c + after), w[c + after]);
                for i in 0..BLOCK {
                    acc[i] = last[i] * wl;
                }
                for (k, &wk) in w[..before + after].iter().enumerate() {
                    let v = at(k);
                    (0..BLOCK).for_each(|i| acc[i] += v[i] * wk);
                }
            }
        }
        acc
    }

    /// The correlation along axis 0 of two-axis data a row at a time: each
    /// output row the weighted rows around it, each sample summed in the
    /// lane order's turn, so bit for bit with `lane`; rows read in memory's
    /// order, as numpy's whole-array slices are, where a lane at a time
    /// reads across rows. `source` is the data (or a copy of `out`).
    fn rows<T: Sample>(&self, source: &ArrayViewD<'_, T>, out: &mut ArrayViewMutD<'_, T>) -> bool {
        let symmetry = self.symmetry();
        let n = out.len_of(Axis(0));
        let w = &self.weights;
        let (before, after) = (w.len() / 2, w.len() - w.len() / 2 - 1);
        // the rows' places along the axis, the constant's past its ends
        let places: Vec<Option<usize>> = (-(before as isize)..(n + after) as isize)
            .map(|at| self.mode.source(at, n))
            .collect();
        let bad = AtomicBool::new(false);
        // a stretch of columns at a time, read into float64 once, so the
        // rows each output reads stay in cache
        let stretch = |mut block: ArrayViewMutD<'_, T>, x: ArrayViewD<'_, T>| {
            let width = block.len_of(Axis(1));
            let mut wide = vec![0.0; n * width];
            for (r, row) in x.axis_iter(Axis(0)).enumerate() {
                for (v, s) in wide[r * width..(r + 1) * width].iter_mut().zip(row.iter()) {
                    *v = s.wide();
                }
            }
            if !wide.iter().fold(true, |ok, v| ok & v.is_finite()) {
                bad.store(true, Relaxed);
                return;
            }
            let constant = vec![self.cval; width];
            let row = |line: usize| match places[line] {
                Some(k) => &wide[k * width..(k + 1) * width],
                None => &constant[..],
            };
            let mut acc = vec![0.0; width];
            for (i, mut o) in block.axis_iter_mut(Axis(0)).enumerate() {
                let c = i + before;
                match symmetry {
                    Symmetry::Even | Symmetry::Odd => {
                        let wc = w[before];
                        acc.iter_mut().zip(row(c)).for_each(|(a, v)| *a = v * wc);
                        for j in (1..=before).rev() {
                            let (wk, lo, hi) = (w[before - j], row(c - j), row(c + j));
                            let parts = acc.iter_mut().zip(lo.iter().zip(hi));
                            match symmetry {
                                Symmetry::Even => parts.for_each(|(a, (l, h))| *a += (l + h) * wk),
                                _ => parts.for_each(|(a, (l, h))| *a += (l - h) * wk),
                            }
                        }
                    }
                    Symmetry::None => {
                        let wl = w[before + after];
                        acc.iter_mut()
                            .zip(row(c + after))
                            .for_each(|(a, v)| *a = v * wl);
                        for (k, &wk) in w[..before + after].iter().enumerate() {
                            acc.iter_mut()
                                .zip(row(i + k))
                                .for_each(|(a, v)| *a += v * wk);
                        }
                    }
                }
                o.iter_mut().zip(&acc).for_each(|(o, a)| *o = T::narrow(*a));
            }
        };
        let large = crate::pool::splits(n * out.len_of(Axis(1)) * w.len());
        let blocks: Vec<_> = (out.axis_chunks_iter_mut(Axis(1), STRETCH))
            .zip(source.axis_chunks_iter(Axis(1), STRETCH))
            .collect();
        #[cfg(threaded)]
        if large {
            use rayon::prelude::*;
            crate::pool::install(|| blocks.into_par_iter().for_each(|(b, x)| stretch(b, x)));
            return !bad.into_inner();
        }
        let _ = large;
        blocks.into_iter().for_each(|(b, x)| stretch(b, x));
        !bad.into_inner()
    }
}

/// Columns a correlation by rows reads at a time.
const STRETCH: usize = 64;

/// The largest magnitude a refitted end's window may hold: far below
/// where scipy's least squares could overflow.
const FIT_LIMIT: f64 = 1e150;

/// Outputs a lane computes side by side.
const BLOCK: usize = 8;

/// Correlations run in turn, each written in the data's float, the first
/// into a C-ordered output (scipy's), the others in place on it; None where
/// a sample is not finite.
pub fn correlated<T: Sample>(passes: &[Correlation], x: &ArrayViewD<'_, T>) -> Option<ArrayD<T>> {
    if x.is_empty() || !all_finite(x) {
        return None;
    }
    let order: Vec<usize> = (0..x.ndim()).collect();
    let mut out = laid(x.shape(), &order);
    let mut from = Some(x);
    let done = (passes.iter()).all(|pass| pass.run(from.take(), &mut out.view_mut()));
    done.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, IxDyn};

    fn along(
        shape: &[usize],
        axis: usize,
        weights: Vec<f64>,
        mode: Mode,
        values: Vec<f64>,
    ) -> Vec<f64> {
        let x = ArrayD::from_shape_vec(IxDyn(shape), values).expect("the shape");
        let pass = Correlation {
            axis,
            weights,
            mode,
            cval: 0.0,
            ends: None,
        };
        correlated(&[pass], &x.view())
            .expect("finite")
            .into_raw_vec_and_offset()
            .0
    }

    fn run(weights: Vec<f64>, mode: Mode, values: Vec<f64>) -> Vec<f64> {
        let n = values.len();
        along(&[1, n], 1, weights, mode, values)
    }

    #[test]
    fn any_axis_of_any_rank_is_scipys() {
        // scipy.ndimage.correlate1d(x, [0.25, 0.5, 0.25], axis=0, mode="reflect")
        let (w, reflect) = (vec![0.25, 0.5, 0.25], Mode::Reflect);
        let x = vec![1.0, 2.0, 4.0, 8.0];
        assert_eq!(
            along(&[4], 0, w.clone(), reflect, x),
            [1.25, 2.25, 4.5, 7.0]
        );
        let x: Vec<f64> = (0..24).map(|k| ((k * 37) % 11) as f64).collect();
        let expected = [
            0.5, 4.5, 8.5, 1.5, 5.5, 6.75, 2.0, 6.0, 7.25, 3.0, 7.0, 2.75, 4.0, 8.0, 3.75, 5.0,
            6.25, 2.0, 5.5, 9.5, 2.5, 6.5, 2.25, 3.5,
        ];
        assert_eq!(along(&[4, 3, 2], 0, w, reflect, x), expected);
    }

    #[test]
    fn columns_by_rows_are_the_columns_by_lanes() {
        let pass = |taps: usize| Correlation {
            axis: 0,
            weights: (0..taps).map(|k| (k as f64 * 0.3).cos()).collect(),
            mode: Mode::Reflect,
            cval: 0.0,
            ends: None,
        };
        let value = |(i, j): (usize, usize)| ((i * 31 + j * 17) as f64 * 0.7).sin();
        // weights longer than a lane, and more columns than a stretch
        for (n, columns, taps) in [(5, 3, 9), (40, STRETCH + 1, 9)] {
            let x = Array2::from_shape_fn((n, columns), value).into_dyn();
            let (mut rows, mut lanes) = (x.clone(), x.clone());
            assert!(pass(taps).run(None, &mut rows.view_mut()));
            assert!(pass(taps).lanes(None, &mut lanes.view_mut()));
            assert_eq!(rows, lanes);
        }
    }

    #[test]
    fn weights_pair_as_they_are_symmetric() {
        let x = vec![1.0, 2.0, 4.0, 8.0];
        // even: the reflected ends, [1 1 2 4 8 8]
        assert_eq!(
            run(vec![1.0, 2.0, 1.0], Mode::Reflect, x.clone()),
            [5.0, 9.0, 18.0, 28.0]
        );
        // odd: a central difference, as a gradient's sign
        assert_eq!(
            run(vec![-1.0, 0.0, 1.0], Mode::Nearest, x.clone()),
            [1.0, 3.0, 6.0, 4.0]
        );
        // neither: the weights in order
        assert_eq!(
            run(vec![1.0, 0.0, 3.0], Mode::Constant, x.clone()),
            [6.0, 13.0, 26.0, 4.0]
        );
        // an even count reads one more before than after
        assert_eq!(
            run(vec![1.0, 1.0], Mode::Constant, x),
            [1.0, 3.0, 6.0, 12.0]
        );
    }

    #[test]
    fn thinned_is_every_so_many_outputs() {
        let x = ArrayD::from_shape_fn(IxDyn(&[3, 17]), |at| {
            ((at[0] * 17 + at[1]) * 37 % 11) as f64
        });
        let pass = Correlation {
            axis: 1,
            weights: vec![0.25, 0.5, 0.25],
            mode: Mode::Constant,
            cval: 0.0,
            ends: None,
        };
        let all = correlated(std::slice::from_ref(&pass), &x.view()).expect("finite");
        for factor in [1, 2, 4, 16, 17, 40] {
            let got = pass.thinned(&x.view(), factor);
            let expected = all.slice_each_axis(|ax| {
                ndarray::Slice::new(
                    0,
                    None,
                    if ax.axis.index() == 1 {
                        factor as isize
                    } else {
                        1
                    },
                )
            });
            assert_eq!(got, expected, "{factor}");
        }
        // a missing sample reaches the outputs whose weights read it, and no other
        let mut x = x;
        x[[0, 8]] = f64::NAN;
        let got = pass.thinned(&x.view(), 3);
        let missing: Vec<bool> = got.iter().map(|v| v.is_nan()).collect();
        let at: Vec<usize> = (0..18).filter(|&k| missing[k]).collect();
        assert_eq!(at, [3]);
    }
}
