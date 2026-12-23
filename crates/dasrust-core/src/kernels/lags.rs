//! dascore's `correlate` of real data with sources among its own traces, in
//! the frequency domain (realfft): each trace padded and transformed once,
//! scaled to unit energy where asked (`normalize`), its spectrum times each
//! source's conjugate, transformed back, the lags rolled so zero lag is
//! central; the sources along a new last axis. dascore scales the spectra
//! by the step and divides it out again (`undo_weighting`); the engine
//! leaves both out, scaling by the step only where dascore keeps it. Within
//! a bound (`docs/deviations.md`): the FFTs' rounding times the energies.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, Ix1, IxDyn};
use realfft::num_complex::Complex;
use realfft::{FftNum, RealFftPlanner};

use super::describe::magnitude;
use super::lanes::{Sample, all_finite, laid, slices_into};
use super::ops::largest_magnitude;
use super::spectral::transform_length;
use super::sum::{self, Order};

/// A correlation of each trace with sources along `source_axis`, of two-axis
/// data.
#[derive(Clone, Debug, PartialEq)]
pub struct Lags {
    /// The axis correlated along, which becomes the lags.
    pub axis: usize,
    /// The axis the sources are taken from.
    pub source_axis: usize,
    /// Zeros before and after each trace, the correlation's and the
    /// transform's padding together.
    pub pad: (usize, usize),
    /// The padded trace's length, which is the number of lags.
    pub length: usize,
    /// The most samples of a lag that is kept, on either side of zero; every
    /// lag where None.
    pub most: Option<usize>,
    /// The sources, by their index along `source_axis`.
    pub sources: Vec<usize>,
    /// Each trace scaled to unit energy first.
    pub normalize: bool,
    /// The step dascore scales each spectrum by, which its energies are
    /// summed with and its products formed under.
    pub step: f64,
    /// What the lags are scaled by: the step, where dascore does not divide
    /// it out; else one.
    pub scale: f64,
}

impl Lags {
    fn padded(&self, n: usize) -> usize {
        self.pad.0 + n + self.pad.1
    }

    /// How many lags of traces of `n` samples are kept.
    fn size(&self, n: usize) -> usize {
        let all = self.padded(n);
        self.most.map_or(all, |most| all.min(2 * most + 1))
    }

    /// The length traces of `n` samples are transformed at: one that is
    /// quick and holds every lag kept that they share samples at, those past
    /// it wrapping onto lags left out. The padded length where it holds
    /// fewer than they share, which then wrap around it, and where energies
    /// are summed over the bins in turn, whose rounding is dascore's only
    /// over as many.
    fn transformed(&self, n: usize) -> usize {
        let (padded, reach) = (self.padded(n), n - 1);
        match padded < n + reach || self.normalize && self.order() == Order::InOrder {
            true => padded,
            false => transform_length(n + self.most.map_or(reach, |most| most.min(reach))),
        }
    }

    /// numpy's order of a sum along dascore's spectra, which lie C-ordered,
    /// the axis last or first.
    fn order(&self) -> Order {
        match self.axis == 1 {
            true => Order::Pairwise,
            false => Order::InOrder,
        }
    }

    /// Whether it runs on data of `shape`: two axes, the sources inside.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let two = shape.len() == 2 && self.axis != self.source_axis && self.axis < 2;
        two && self.source_axis < 2
            && shape[self.axis] > 0
            && self.padded(shape[self.axis]) == self.length
            && !self.sources.is_empty()
            && self.sources.iter().all(|&s| s < shape[self.source_axis])
    }

    /// The shape of the lags of data of `shape`: along the axis the lags
    /// kept, the sources last.
    pub fn shape(&self, shape: &[usize]) -> Vec<usize> {
        let mut out = shape.to_vec();
        out[self.axis] = self.size(shape[self.axis]);
        out.push(self.sources.len());
        out
    }

    /// The lags, C-ordered; None where a sample is not finite.
    pub fn correlated<T: Sample + FftNum>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<T>> {
        if !self.fits(x.shape()) || !all_finite(x) {
            return None;
        }
        let mut out = laid::<T>(&self.shape(x.shape()), &[0, 1, 2]);
        self.make(x, false, out.view_mut());
        finite(out)
    }

    /// The lags whatever the samples hold, and of each pair of axes of data
    /// of more than two: a trace not finite makes its lags NaN, and those
    /// of every trace with it where it is a source.
    pub fn correlated_any<T: Sample + FftNum>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<T>> {
        let beside = (0..x.ndim()).filter(|&a| a != self.axis && a != self.source_axis);
        let mut order: Vec<usize> = beside.collect();
        let others = order.len();
        order.extend([self.source_axis, self.axis]);
        let x = x.view().permuted_axes(IxDyn(&order));
        let flat = Lags {
            axis: 1,
            source_axis: 0,
            ..self.clone()
        };
        if !flat.fits(&x.shape()[others..]) {
            return None;
        }
        let mut shape = x.shape()[..others].to_vec();
        shape.extend(flat.shape(&x.shape()[others..]));
        let order_in_memory: Vec<usize> = (0..shape.len()).collect();
        let mut out = laid::<T>(&shape, &order_in_memory);
        for at in ndarray::indices(IxDyn(&shape[..others])) {
            let (mut pair, mut room) = (x.view(), out.view_mut());
            for k in (0..others).map(|axis| at[axis]) {
                pair = pair.index_axis_move(Axis(0), k);
                room = room.index_axis_move(Axis(0), k);
            }
            flat.make(&pair, true, room);
        }
        // the axes where the data's were, the sources last
        let mut back = vec![0; order.len()];
        for (k, &axis) in order.iter().enumerate() {
            back[axis] = k;
        }
        back.push(order.len());
        Some(out.permuted_axes(IxDyn(&back)))
    }

    /// The lags of two-axis data the correlation fits, into `out`; those of
    /// a trace whose spectrum leaves the normal floats where dascore scales
    /// it are NaN, unless `any` is what is wanted.
    fn make<T: Sample + FftNum>(
        &self,
        x: &ArrayViewD<'_, T>,
        any: bool,
        mut out: ArrayViewMutD<'_, T>,
    ) {
        let n = x.shape()[self.axis];
        let m = self.transformed(n);
        let bins = m / 2 + 1;
        // every trace's spectrum, a row each, scaled to unit energy where asked
        let traces = x.shape()[self.source_axis];
        let mut spectra = laid::<Complex<T>>(
            &if self.axis == 1 {
                vec![traces, bins]
            } else {
                vec![bins, traces]
            },
            &if self.axis == 1 {
                vec![0, 1]
            } else {
                vec![1, 0]
            },
        );
        let forward = RealFftPlanner::<T>::new().plan_fft_forward(m);
        let scratch = forward.get_scratch_len();
        let zero = Complex::new(T::zero(), T::zero());
        let init = || (vec![T::zero(); m], vec![zero; scratch]);
        let order = self.order();
        slices_into(
            x,
            &mut spectra,
            self.axis,
            init,
            |(input, scratch), lane, out| {
                input.fill(T::zero());
                input[..n].copy_from_slice(lane);
                if any && !lane.iter().all(|v| v.is_finite()) {
                    return out.fill(Complex::new(T::nan(), T::nan()));
                }
                (forward.process_with_scratch(input, out, scratch)).expect("the lengths");
                if self.normalize {
                    unit_energy(out, m, order, self.step, any);
                    return;
                }
                // with dascore's step, and without as here
                let top = largest_magnitude(ArrayView1::from(lane));
                if !any
                    && ![self.step, 1.0]
                        .iter()
                        .all(|&step| scaled_fits(top, n, step))
                {
                    out.fill(Complex::new(T::nan(), T::nan()));
                }
            },
        );
        let spectra = spectra.view();
        let spectrum = |t: usize| spectra.index_axis(Axis(1 - self.axis), t);
        let back = RealFftPlanner::<T>::new().plan_fft_inverse(m);
        let norm = T::narrow(self.scale / m as f64);
        let scratch = back.get_scratch_len();
        let init = || (vec![zero; bins], vec![T::zero(); m], vec![zero; scratch]);
        let each = |held: &mut (Vec<Complex<T>>, Vec<T>, Vec<Complex<T>>),
                    t: usize,
                    mut lags: ArrayViewMutD<'_, T>| {
            let (product, lane, scratch) = held;
            let mine = spectrum(t);
            for (j, &s) in self.sources.iter().enumerate() {
                let theirs = spectrum(s);
                for ((p, a), b) in product.iter_mut().zip(&mine).zip(&theirs) {
                    *p = *a * b.conj();
                }
                // the parts a real signal's spectrum has none of
                product[0].im = T::zero();
                if m.is_multiple_of(2) {
                    product[m / 2].im = T::zero();
                }
                (back.process_with_scratch(product, lane, scratch)).expect("the lengths");
                let lane_out = lags.index_axis_mut(Axis(1), j);
                let lane_out = lane_out.into_dimensionality::<Ix1>().expect("a lane");
                centred(lane, lane_out, norm);
            }
        };
        let rows = out.axis_iter_mut(Axis(self.source_axis));
        #[cfg(threaded)]
        if crate::pool::splits(x.len() * self.sources.len()) {
            use rayon::prelude::*;
            crate::pool::install(|| {
                rows.into_par_iter()
                    .enumerate()
                    .for_each_init(init, |held, (t, lags)| each(held, t, lags))
            });
            return;
        }
        let mut held = init();
        for (t, lags) in rows.enumerate() {
            each(&mut held, t, lags);
        }
    }
}

/// The lags where every one is finite: the engine leaves out the step
/// dascore scales each spectrum by, so a product it keeps finite can
/// overflow here; numpy's then.
fn finite<T: Sample>(out: ArrayD<T>) -> Option<ArrayD<T>> {
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Whether dascore's spectrum times `step`, and its products with another
/// of the same scale, stay among the normal floats (or are zero), as the
/// engine, leaving the step out, assumes; else its lags underflow or
/// overflow where the engine's do not, and the spectrum is NaN. Judged
/// from the lane's largest sample `top` of `n`: the spectrum's peak lies
/// between it (Parseval's) and `n` times it.
fn scaled_fits<T: Sample>(top: T, n: usize, step: f64) -> bool {
    let low = top.wide() * step.abs();
    let high = low * n as f64;
    top == T::zero()
        || (T::narrow(low).is_normal()
            && T::narrow(low * low).is_normal()
            && T::narrow(high * high).is_finite())
}

/// The lags of a transform, each times `norm`, into `out` with lag zero in
/// its middle, as dascore rolls them; a lag past the transform's is of no
/// samples, so zero (or NaN, where the lags are).
fn centred<T: Sample>(lane: &[T], mut out: ArrayViewMut1<'_, T>, norm: T) {
    let (m, lags) = (lane.len(), out.len());
    let (zero, before) = (lags / 2, (lags / 2).min(m / 2));
    let after = (lags - zero).min(m - m / 2);
    if before + after < lags {
        out.fill(lane[0] * T::zero());
    }
    let found = lane[m - before..].iter().chain(&lane[..after]);
    let room = out.iter_mut().skip(zero - before);
    room.zip(found).for_each(|(o, v)| *o = *v * norm);
}

/// A one-sided spectrum of a real trace of `m` samples divided by the
/// root of its energy (Parseval's, in float64: the bins but the zeroth and,
/// for even `m`, the last stand for two), as dascore's `_unit_energy`
/// scales it; a trace of no energy left zeros. `order` is numpy's along the
/// spectrum's axis. Where its energy, or what dascore computes it from
/// (the spectrum times `step` in its float, the powers' sum times the step
/// squared, `m` times it), or the unit spectrum and its products times the
/// step and its square, leaves the normal floats, the spectrum is NaN,
/// so the lags are numpy's (`finite`); unless `any` is what is wanted, and
/// the energy is one.
fn unit_energy<T: Sample>(
    spectrum: &mut [Complex<T>],
    m: usize,
    order: Order,
    step: f64,
    any: bool,
) {
    // numpy's magnitude in the spectrum's float, squared in float64, summed
    // in numpy's order of the spectrum's layout
    let power = |c: &Complex<T>| magnitude(*c).wide().powi(2);
    let powers: Vec<f64> = spectrum.iter().map(power).collect();
    let total = sum::lane(ArrayView1::from(&powers[..]), order);
    let mut edges = powers[0];
    if m.is_multiple_of(2) {
        edges += powers[m / 2];
    }
    let energy = (2.0 * total - edges) / m as f64;
    let norm = T::narrow(energy.sqrt());
    let squared = step * step;
    let peak = powers.iter().fold(0.0, |a: f64, &b| a.max(b));
    let theirs = total * squared;
    // dascore's unit spectrum is the engine's times the step, and its
    // products with another the engine's times the step squared
    let unit = (peak / energy).sqrt() * step.abs();
    let fits = (peak == 0.0
        || (T::narrow(peak.sqrt() * step.abs()).is_normal()
            && T::narrow(unit).is_normal()
            && T::narrow(unit * unit).is_normal()))
        && (2.0 * theirs).is_finite()
        && (total == 0.0 || total.is_normal() && theirs.is_normal())
        && (m as f64 * squared).is_normal();
    if !(norm.is_finite() && (fits || any)) {
        spectrum.fill(Complex::new(T::nan(), T::nan()));
        return;
    }
    for c in spectrum.iter_mut() {
        *c = match norm > T::zero() {
            true => Complex::new(c.re / norm, c.im / norm),
            false => Complex::new(T::zero(), T::zero()),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3, Ix3, Ix4};

    #[test]
    fn lags_lie_about_the_middle_of_any_padding() {
        let n = 7;
        let x = Array2::from_shape_fn((2, n), |(t, k)| ((t * 5 + k) as f64 * 1.3).sin());
        // no padding, too little for every lag, just enough, odd, and more
        for (pad, transformed) in [
            ((0, 0), 7),
            ((1, 2), 10),
            ((0, 6), 16),
            ((4, 4), 16),
            ((3, 30), 16),
        ] {
            let length = pad.0 + n + pad.1;
            let op = Lags {
                axis: 1,
                source_axis: 0,
                pad,
                length,
                most: None,
                sources: vec![1],
                normalize: false,
                step: 1.0,
                scale: 1.0,
            };
            assert_eq!(op.transformed(n), transformed);
            let mut holed = x.clone();
            holed[[0, 2]] = f64::NAN;
            let lost = op.correlated_any(&holed.view().into_dyn()).expect("lags");
            assert!(lost.index_axis(Axis(0), 0).iter().all(|v| v.is_nan()));
            let out = op.correlated_any(&x.view().into_dyn()).expect("lags");
            for ((t, lag, _), v) in out.into_dimensionality::<Ix3>().unwrap().indexed_iter() {
                // the trace about the circle the padding makes
                let each = (0..n).filter_map(|at| {
                    let later = (at + lag + length - length / 2) % length;
                    (later < n).then(|| x[[t, later]] * x[[1, at]])
                });
                let want: f64 = each.sum();
                assert!((v - want).abs() < 1e-14, "{pad:?} {t} {lag}: {v} {want}");
            }
        }
    }

    #[test]
    fn the_lags_kept_are_those_of_all() {
        for (n, padded) in [(7, 13), (7, 16), (8, 15), (1, 1), (6, 8)] {
            let x = Array2::from_shape_fn((3, n), |(t, k)| ((t * 5 + k) as f64 * 1.3).sin());
            let x = x.into_dyn();
            for (normalize, most) in (0..2 * n + 3).flat_map(|k| [(false, k), (true, k)]) {
                let kept = Lags {
                    axis: 1,
                    source_axis: 0,
                    pad: (0, padded - n),
                    length: padded,
                    most: Some(most),
                    sources: vec![0, 2],
                    normalize,
                    step: 1.0,
                    scale: 1.0,
                };
                let all = Lags {
                    most: None,
                    ..kept.clone()
                };
                let want = all.correlated_any(&x.view()).expect("lags");
                let got = kept.correlated_any(&x.view()).expect("lags");
                assert_eq!(got.shape(), kept.shape(x.shape()));
                // zero lag stays in the middle
                let first = padded / 2 - got.shape()[1] / 2;
                for ((t, lag, s), v) in got.into_dimensionality::<Ix3>().unwrap().indexed_iter() {
                    let far = (v - want[[t, first + lag, s]]).abs();
                    assert!(far < 1e-14, "{n} {padded} {most} {lag}: {far}");
                }
            }
        }
        let op = |most| Lags {
            axis: 1,
            source_axis: 0,
            pad: (0, 1000),
            length: 2000,
            most,
            sources: vec![0],
            normalize: true,
            step: 1.0,
            scale: 1.0,
        };
        assert_eq!(op(Some(10)).transformed(1000), transform_length(1010));
        assert_eq!(op(None).transformed(1000), transform_length(1999));
    }

    #[test]
    fn products_past_the_normal_floats_are_numpys() {
        // energies, then products, subnormal but for dascore's step
        let op = |normalize, step| Lags {
            axis: 1,
            source_axis: 0,
            pad: (0, 1),
            length: 3,
            most: None,
            sources: vec![0],
            normalize,
            step,
            scale: 1.0,
        };
        let small = Array2::from_elem((2, 2), 2f64.powi(-538)).into_dyn();
        assert!(op(true, 2f64.powi(30)).correlated(&small.view()).is_none());
        let small = Array2::from_elem((2, 2), 2f32.powi(-75)).into_dyn();
        assert!(op(false, 8192.0).correlated(&small.view()).is_none());
    }

    #[test]
    fn each_pair_of_axes_is_correlated_apart() {
        let (shots, traces, n) = (2, 3, 5);
        let value = |(s, t, k): (usize, usize, usize)| ((s * 31 + t * 7 + k) as f64 * 1.3).sin();
        let x = Array3::from_shape_fn((shots, traces, n), value);
        // the lags along the first axis, the sources along the last
        let turned = x.view().permuted_axes([2, 0, 1]).into_dyn();
        let op = Lags {
            axis: 0,
            source_axis: 2,
            pad: (0, 5),
            length: 10,
            most: None,
            sources: vec![2, 0],
            normalize: false,
            step: 1.0,
            scale: 1.0,
        };
        let out = op.correlated_any(&turned).expect("lags");
        assert_eq!(out.shape(), [10, shots, traces, 2]);
        for ((lag, s, t, k), v) in out.into_dimensionality::<Ix4>().unwrap().indexed_iter() {
            let (source, shift) = (op.sources[k], lag as isize - 5);
            let each = (0..n).filter_map(|at| {
                let later = usize::try_from(at as isize + shift)
                    .ok()
                    .filter(|l| *l < n)?;
                Some(x[[s, t, later]] * x[[s, source, at]])
            });
            let want: f64 = each.sum();
            assert!((v - want).abs() < 1e-14, "{lag} {s} {t} {k}: {v} {want}");
        }

        // a trace not finite is NaN alone, unless it is a source
        let mut holed = turned.to_owned();
        holed[[3, 1, 1]] = f64::NAN;
        let out = op.correlated_any(&holed.view()).expect("lags");
        let lost = out.map(|v| v.is_nan());
        for ((_, s, t, _), lost) in lost.into_dimensionality::<Ix4>().unwrap().indexed_iter() {
            assert_eq!(*lost, (s, t) == (1, 1));
        }
        let far = Lags {
            sources: vec![3],
            ..op
        };
        assert!(far.correlated_any(&turned).is_none());
    }
}
