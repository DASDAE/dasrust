//! dascore's `correlate` of real data with sources among its own traces, in
//! the frequency domain (realfft): each trace padded and transformed once,
//! scaled to unit energy where asked (`normalize`), its spectrum times each
//! source's conjugate, transformed back, the lags rolled so zero lag is
//! central; the sources along a new last axis. dascore scales the spectra
//! by the step and divides it out again (`undo_weighting`); the engine
//! leaves both out, scaling by the step only where dascore keeps it. Within
//! a bound (`docs/deviations.md`): the FFTs' rounding times the energies.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, Ix1};
use realfft::num_complex::Complex;
use realfft::{FftNum, RealFftPlanner};

use super::describe::magnitude;
use super::lanes::{Sample, all_finite, laid};
use super::ops::largest_magnitude;
use super::spectral::in_blocks;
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
    /// The length transformed, forward and back: the padded trace's.
    pub length: usize,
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
    /// The length transformed: the padded trace's.
    fn size(&self, n: usize) -> usize {
        self.pad.0 + n + self.pad.1
    }

    /// Whether it runs on data of `shape`: two axes, the sources inside.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let two = shape.len() == 2 && self.axis != self.source_axis && self.axis < 2;
        two && self.source_axis < 2
            && shape[self.axis] > 0
            && self.size(shape[self.axis]) == self.length
            && !self.sources.is_empty()
            && self.sources.iter().all(|&s| s < shape[self.source_axis])
    }

    /// The shape of the lags of data of `shape`: the axis padded, the
    /// sources last.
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
        let (n, m) = (x.shape()[self.axis], self.size(x.shape()[self.axis]));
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
        // dascore's spectra lie C-ordered, the axis last or first
        let order = match self.axis == 1 {
            true => Order::Pairwise,
            false => Order::InOrder,
        };
        in_blocks(
            x,
            &mut spectra,
            self.axis,
            init,
            |(input, scratch), lane, out| {
                input.fill(T::zero());
                input[self.pad.0..self.pad.0 + n].copy_from_slice(lane);
                (forward.process_with_scratch(input, out, scratch)).expect("the lengths");
                if self.normalize {
                    unit_energy(out, m, order, self.step);
                } else if !scaled_fits(largest_magnitude(ArrayView1::from(lane)), n, self.step) {
                    out.fill(Complex::new(T::nan(), T::nan()));
                }
            },
        );
        let spectra = spectra.view();
        let spectrum = |t: usize| spectra.index_axis(Axis(1 - self.axis), t);
        let back = RealFftPlanner::<T>::new().plan_fft_inverse(m);
        let mut out = laid::<T>(&self.shape(x.shape()), &[0, 1, 2]);
        let norm = T::narrow(self.scale / m as f64);
        let shift = m / 2;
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
                rolled(lane, lane_out, shift, norm);
            }
        };
        let rows = out.axis_iter_mut(Axis(self.source_axis));
        #[cfg(not(target_family = "wasm"))]
        if crate::pool::splits(x.len() * self.sources.len()) {
            use rayon::prelude::*;
            crate::pool::install(|| {
                rows.into_par_iter()
                    .enumerate()
                    .for_each_init(init, |held, (t, lags)| each(held, t, lags))
            });
            return finite(out);
        }
        let mut held = init();
        for (t, lags) in rows.enumerate() {
            each(&mut held, t, lags);
        }
        finite(out)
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

/// `lane` times `norm` into `out`, rolled `shift` samples on (numpy's
/// `roll`: sample i lands at i + shift, wrapped).
fn rolled<T: Sample>(lane: &[T], mut out: ArrayViewMut1<'_, T>, shift: usize, norm: T) {
    let m = lane.len();
    for (i, v) in lane.iter().enumerate() {
        out[(i + shift) % m] = *v * norm;
    }
}

/// A one-sided spectrum of a real trace of `m` samples divided by the
/// root of its energy (Parseval's, in float64: the bins but the zeroth and,
/// for even `m`, the last stand for two), as dascore's `_unit_energy`
/// scales it; a trace of no energy left zeros. `order` is numpy's along the
/// spectrum's axis. Where its energy, or what dascore computes it from
/// (the spectrum times `step` in its float, the powers' sum times the step
/// squared, `m` times it), or the unit spectrum and its products times the
/// step and its square, leaves the normal floats, the spectrum is NaN,
/// so the lags are numpy's (`finite`).
fn unit_energy<T: Sample>(spectrum: &mut [Complex<T>], m: usize, order: Order, step: f64) {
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
        && (total == 0.0 || theirs.is_normal())
        && (m as f64 * squared).is_normal();
    if !(norm.is_finite() && fits) {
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
