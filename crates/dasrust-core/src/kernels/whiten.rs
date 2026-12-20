//! dascore's `whiten` of real data along one axis, as its numpy kernel
//! computes it: each lane's one-sided spectrum (realfft), its amplitudes
//! divided by their smoothing (scipy's `uniform_filter1d` in the wrap mode)
//! floored at a fraction of the whole array's largest smoothing, or unit
//! amplitudes; the phases kept; a taper of frequencies; the inverse to the
//! padded length, trimmed, divided by the step as dascore's inverse divides
//! (the whitening keeps none of the scale the transform's step gave the
//! spectrum, so the step it multiplied by is left out). Within a bound
//! (`docs/deviations.md`): the FFTs' rounding divided by each bin's
//! smoothed amplitude.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use ndarray::{ArrayD, ArrayViewD};
use realfft::num_complex::Complex;
use realfft::{FftNum, RealFftPlanner};

use super::lanes::{Sample, all_finite, laid, slices_into};
use super::spectral::magnitude;

/// dascore's whitening plan for lanes of `n` samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Whitening {
    /// Zeros before and after each lane (dascore's `Pad` to a fast length).
    pub pad: (usize, usize),
    /// The length transformed, forward and back: the padded lane's.
    pub size: usize,
    /// The span of the inverse kept: the lane, trimmed of the padding.
    pub keep: (usize, usize),
    /// The smoothing's length in bins; None for unit amplitudes.
    pub window: Option<usize>,
    /// The floor of the smoothing, a fraction of the whole array's largest.
    pub water: Option<f64>,
    /// A gain per bin (`taper_range` of frequencies), in the spectrum's float.
    pub env: Option<Vec<f64>>,
    /// The step the inverse divides by: the whitened spectrum keeps none of
    /// the scale the transform's step gave it.
    pub step: f64,
}

impl Whitening {
    /// The padded length a lane of `n` samples is transformed at.
    fn padded(&self, n: usize) -> usize {
        self.pad.0 + n + self.pad.1
    }

    /// Whether it runs on lanes of `n` samples: the span kept within the
    /// padded length, the window and the gains of its bins.
    pub fn fits(&self, n: usize) -> bool {
        let m = self.padded(n);
        let bins = m / 2 + 1;
        let window = self.window.is_none_or(|w| w > 0 && w < bins);
        let env = self.env.as_ref().is_none_or(|e| e.len() == bins);
        let water = self.water.is_none_or(|w| (0.0..=1.0).contains(&w));
        let kept = self.keep.0 < self.keep.1 && self.keep.1 <= m;
        n > 0 && m == self.size && kept && window && env && water
    }

    /// The samples a lane keeps.
    pub fn length(&self) -> usize {
        self.keep.1 - self.keep.0
    }

    /// Each lane of `x` along `axis` whitened, laid out C-ordered; None
    /// where a sample is not finite, or a smoothed amplitude is zero (numpy
    /// divides by it, and warns).
    pub fn whitened<T: Sample + FftNum>(
        &self,
        x: &ArrayViewD<'_, T>,
        axis: usize,
    ) -> Option<ArrayD<T>> {
        let n = x.shape()[axis];
        if x.is_empty() || !self.fits(n) || !all_finite(x) {
            return None;
        }
        let m = self.padded(n);
        let bins = m / 2 + 1;
        let forward = RealFftPlanner::<T>::new().plan_fft_forward(m);
        let back = RealFftPlanner::<T>::new().plan_fft_inverse(m);
        let need = forward.get_scratch_len().max(back.get_scratch_len());
        let init = || Lane::new(m, bins, need);
        let c_order = |shape: &[usize]| -> Vec<usize> { (0..shape.len()).collect() };
        let mut shape = x.shape().to_vec();
        shape[axis] = self.length();
        let mut out = laid::<T>(&shape, &c_order(&shape));
        let declined = AtomicBool::new(false);
        let floor = match self.water {
            None => None,
            Some(water) => {
                // the spectra first, for the whole array's largest smoothing
                let mut spectra_shape = x.shape().to_vec();
                spectra_shape[axis] = bins;
                let order = c_order(&spectra_shape);
                let mut spectra = laid::<Complex<T>>(&spectra_shape, &order);
                let largest = AtomicU64::new(0);
                slices_into(x, &mut spectra, axis, init, |b, lane, out| {
                    if !b.transform(&*forward, self.pad.0, lane, self.step) {
                        declined.store(true, Relaxed);
                    }
                    out.copy_from_slice(&b.half);
                    if let Some(w) = self.window {
                        let top = b.smoothed(w);
                        // non-negative floats order as their bits do
                        largest.fetch_max(top.wide().to_bits(), Relaxed);
                    }
                });
                let largest = T::narrow(f64::from_bits(largest.into_inner()));
                let floor = T::narrow(water) * largest;
                slices_into(&spectra.view(), &mut out, axis, init, |b, lane, out| {
                    b.half.copy_from_slice(lane);
                    if !b.finish(&*back, self, Some(floor), out) {
                        declined.store(true, Relaxed);
                    }
                });
                return (!declined.into_inner()).then_some(out);
            }
        };
        slices_into(x, &mut out, axis, init, |b, lane, out| {
            if !b.transform(&*forward, self.pad.0, lane, self.step)
                || !b.finish(&*back, self, floor, out)
            {
                declined.store(true, Relaxed);
            }
        });
        (!declined.into_inner()).then_some(out)
    }
}

/// What a task whitens a lane in, made once and reused lane after lane.
struct Lane<T: Sample> {
    input: Vec<T>,
    half: Vec<Complex<T>>,
    amplitude: Vec<T>,
    smooth: Vec<T>,
    scratch: Vec<Complex<T>>,
}

impl<T: Sample + FftNum> Lane<T> {
    fn new(m: usize, bins: usize, scratch: usize) -> Lane<T> {
        let zero = Complex::new(T::zero(), T::zero());
        Lane {
            input: vec![T::zero(); m],
            half: vec![zero; bins],
            amplitude: vec![T::zero(); bins],
            smooth: vec![T::zero(); bins],
            scratch: vec![zero; scratch],
        }
    }

    /// The lane's one-sided spectrum into `half`, padded with zeros;
    /// false where dascore's spectrum, times the step, would leave the
    /// normal floats (its largest bin within a mantissa of the smallest
    /// normal, or near the largest), whose rounding the engine, leaving the
    /// step out, would not follow.
    fn transform(
        &mut self,
        forward: &dyn realfft::RealToComplex<T>,
        before: usize,
        lane: &[T],
        step: f64,
    ) -> bool {
        let n = lane.len();
        self.input.fill(T::zero());
        self.input[before..before + n].copy_from_slice(lane);
        (forward.process_with_scratch(&mut self.input, &mut self.half, &mut self.scratch))
            .expect("the lengths");
        let top = (self.half.iter()).fold(0.0f64, |a, z| a.max(magnitude(*z).wide()));
        let scaled = top * step.abs();
        let (least, most) = (T::min_positive_value().wide(), T::max_value().wide());
        scaled == 0.0 || (scaled >= least / T::epsilon().wide() && scaled <= most / 16.0)
    }

    /// `half`'s amplitudes smoothed over `window` bins into `smooth`, as
    /// scipy's `uniform_filter1d` in the wrap mode makes them: a running sum
    /// in float64 over the bins wrapped around, each output the sum over the
    /// window's length, in the data's float. Its largest.
    fn smoothed(&mut self, window: usize) -> T {
        let bins = self.half.len();
        for (a, z) in self.amplitude.iter_mut().zip(&self.half) {
            *a = magnitude(*z);
        }
        let before = window / 2;
        let at = |l: usize| self.amplitude[(l + bins - before) % bins].wide();
        let mut sum = (0..window).fold(0.0, |s, l| s + at(l));
        let length = window as f64;
        let mut top = T::zero();
        self.smooth[0] = T::narrow(sum / length);
        for (l, smooth) in self.smooth[..bins].iter_mut().enumerate().skip(1) {
            sum += at(l + window - 1) - at(l - 1);
            *smooth = T::narrow(sum / length);
        }
        for s in &self.smooth {
            top = top.max(*s);
        }
        top
    }

    /// The whitened lane from `half` into `out`: each bin's phase, times its
    /// amplitude over its smoothing (floored) where there is a window, times
    /// the bin's gain, transformed back, the span kept; false where a
    /// smoothed amplitude is zero, or, unsmoothed, a bin is.
    fn finish(
        &mut self,
        back: &dyn realfft::ComplexToReal<T>,
        plan: &Whitening,
        floor: Option<T>,
        out: &mut [T],
    ) -> bool {
        if let Some(window) = plan.window {
            self.smoothed(window);
            if let Some(floor) = floor {
                self.smooth.iter_mut().for_each(|s| *s = s.max(floor));
            }
            if self.smooth.contains(&T::zero()) {
                return false;
            }
        }
        for (k, z) in self.half.iter_mut().enumerate() {
            let a = magnitude(*z);
            // unsmoothed, a zero bin's phase is the angle of its signed
            // parts, which the FFT's own rounding decides: numpy's then
            let phase = match a > T::zero() {
                true => Complex::new(z.re / a, z.im / a),
                false if plan.window.is_none() => return false,
                false => Complex::new(T::zero(), T::zero()),
            };
            let gain = match plan.window {
                Some(_) => a / self.smooth[k],
                None => T::one(),
            };
            let gain = match &plan.env {
                Some(env) => gain * T::narrow(env[k]),
                None => gain,
            };
            *z = Complex::new(phase.re * gain, phase.im * gain);
        }
        // the parts a real signal's spectrum has none of, ignored as scipy
        // ignores them
        let m = self.input.len();
        self.half[0].im = T::zero();
        if m.is_multiple_of(2) {
            self.half[m / 2].im = T::zero();
        }
        (back.process_with_scratch(&mut self.half, &mut self.input, &mut self.scratch))
            .expect("the lengths");
        let norm = T::narrow(1.0 / (m as f64 * plan.step));
        for (o, v) in out.iter_mut().zip(&self.input[plan.keep.0..plan.keep.1]) {
            *o = *v * norm;
        }
        true
    }
}
