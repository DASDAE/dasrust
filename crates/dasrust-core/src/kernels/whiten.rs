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
        let whole = !x.is_empty() && self.fits(x.shape()[axis]) && all_finite(x);
        whole.then(|| self.make(x, axis, false))?
    }

    /// Each lane whitened whatever the samples hold: one whose samples or
    /// amplitudes are not all finite, or are all zero, is NaN, and counts for
    /// no other's floor. A bin whose smoothed amplitude is zero is zero;
    /// unsmoothed, one of zero is given a phase of nought or a half turn, as
    /// its sign tells.
    pub fn whitened_any<T: Sample + FftNum>(
        &self,
        x: &ArrayViewD<'_, T>,
        axis: usize,
    ) -> Option<ArrayD<T>> {
        let fits = !x.is_empty() && self.fits(x.shape()[axis]);
        fits.then(|| self.make(x, axis, true))?
    }

    /// Each lane of an array the plan fits whitened; None where one cannot
    /// be, unless `any` is what is wanted, and that lane NaN.
    fn make<T: Sample + FftNum>(
        &self,
        x: &ArrayViewD<'_, T>,
        axis: usize,
        any: bool,
    ) -> Option<ArrayD<T>> {
        let m = self.padded(x.shape()[axis]);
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
        let finite = |v: &T| v.is_finite();
        if let (Some(water), Some(window)) = (self.water, self.window) {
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
                let top = b.smoothed(window);
                if any && !b.amplitude.iter().all(finite) {
                    return out.fill(Complex::new(T::nan(), T::nan()));
                }
                out.copy_from_slice(&b.half);
                // non-negative floats order as their bits do
                largest.fetch_max(top.wide().to_bits(), Relaxed);
            });
            let largest = T::narrow(f64::from_bits(largest.into_inner()));
            let floor = Some(T::narrow(water) * largest);
            slices_into(&spectra.view(), &mut out, axis, init, |b, lane, out| {
                b.half.copy_from_slice(lane);
                if !b.finish(&*back, self, (floor, any), out) {
                    declined.store(true, Relaxed);
                    out.fill(T::nan());
                }
            });
        } else {
            slices_into(x, &mut out, axis, init, |b, lane, out| {
                let normal = b.transform(&*forward, self.pad.0, lane, self.step);
                if !(normal || any) || !b.finish(&*back, self, (None, any), out) {
                    declined.store(true, Relaxed);
                    out.fill(T::nan());
                }
            });
        }
        (any || !declined.into_inner()).then_some(out)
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
    /// the bin's gain, transformed back, the span kept; false where a bin is
    /// not finite, a smoothed amplitude is zero, or, unsmoothed, a bin is:
    /// every one, where `any` is what is wanted, and a bin of a smoothed
    /// amplitude of zero is zero.
    fn finish(
        &mut self,
        back: &dyn realfft::ComplexToReal<T>,
        plan: &Whitening,
        (floor, any): (Option<T>, bool),
        out: &mut [T],
    ) -> bool {
        let finite = |z: &Complex<T>| z.re.is_finite() && z.im.is_finite();
        if !self.half.iter().all(finite) {
            return false;
        }
        if let Some(window) = plan.window {
            self.smoothed(window);
            if let Some(floor) = floor {
                self.smooth.iter_mut().for_each(|s| *s = s.max(floor));
            }
            let zero = |s: &T| *s == T::zero();
            if self.smooth.iter().all(zero) || !any && self.smooth.iter().any(zero) {
                return false;
            }
        }
        let mut dead = plan.window.is_none();
        for (k, z) in self.half.iter_mut().enumerate() {
            let a = magnitude(*z);
            dead &= a == T::zero();
            // unsmoothed, a zero bin's phase is the angle of its signed
            // parts, which the FFT's own rounding decides: numpy's then,
            // unless any will do
            let phase = match a > T::zero() {
                true => Complex::new(z.re / a, z.im / a),
                false if plan.window.is_none() && !any => return false,
                false if plan.window.is_none() => Complex::new(z.re.signum(), T::zero()),
                false => Complex::new(T::zero(), T::zero()),
            };
            let gain = match plan.window {
                Some(_) if self.smooth[k] == T::zero() => T::zero(),
                Some(_) => a / self.smooth[k],
                None => T::one(),
            };
            let gain = match &plan.env {
                Some(env) => gain * T::narrow(env[k]),
                None => gain,
            };
            *z = Complex::new(phase.re * gain, phase.im * gain);
        }
        if dead {
            return false;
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

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Axis};

    #[test]
    fn a_trace_that_cannot_be_whitened_is_nan_alone() {
        let n = 32;
        let x = Array2::from_shape_fn((4, n), |(t, k)| ((t * 5 + k * k) as f64 * 1.3).sin());
        let mut holed = x.clone();
        holed.row_mut(1).fill(0.0);
        holed[[2, 7]] = f64::INFINITY;
        for (window, water) in [(None, None), (Some(3), None), (Some(3), Some(0.05))] {
            let op = Whitening {
                pad: (0, 0),
                size: n,
                keep: (0, n),
                window,
                water,
                env: None,
                step: 0.5,
            };
            assert!(op.whitened(&holed.view().into_dyn(), 1).is_none());
            let got = op.whitened_any(&holed.view().into_dyn(), 1).expect("lanes");
            let whole = x.select(Axis(0), &[0, 3]).into_dyn();
            let want = op.whitened(&whole.view(), 1).expect("lanes");
            for (at, row) in [(0, 0), (3, 1)] {
                assert_eq!(got.index_axis(Axis(0), at), want.index_axis(Axis(0), row));
            }
            assert!(got.index_axis(Axis(0), 2).iter().all(|v| v.is_nan()));
            // the water level of the others divides nothing
            let dead = got.index_axis(Axis(0), 1);
            let lifted = water.is_some();
            assert!((dead.iter()).all(|v| if lifted { *v == 0.0 } else { v.is_nan() }));
        }
    }
}
