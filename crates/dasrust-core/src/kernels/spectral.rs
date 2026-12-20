//! Transforms along one axis through realfft and rustfft: dascore's `dft`
//! and `idft` of one axis, the analytic signal (`hilbert`) and its
//! magnitude (`envelope`), and scipy's FFT `resample`. dascore plans each
//! (`get_metadata`: its `Pad`, the scale, the trim, the new length); the
//! engine transforms each lane, on the pool, and lays the result out as
//! scipy does: C order, the resampled axis innermost. rustfft and
//! scipy's pocketfft split a transform into different butterflies, so the
//! two agree within a bound (`docs/deviations.md`), not bit for bit.

use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis};
use realfft::num_complex::Complex;
use realfft::num_traits::Zero;
use realfft::{FftNum, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use super::dense::Dense;
use super::interpolate::Linear;
use super::lanes::{
    Sample, all_below, all_finite, complex_dense_of, dense_of, finite, laid, narrowed, view,
};
use super::ops::Float;
use super::whiten::Whitening;

/// A transform along one axis.
#[derive(Clone, Debug, PartialEq)]
pub enum Spectral {
    /// The analytic signal (`hilbert`), complex.
    Hilbert,
    /// The analytic signal's magnitude (`envelope`).
    Envelope,
    /// dascore's `dft` of one axis: `pad` zeros before and after, the
    /// transform (one-sided where `real`) times `step`, centred where
    /// two-sided.
    Dft {
        pad: (usize, usize),
        real: bool,
        step: f64,
    },
    /// dascore's `idft` of one axis: the spectrum divided by `step`,
    /// uncentred where two-sided, transformed back to `size` samples
    /// (scipy's default where None), of which `keep` stay (all where None).
    Idft {
        real: bool,
        step: f64,
        size: Option<usize>,
        keep: Option<(usize, usize)>,
    },
    /// scipy's `resample` of real data to `num` samples (its real path, no
    /// window), then interpolated linearly where dascore's new step is not
    /// exact (`then`).
    Resample { num: usize, then: Option<Linear> },
    /// dascore's `whiten` of real data (`kernels::whiten`).
    Whiten(Whitening),
}

impl Spectral {
    /// Whether it runs along `axis` of data of `shape` and `float`: real
    /// data forward, a spectrum back, to a length it keeps some of. A
    /// one-sided float32 spectrum, and a float32 spectrum along any axis but
    /// the last, are scipy's: its FFTs run eight float32 lanes in a vector,
    /// rustfft one lane at a time, and there the engine's was no quicker at
    /// one thread (1.00-1.10 of scipy's).
    pub fn accepts(&self, axis: usize, shape: &[usize], float: Float) -> bool {
        let n = shape[axis];
        // float32 along any axis but the last is scipy's, as a spectrum is
        // (1.09-1.11 of its time at one thread)
        if let Spectral::Resample { num, .. } = self {
            let scipys = float == Float::F32 && axis + 1 != shape.len();
            return n > 0 && *num > 0 && !float.is_complex() && self.placed(axis) && !scipys;
        }
        if let Spectral::Whiten(whitening) = self {
            return !float.is_complex() && whitening.fits(n);
        }
        let back = matches!(self, Spectral::Idft { .. });
        let scipys = float == Float::F32
            && matches!(self, Spectral::Dft { real, .. } if *real || axis + 1 != shape.len());
        n > 0 && back == float.is_complex() && !scipys && self.span(n).is_some()
    }

    /// Whether what interpolates the samples made along `axis` takes them.
    fn placed(&self, axis: usize) -> bool {
        match self {
            Spectral::Resample {
                num,
                then: Some(linear),
            } => linear.axis == axis && linear.knots() == *num,
            _ => true,
        }
    }

    /// The float it makes of data of `float`.
    pub fn float_out(&self, float: Float) -> Float {
        match self {
            Spectral::Envelope | Spectral::Whiten(_) => float,
            Spectral::Hilbert | Spectral::Dft { .. } => float.complex(),
            Spectral::Idft { real: true, .. } => float.real(),
            Spectral::Idft { real: false, .. } => float,
            Spectral::Resample { .. } => float,
        }
    }

    /// The length a lane of `n` samples becomes.
    pub fn length(&self, n: usize) -> usize {
        if let Spectral::Resample { num, then } = self {
            return then.as_ref().map_or(*num, |l| l.len());
        }
        if let Spectral::Whiten(whitening) = self {
            return whitening.length();
        }
        match self.span(n) {
            Some((start, stop)) => stop - start,
            None => n,
        }
    }

    /// The samples a transform of a lane of `n` reaches, and its scale.
    fn reach(&self, n: usize) -> (usize, f64) {
        match self {
            Spectral::Dft { pad, step, .. } => (pad.0 + n + pad.1, *step),
            Spectral::Resample { num, .. } => (n.max(*num), 1.0),
            _ => (n, 1.0),
        }
    }

    /// The samples a lane of `n` is transformed to, and the span of them
    /// kept; None where they are none (scipy refuses those).
    fn span(&self, n: usize) -> Option<(usize, usize)> {
        let (made, keep) = match self {
            Spectral::Hilbert | Spectral::Envelope => (n, None),
            Spectral::Dft { pad, real, .. } => {
                let m = pad.0 + n + pad.1;
                (if *real { m / 2 + 1 } else { m }, None)
            }
            Spectral::Idft {
                real, size, keep, ..
            } => {
                let default = if *real { 2 * n.saturating_sub(1) } else { n };
                (size.unwrap_or(default), *keep)
            }
            Spectral::Resample { num, .. } => (*num, None),
            Spectral::Whiten(whitening) => (n, Some(whitening.keep)),
        };
        let (start, stop) = keep.unwrap_or((0, made));
        (made > 0 && start < stop && stop <= made).then_some((start, stop))
    }

    /// Each lane of `input`, of `float`, along `axis` transformed; None
    /// where the engine declines it (samples not finite, a lane it does not
    /// fit, bytes not of the float).
    pub fn run(&self, input: &Dense, axis: usize, float: Float) -> Option<Dense> {
        if axis >= input.ndim() || !self.accepts(axis, input.shape(), float) {
            return None;
        }
        match float {
            Float::F32 => self.forward(&view::<f32>(input)?, axis, false),
            Float::F64 => self.forward(&view::<f64>(input)?, axis, false),
            Float::C64 => self.inverse(&view::<Complex<f32>>(input)?, axis, false),
            Float::C128 => self.inverse(&view::<Complex<f64>>(input)?, axis, false),
        }
    }

    /// `run` of what it leaves to scipy too, for a caller with none: a
    /// lane holding NaN or an infinity, which comes out NaN, single
    /// precision in any layout, and the transform forward of complex
    /// samples. None where there is no sample, a lane's length is one the
    /// transform does not take, or the samples are not `float`'s to
    /// transform this way.
    pub fn run_any(&self, input: &Dense, axis: usize, float: Float) -> Option<Dense> {
        self.span(*input.shape().get(axis)?)?;
        if !self.placed(axis) {
            return None;
        }
        match (self, float) {
            (Spectral::Dft { real: false, .. }, Float::C64) => {
                self.spectrum(&view::<Complex<f32>>(input)?, axis)
            }
            (Spectral::Dft { real: false, .. }, Float::C128) => {
                self.spectrum(&view::<Complex<f64>>(input)?, axis)
            }
            (_, Float::F32) => self.forward(&view::<f32>(input)?, axis, true),
            (_, Float::F64) => self.forward(&view::<f64>(input)?, axis, true),
            (_, Float::C64) => self.inverse(&view::<Complex<f32>>(input)?, axis, true),
            (_, Float::C128) => self.inverse(&view::<Complex<f64>>(input)?, axis, true),
        }
    }

    /// dascore's `dft` of one axis of complex samples, two-sided.
    fn spectrum<T: Sample + FftNum + Blank>(
        &self,
        x: &ArrayViewD<'_, Complex<T>>,
        axis: usize,
    ) -> Option<Dense> {
        let Spectral::Dft { pad, step, .. } = self else {
            return None;
        };
        if x.is_empty() {
            return None;
        }
        let n = x.shape()[axis];
        let m = pad.0 + n + pad.1;
        let mut shape = x.shape().to_vec();
        shape[axis] = m;
        let c_order: Vec<usize> = (0..shape.len()).collect();
        let (zero, step) = (Complex::new(T::zero(), T::zero()), T::narrow(*step));
        let any = true;
        let forward = FftPlanner::<T>::new().plan_fft_forward(m);
        let init = || Buffers::new(0, 0, m, forward.get_inplace_scratch_len());
        let mut out = laid::<Complex<T>>(&shape, &c_order);
        each_lane(x, &mut out, axis, any, init, |b, lane, out| {
            b.full.fill(zero);
            b.full[pad.0..pad.0 + n].copy_from_slice(lane);
            forward.process_with_scratch(&mut b.full, &mut b.scratch);
            for (k, c) in b.full.iter().enumerate() {
                out[(k + m / 2) % m] = Complex::new(c.re * step, c.im * step);
            }
        });
        Some(complex_dense_of(out))
    }

    /// A transform of real data: the analytic signal, its magnitude, or a
    /// spectrum; of samples not finite only where `any`.
    fn forward<T: Sample + FftNum + Blank>(
        &self,
        x: &ArrayViewD<'_, T>,
        axis: usize,
        any: bool,
    ) -> Option<Dense> {
        if let Spectral::Whiten(whitening) = self {
            return whitening.whitened(x, axis).map(dense_of);
        }
        if x.is_empty() {
            return None;
        }
        let n = x.shape()[axis];
        // samples far below the largest float cannot overflow on the way;
        // only others are checked finite, and their transforms too
        let small = any || all_below(x, limit::<T>(self.reach(n)));
        if !small && !all_finite(x) {
            return None;
        }
        if let Spectral::Resample { num, then } = self {
            // an FFT that overflowed is scipy's, which keeps it finite
            let made = Some(resampled(x, axis, *num)).filter(|m| all_finite(&m.view()))?;
            return match then {
                Some(linear) => linear.interpolated(&made.view()).map(narrowed::<T>),
                None => Some(dense_of(made)),
            };
        }
        let mut shape = x.shape().to_vec();
        shape[axis] = self.length(n);
        let c_order: Vec<usize> = (0..shape.len()).collect();
        let past = Past::new(!small);
        match self {
            Spectral::Hilbert | Spectral::Envelope => {
                let forward = RealFftPlanner::<T>::new().plan_fft_forward(n);
                let back = FftPlanner::<T>::new().plan_fft_inverse(n);
                let need = forward
                    .get_scratch_len()
                    .max(back.get_inplace_scratch_len());
                let init = || Buffers::new(n, n / 2 + 1, n, need);
                let norm = T::narrow(1.0 / n as f64);
                if *self == Spectral::Envelope {
                    let mut out = laid::<T>(&shape, &c_order);
                    each_lane(x, &mut out, axis, any, init, |b, lane, out| {
                        analytic(&*forward, &*back, b, lane);
                        for (o, v) in out.iter_mut().zip(&b.full) {
                            *o = magnitude(*v * norm);
                        }
                        past.real(out);
                    });
                    return past.kept(out).map(dense_of);
                }
                let mut out = laid::<Complex<T>>(&shape, &c_order);
                each_lane(x, &mut out, axis, any, init, |b, lane, out| {
                    analytic(&*forward, &*back, b, lane);
                    for (o, v) in out.iter_mut().zip(&b.full) {
                        *o = *v * norm;
                    }
                    past.complex(out);
                });
                past.kept(out).map(complex_dense_of)
            }
            Spectral::Dft { pad, real, step } => {
                let m = pad.0 + n + pad.1;
                let forward = RealFftPlanner::<T>::new().plan_fft_forward(m);
                let step = T::narrow(*step);
                let init = || Buffers::new(m, m / 2 + 1, 0, forward.get_scratch_len());
                let mut out = laid::<Complex<T>>(&shape, &c_order);
                each_lane(x, &mut out, axis, any, init, |b, lane, out| {
                    let Buffers {
                        input,
                        half,
                        scratch,
                        ..
                    } = b;
                    input[..pad.0].fill(T::zero());
                    input[pad.0 + n..].fill(T::zero());
                    input[pad.0..pad.0 + n].copy_from_slice(lane);
                    // scaled by the step once transformed, as scipy scales it
                    // (before, a product could fall below the floats)
                    let scaled = |c: Complex<T>| Complex::new(c.re * step, c.im * step);
                    // one-sided, straight into the lane
                    if *real {
                        (forward.process_with_scratch(input, out, scratch)).expect("the lengths");
                        out.iter_mut().for_each(|c| *c = scaled(*c));
                        past.complex(out);
                        return;
                    }
                    (forward.process_with_scratch(input, half, scratch)).expect("the lengths");
                    // the other half the first's conjugates, as scipy fills
                    // a real input's, then centred
                    for k in 0..m {
                        let c = half.get(k).copied().unwrap_or_else(|| half[m - k].conj());
                        out[(k + m / 2) % m] = scaled(c);
                    }
                    past.complex(out);
                });
                past.kept(out).map(complex_dense_of)
            }
            Spectral::Idft { .. } | Spectral::Resample { .. } | Spectral::Whiten(_) => None,
        }
    }

    /// The inverse of a spectrum, real or complex, trimmed; of one not
    /// finite only where `any`.
    fn inverse<T: Sample + FftNum + Blank>(
        &self,
        x: &ArrayViewD<'_, Complex<T>>,
        axis: usize,
        any: bool,
    ) -> Option<Dense> {
        let Spectral::Idft { real, step, .. } = self else {
            return None;
        };
        if x.is_empty() {
            return None;
        }
        let n = x.shape()[axis];
        let (start, stop) = self.span(n)?;
        let size = match self {
            Spectral::Idft { size: Some(s), .. } => *s,
            _ if *real => 2 * (n - 1),
            _ => n,
        };
        let below = limit::<T>((n.max(size), 1.0 / *step));
        let small = any || (x.iter()).all(|c| c.re.abs() < below && c.im.abs() < below);
        if !small && !x.iter().all(finite) {
            return None;
        }
        // numpy divides by a real as by a complex: times its reciprocal
        let reciprocal = T::one() / T::narrow(*step);
        let divided = |c: Complex<T>| Complex::new(c.re * reciprocal, c.im * reciprocal);
        let norm = T::narrow(1.0 / size as f64);
        let mut shape = x.shape().to_vec();
        shape[axis] = stop - start;
        let c_order: Vec<usize> = (0..shape.len()).collect();
        let zero = Complex::new(T::zero(), T::zero());
        let past = Past::new(!small);
        if *real {
            let back = RealFftPlanner::<T>::new().plan_fft_inverse(size);
            let init = || Buffers::new(size, size / 2 + 1, 0, back.get_scratch_len());
            let mut out = laid::<T>(&shape, &c_order);
            each_lane(x, &mut out, axis, any, init, |b, lane, out| {
                // cut or padded with zeros to the bins `size` takes
                let Buffers {
                    input,
                    half,
                    scratch,
                    ..
                } = b;
                half.fill(zero);
                half.iter_mut()
                    .zip(lane)
                    .for_each(|(h, c)| *h = divided(*c));
                // the parts a real signal's spectrum has none of, ignored
                // as scipy ignores them
                half[0].im = T::zero();
                if size.is_multiple_of(2) {
                    half[size / 2].im = T::zero();
                }
                (back.process_with_scratch(half, input, scratch)).expect("the lengths");
                for (o, v) in out.iter_mut().zip(&input[start..stop]) {
                    *o = *v * norm;
                }
                past.real(out);
            });
            return past.kept(out).map(dense_of);
        }
        let back = FftPlanner::<T>::new().plan_fft_inverse(size);
        let init = || Buffers::new(0, 0, size, back.get_inplace_scratch_len());
        let mut out = laid::<Complex<T>>(&shape, &c_order);
        each_lane(x, &mut out, axis, any, init, |b, lane, out| {
            // uncentred (sample j the centred lane's j + n/2), then cut or
            // padded with zeros to `size`
            b.full.fill(zero);
            for (j, f) in b.full.iter_mut().take(n).enumerate() {
                *f = divided(lane[(j + n / 2) % n]);
            }
            back.process_with_scratch(&mut b.full, &mut b.scratch);
            for (o, v) in out.iter_mut().zip(&b.full[start..stop]) {
                *o = *v * norm;
            }
            past.complex(out);
        });
        past.kept(out).map(complex_dense_of)
    }
}

/// The least length from `n` a transform is quick at, of no prime factor
/// past 11 (scipy's `next_fast_len`): for data padded to it, whose length is
/// dascore's. One no result shows is `transform_length`'s.
pub fn fast_length(n: usize) -> usize {
    let mut lengths = n.max(1)..;
    (lengths.find(|&m| smooth(m, &[2, 3, 5, 7, 11]))).expect("a power of two")
}

/// The least even length from `n` of no prime factor past 5: what real
/// samples are transformed quickest at, for a length no result shows. An
/// even one is transformed as half as many complex samples.
pub fn transform_length(n: usize) -> usize {
    let mut halves = n.div_ceil(2).max(1)..;
    2 * (halves.find(|&m| smooth(m, &[2, 3, 5]))).expect("a power of two")
}

/// Whether a number has no prime factor but these.
fn smooth(mut m: usize, primes: &[usize]) -> bool {
    for p in primes {
        while m.is_multiple_of(*p) {
            m /= p;
        }
    }
    m == 1
}

/// The magnitude below which samples cannot overflow a transform of `m`
/// samples scaled by `scale`: a transform, or one after another, even by
/// Bluestein's convolutions, stays far within m⁴ times its largest sample.
fn limit<T: Sample>((m, scale): (usize, f64)) -> T {
    let m = m as f64;
    T::narrow(T::max_value().wide() / (16.0 * m * m * m * m * scale.abs().max(1.0)))
}

/// Whether a transform's lanes left the floats, told as each is written
/// (in cache, read without an early exit, so as vector instructions) where
/// its samples could overflow: one rustfft overflowed is scipy's, whose own
/// rounding overflows otherwise, or not at all.
struct Past {
    check: bool,
    left: AtomicBool,
}

impl Past {
    fn new(check: bool) -> Past {
        Past {
            check,
            left: AtomicBool::new(false),
        }
    }

    fn real<T: Sample>(&self, lane: &[T]) {
        if self.check && !lane.iter().fold(true, |all, x| all & x.is_finite()) {
            self.left.store(true, Ordering::Relaxed);
        }
    }

    fn complex<T: Sample>(&self, lane: &[Complex<T>]) {
        if self.check && !lane.iter().fold(true, |all, c| all & finite(c)) {
            self.left.store(true, Ordering::Relaxed);
        }
    }

    /// The transform's samples, where none left the floats.
    fn kept<C>(self, out: ArrayD<C>) -> Option<ArrayD<C>> {
        (!self.left.into_inner()).then_some(out)
    }
}

/// `Spectral::Resample` whatever the samples hold: a lane holding NaN or an
/// infinity comes out NaN throughout.
pub fn resampled_any<T: Sample + FftNum>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    num: usize,
    then: Option<&Linear>,
) -> Dense {
    let made = resampled(x, axis, num);
    match then {
        Some(linear) => narrowed::<T>(linear.interpolated_any(&made.view())),
        None => dense_of(made),
    }
}

/// scipy's `resample` of each lane along `axis` to `num` samples, laid out
/// as scipy's (the axis innermost, the others in order): the real FFT, the
/// first `min(num, n) // 2 + 1` bins, the unpaired bin at `m // 2` doubled
/// when down-sampling and halved when up-sampling where `m` is even, the
/// spectrum divided by `n / num` (times its reciprocal, as numpy divides a
/// complex by a real), the inverse real FFT to `num` samples times `1 / num`.
fn resampled<T: Sample + FftNum>(x: &ArrayViewD<'_, T>, axis: usize, num: usize) -> ArrayD<T> {
    let n = x.shape()[axis];
    let mut shape = x.shape().to_vec();
    shape[axis] = num;
    let order: Vec<usize> = (0..shape.len())
        .filter(|&a| a != axis)
        .chain(std::iter::once(axis))
        .collect();
    let mut out = laid::<T>(&shape, &order);
    let forward = RealFftPlanner::<T>::new().plan_fft_forward(n);
    let back = RealFftPlanner::<T>::new().plan_fft_inverse(num);
    let need = forward.get_scratch_len().max(back.get_scratch_len());
    // `half` the input's spectrum, `full` the output's one-sided one
    let init = || Buffers::new(n.max(num), n / 2 + 1, num / 2 + 1, need);
    let m = n.min(num);
    let unpaired = m.is_multiple_of(2) && num != n;
    let scale = T::narrow(if num < n { 2.0 } else { 0.5 });
    let reciprocal = T::one() / T::narrow(n as f64 / num as f64);
    let norm = T::narrow(1.0 / num as f64);
    in_blocks(x, &mut out, axis, init, |b, lane, out| {
        let Buffers {
            input,
            half,
            full,
            scratch,
        } = b;
        if !lane.iter().all(|v| v.is_finite()) {
            return out.fill(T::nan());
        }
        input[..n].copy_from_slice(lane);
        (forward.process_with_scratch(&mut input[..n], half, scratch)).expect("the lengths");
        full.fill(Complex::zero());
        full[..m / 2 + 1].copy_from_slice(&half[..m / 2 + 1]);
        if unpaired {
            full[m / 2] = full[m / 2] * scale;
        }
        for c in full.iter_mut() {
            *c = Complex::new(c.re * reciprocal, c.im * reciprocal);
        }
        // the parts a real signal's spectrum has none of, ignored as scipy
        // ignores them
        full[0].im = T::zero();
        if num.is_multiple_of(2) {
            full[num / 2].im = T::zero();
        }
        (back.process_with_scratch(full, &mut input[..num], scratch)).expect("the lengths");
        for (o, v) in out.iter_mut().zip(&input[..num]) {
            *o = *v * norm;
        }
    });
    out
}

/// What a task transforms its lanes in, made once and reused lane after
/// lane: a real lane, a one-sided spectrum, a two-sided one, and the FFTs'
/// scratch.
struct Buffers<T: Sample> {
    input: Vec<T>,
    half: Vec<Complex<T>>,
    full: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
}

impl<T: Sample> Buffers<T> {
    fn new(input: usize, half: usize, full: usize, scratch: usize) -> Buffers<T> {
        let zero = Complex::new(T::zero(), T::zero());
        Buffers {
            input: vec![T::zero(); input],
            half: vec![zero; half],
            full: vec![zero; full],
            scratch: vec![zero; scratch],
        }
    }
}

/// Lanes a task takes together, so its buffers serve many, and lanes
/// strided in memory are read and written a block at a time.
const BLOCK: usize = 64;

/// A sample, real or complex, as what is missing is told and made.
trait Blank: Copy {
    fn finite(&self) -> bool;
    fn nan() -> Self;
}

macro_rules! blank {
    ($($float:ident),*) => {$(
        impl Blank for $float {
            fn finite(&self) -> bool {
                self.is_finite()
            }

            fn nan() -> $float {
                $float::NAN
            }
        }
    )*};
}
blank!(f32, f64);

impl<T: Sample> Blank for Complex<T> {
    fn finite(&self) -> bool {
        finite(self)
    }

    fn nan() -> Complex<T> {
        Complex::new(T::nan(), T::nan())
    }
}

/// `in_blocks`, but where `any` a lane not finite comes out NaN throughout.
fn each_lane<T, U, B>(
    x: &ArrayViewD<'_, T>,
    out: &mut ArrayD<U>,
    axis: usize,
    any: bool,
    init: impl Fn() -> B + Sync + Send,
    f: impl Fn(&mut B, &[T], &mut [U]) + Sync + Send,
) where
    T: Blank + Zero + Sync,
    U: Blank + Zero + Send,
{
    in_blocks(x, out, axis, init, |buffers, lane, out| {
        match any && !lane.iter().all(Blank::finite) {
            true => out.fill(U::nan()),
            false => f(buffers, lane, out),
        }
    });
}

/// `f(buffers, lane, out)` for each lane of `x` along `axis` and the lane
/// of `out` beside it, both as slices, each task's buffers made once by
/// `init`; on the
/// engine's pool once the array is large. Lanes strided in memory (an axis
/// not innermost) are gathered a block at a time into contiguous ones, a
/// sample of each in turn, so a row of memory is read once for the block,
/// and so are the results written back.
pub(super) fn in_blocks<T: Copy + Zero + Sync, U: Copy + Zero + Send, B>(
    x: &ArrayViewD<'_, T>,
    out: &mut ArrayD<U>,
    axis: usize,
    init: impl Fn() -> B + Sync + Send,
    f: impl Fn(&mut B, &[T], &mut [U]) + Sync + Send,
) {
    let (n, made) = (x.shape()[axis], out.shape()[axis]);
    let ins: Vec<ArrayView1<'_, T>> = x.lanes(Axis(axis)).into_iter().collect();
    let gathers = ins.first().is_some_and(|l| l.as_slice().is_none());
    let scatters = made > 1 && out.strides()[axis] != 1;
    #[cfg(threaded)]
    if scatters && crate::pool::splits(x.len()) {
        // every task writes across all of the output's pages: fault them
        // in first, a stretch a thread, or the tasks wait on each other's
        use rayon::prelude::*;
        let all = out.as_slice_memory_order_mut().expect("a new array");
        let part = all.len().div_ceil(crate::pool::threads()).max(1);
        crate::pool::install(|| all.par_chunks_mut(part).for_each(|c| c.fill(U::zero())));
    }
    let mut outs: Vec<ArrayViewMut1<'_, U>> = out.lanes_mut(Axis(axis)).into_iter().collect();
    let staged = || {
        let input = vec![T::zero(); if gathers { BLOCK * n } else { 0 }];
        let output = vec![U::zero(); if scatters { BLOCK * made } else { 0 }];
        (init(), input, output)
    };
    let block = |(buffers, input, output): &mut (B, Vec<T>, Vec<U>),
                 (outs, ins): (&mut [ArrayViewMut1<'_, U>], &[ArrayView1<'_, T>])| {
        if gathers {
            let step = ins[0].strides()[0];
            let firsts: Vec<*const T> = ins.iter().map(|l| l.as_ptr()).collect();
            for k in 0..n {
                for (g, first) in firsts.iter().enumerate() {
                    // SAFETY: sample k of lane g, inside the array it views.
                    input[g * n + k] = unsafe { *first.offset(k as isize * step) };
                }
            }
        }
        for (g, (o, i)) in outs.iter_mut().zip(ins).enumerate() {
            let lane = match gathers {
                true => &input[g * n..(g + 1) * n],
                false => i.as_slice().expect("a contiguous lane"),
            };
            match scatters {
                true => f(buffers, lane, &mut output[g * made..(g + 1) * made]),
                false => f(buffers, lane, o.as_slice_mut().expect("a contiguous lane")),
            }
        }
        if scatters {
            let step = outs[0].strides()[0];
            let firsts: Vec<*mut U> = outs.iter_mut().map(|l| l.as_mut_ptr()).collect();
            for k in 0..made {
                for (g, first) in firsts.iter().enumerate() {
                    // SAFETY: sample k of lane g, inside the array it views,
                    // which no other lane holds.
                    unsafe { *first.offset(k as isize * step) = output[g * made + k] };
                }
            }
        }
    };
    #[cfg(threaded)]
    if crate::pool::splits(x.len()) {
        use rayon::prelude::*;
        crate::pool::install(|| {
            (outs.par_chunks_mut(BLOCK).zip(ins.par_chunks(BLOCK))).for_each_init(staged, block)
        });
        return;
    }
    let mut buffers = staged();
    for chunk in outs.chunks_mut(BLOCK).zip(ins.chunks(BLOCK)) {
        block(&mut buffers, chunk);
    }
}

/// A complex sample's magnitude: the root of its sum of squares, `hypot`
/// where that sum overflows or falls below the normal numbers.
pub(super) fn magnitude<T: Sample>(c: Complex<T>) -> T {
    let squares = c.re * c.re + c.im * c.im;
    match squares.is_normal() {
        true => squares.sqrt(),
        false => c.re.hypot(c.im),
    }
}

/// A lane's analytic signal, as scipy's `hilbert` makes it, unscaled, into
/// `buffers.full`: the spectrum's negative frequencies zeroed and its
/// positive ones doubled, transformed back.
fn analytic<T: Sample + FftNum>(
    forward: &dyn RealToComplex<T>,
    back: &dyn Fft<T>,
    buffers: &mut Buffers<T>,
    lane: &[T],
) {
    let Buffers {
        input,
        half,
        full,
        scratch,
    } = buffers;
    let n = lane.len();
    input.copy_from_slice(lane);
    (forward.process_with_scratch(input, half, scratch)).expect("the lengths");
    let two = T::one() + T::one();
    full.fill(Complex::new(T::zero(), T::zero()));
    full[0] = half[0];
    for k in 1..n.div_ceil(2) {
        full[k] = half[k] * two;
    }
    if n.is_multiple_of(2) {
        full[n / 2] = half[n / 2];
    }
    back.process_with_scratch(full, scratch);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lanes(values: Vec<f64>, shape: Vec<usize>) -> Dense {
        Dense::from_values(values, shape)
    }

    #[test]
    fn fast_lengths_have_small_factors() {
        for (n, fast) in [
            (0, 1),
            (1, 1),
            (11, 11),
            (13, 14),
            (17, 18),
            (97, 98),
            (1021, 1024),
        ] {
            assert_eq!(fast_length(n), fast, "{n}");
        }
        for (n, quick) in [
            (0, 2),
            (1, 2),
            (3, 4),
            (11, 12),
            (15, 16),
            (1021, 1024),
            (1025, 1080),
        ] {
            assert_eq!(transform_length(n), quick, "{n}");
        }
    }

    #[test]
    fn any_samples_are_transformed() {
        let dft = |real| Spectral::Dft {
            pad: (0, 1),
            real,
            step: 2.0,
        };
        let x = Dense::from_values(vec![1.0f32, 2.0, 4.0, f32::NAN, 0.0, 0.0], vec![3, 2]);
        // single precision along the first axis, which `run` leaves to scipy
        assert!(dft(false).run(&x, 0, Float::F32).is_none());
        let two = dft(false).run_any(&x, 0, Float::F32).unwrap();
        let one = dft(true).run_any(&x, 0, Float::F32).unwrap();
        let two = view::<Complex<f32>>(&two).unwrap();
        let one = view::<Complex<f32>>(&one).unwrap();
        assert_eq!((two.shape(), one.shape()), (&[4, 2][..], &[3, 2][..]));
        // centred: the mean of the two-sided stands in its middle
        assert_eq!((two[[2, 0]].re, one[[0, 0]].re), (10.0, 10.0));
        assert!(two[[1, 1]].is_nan() && one[[2, 1]].is_nan());

        // complex samples forward: i turns one transform into i of it
        let turned = Complex::new(0.0, 1.0);
        let whole = x.clone();
        let real = view::<f32>(&whole)
            .unwrap()
            .slice_move(ndarray::s![.., ..1])
            .to_owned();
        let input = complex_dense_of(real.mapv(|v| turned * v).into_dyn());
        let out = dft(false).run_any(&input, 0, Float::C64).unwrap();
        let out = view::<Complex<f32>>(&out).unwrap();
        for k in 0..4 {
            assert!((out[[k, 0]] - turned * two[[k, 0]]).norm() < 1e-5, "{out}");
        }
        assert!(dft(true).run_any(&input, 0, Float::C64).is_none());
    }

    #[test]
    fn a_tone_lands_in_its_bin() {
        // cos(2 pi k / 8) along time: its one-sided spectrum is n/2 at bin 1
        let n = 8;
        let tone: Vec<f64> = (0..n)
            .map(|k| (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos())
            .collect();
        let dft = Spectral::Dft {
            pad: (0, 0),
            real: true,
            step: 0.5,
        };
        assert!(dft.accepts(1, &[1, n], Float::F64) && !dft.accepts(1, &[1, n], Float::C128));
        // scipy's quicker for float32
        assert!(!dft.accepts(1, &[1, n], Float::F32));
        assert_eq!(dft.float_out(Float::F32), Float::C64);
        let out = dft.run(&lanes(tone.clone(), vec![1, n]), 1, Float::F64);
        let out: ArrayD<Complex<f64>> = view(&out.unwrap()).unwrap().to_owned();
        assert_eq!(out.shape(), &[1, 5]);
        assert!((out[[0, 1]].re - 2.0).abs() < 1e-12 && out[[0, 2]].norm() < 1e-12);
        // and back: the spectrum's inverse is the tone
        let idft = Spectral::Idft {
            real: true,
            step: 0.5,
            size: Some(n),
            keep: None,
        };
        let spectrum = complex_dense_of(out);
        let back = idft.run(&spectrum, 1, Float::C128).unwrap();
        let back = view::<f64>(&back).unwrap();
        assert!(back.iter().zip(&tone).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    #[test]
    fn the_envelope_of_a_tone_is_flat() {
        let n = 64;
        let tone: Vec<f64> = (0..n)
            .map(|k| 3.0 * (2.0 * std::f64::consts::PI * 4.0 * k as f64 / n as f64).sin())
            .collect();
        let out = Spectral::Envelope.run(&lanes(tone, vec![n]), 0, Float::F64);
        let out = out.unwrap();
        assert!(
            view::<f64>(&out)
                .unwrap()
                .iter()
                .all(|v| (v - 3.0).abs() < 1e-12)
        );
        // a spectrum back to no samples is scipy's to refuse
        let idft = Spectral::Idft {
            real: true,
            step: 1.0,
            size: None,
            keep: None,
        };
        assert!(!idft.accepts(0, &[1], Float::C64) && idft.accepts(0, &[2], Float::C64));
    }

    #[test]
    fn an_inverse_past_the_floats_is_scipys() {
        // four of 1e308 sum past float64
        let spectrum = ArrayD::from_elem(ndarray::IxDyn(&[4]), Complex::new(1e308, 0.0));
        let idft = Spectral::Idft {
            real: false,
            step: 1.0,
            size: None,
            keep: None,
        };
        let spectrum = complex_dense_of(spectrum);
        assert!(idft.run(&spectrum, 0, Float::C128).is_none());
    }

    #[test]
    fn strided_lanes_transform_as_contiguous_ones() {
        // along the first axis each lane is gathered from, and its spectrum
        // scattered to, samples a row apart
        let (n, columns) = (8, 3);
        let values: Vec<f64> = (0..n * columns).map(|k| ((k * 5) % 7) as f64).collect();
        let dft = Spectral::Dft {
            pad: (0, 0),
            real: true,
            step: 0.5,
        };
        let out = dft.run(&lanes(values.clone(), vec![n, columns]), 0, Float::F64);
        let out: ArrayD<Complex<f64>> = view(&out.unwrap()).unwrap().to_owned();
        for c in 0..columns {
            let lane: Vec<f64> = (0..n).map(|k| values[k * columns + c]).collect();
            let alone = dft.run(&lanes(lane, vec![1, n]), 1, Float::F64).unwrap();
            let alone = view::<Complex<f64>>(&alone).unwrap();
            let mut pairs = out.index_axis(Axis(1), c).into_iter().zip(alone.iter());
            assert!(pairs.all(|(a, b)| (a - b).norm() < 1e-12), "column {c}");
        }
    }
}
