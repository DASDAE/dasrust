//! dascore's spectral descriptors of a spectrum along its frequency axis,
//! as their numpy kernels compute them: each lane's power (numpy's squared
//! magnitude of the coefficients, the larger part times the root of one
//! plus the ratio's square, fused; or the data as float64, squared for
//! amplitudes), the bins reordered and kept as dascore plans, then the
//! descriptor, summed in numpy's order of the C-ordered bins `take` makes.
//! The centroid, the median and peak frequencies and the peak amplitude are
//! numpy's bit for bit; the entropy, kurtosis and flatness take logarithms,
//! exponentials and powers numpy's vector loops round their own way, so
//! they are within a bound (`docs/deviations.md`).

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use ndarray::{ArrayD, ArrayView1, ArrayViewD, Axis, Zip};
use realfft::num_complex::Complex;

use super::lanes::{Sample, dense_of, laid, narrowed};
use super::ops::Float;
use super::sum::{self, Order};

/// Which descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Centroid,
    Median,
    PeakFrequency,
    PeakAmplitude,
    Entropy { normalize: bool },
    Kurtosis,
    Flatness,
}

/// What the spectrum's samples are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Complex coefficients: the power is their squared magnitude.
    Fft,
    /// Amplitudes: the power is their square, in float64.
    Amplitude,
    /// Powers or densities: the power is the data, in float64.
    Power,
}

/// A descriptor of the power along `axis`, of the bins `keep` (after
/// `order`, where given), whose frequencies are `freqs`.
#[derive(Clone, Debug, PartialEq)]
pub struct Descriptor {
    pub axis: usize,
    pub kind: Kind,
    pub format: Format,
    pub order: Option<Vec<usize>>,
    pub keep: Vec<usize>,
    pub freqs: Vec<f64>,
}

impl Descriptor {
    /// Whether it runs on data of `shape`: the bins inside the axis.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let n = shape.get(self.axis).copied().unwrap_or(0);
        let order = self
            .order
            .as_ref()
            .is_none_or(|o| o.len() == n && o.iter().all(|&k| k < n));
        n > 0
            && order
            && !self.keep.is_empty()
            && self.keep.len() == self.freqs.len()
            && self.keep.iter().all(|&k| k < n)
    }

    /// Whether the engine is quicker than numpy's vector loops on spectra
    /// of `float`: on complex64 coefficients only the kurtosis is (0.14-0.17
    /// of numpy's time at one thread; the rest took 0.98-1.57), and on
    /// complex128 all but the peak frequency (0.97-1.15).
    pub fn quicker(&self, float: Float) -> bool {
        match (self.format, float) {
            (Format::Fft, Float::C64) => self.kind == Kind::Kurtosis,
            (Format::Fft, _) => self.kind != Kind::PeakFrequency,
            _ => true,
        }
    }

    /// Whether the result is the power's float rather than float64, the
    /// data's where they are real.
    pub fn in_power(&self) -> bool {
        matches!(
            self.kind,
            Kind::PeakAmplitude | Kind::Entropy { .. } | Kind::Flatness
        )
    }

    /// The descriptor of each lane of complex coefficients, of `T`'s
    /// power; None where a sample is not finite.
    pub fn of_coefficients<T: Sample>(
        &self,
        x: &ArrayViewD<'_, Complex<T>>,
    ) -> Option<Described<T>> {
        if !x.iter().all(|c| c.re.is_finite() && c.im.is_finite()) {
            return None;
        }
        self.described(x, |values, out| magnitudes(values, out, |m| m * m))
    }

    /// The descriptor of each lane of real amplitudes or powers, in
    /// float64; None where a sample is not finite or a power negative
    /// (dascore raises).
    pub fn of_real<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<Described<f64>> {
        if !x.iter().all(|v| v.is_finite() && *v >= T::zero()) {
            return None;
        }
        match self.format {
            Format::Amplitude => self.described(x, |values, out| {
                (out.iter_mut().zip(values)).for_each(|(o, v)| *o = v.wide() * v.wide())
            }),
            _ => self.described(x, |values, out| {
                (out.iter_mut().zip(values)).for_each(|(o, v)| *o = v.wide())
            }),
        }
    }

    /// `powers` of each lane's samples, the bins taken, each lane
    /// described: a lane's bins read in place where they are a stretch of
    /// it in order, else gathered first.
    fn described<S: Copy + Sync, P: Sample>(
        &self,
        x: &ArrayViewD<'_, S>,
        powers: impl Fn(&[S], &mut [P]) + Sync,
    ) -> Option<Described<P>> {
        let mut shape = x.shape().to_vec();
        shape.remove(self.axis);
        let c_order: Vec<usize> = (0..shape.len()).collect();
        let mut out_p = laid::<P>(&shape, &c_order);
        let mut out_f = laid::<f64>(&shape, &c_order);
        // the bins `take` lays out C-ordered: summed pairwise where the axis
        // is the last longer than one, else in order across rows
        let mut taken = x.shape().to_vec();
        taken[self.axis] = self.keep.len();
        let fastest = (0..taken.len()).rev().find(|&a| taken[a] > 1);
        let order = match fastest.is_none_or(|a| a == self.axis) {
            true => Order::Pairwise,
            false => Order::InOrder,
        };
        let declined = AtomicBool::new(false);
        let first = self.keep[0];
        let stretch =
            self.order.is_none() && (self.keep.iter().enumerate()).all(|(i, &k)| k == first + i);
        let lane = |lane: ArrayView1<'_, S>, p: &mut P, f: &mut f64| {
            let mut bins = vec![P::zero(); self.keep.len()];
            match (stretch, lane.as_slice()) {
                (true, Some(values)) => powers(&values[first..first + bins.len()], &mut bins),
                _ => {
                    let at = |k: usize| self.order.as_ref().map_or(k, |o| o[k]);
                    let gathered: Vec<S> = self.keep.iter().map(|&k| lane[at(k)]).collect();
                    powers(&gathered, &mut bins)
                }
            }
            match self.lane(&bins, order) {
                Some(Out::Power(v)) => *p = v,
                Some(Out::Float(v)) => *f = v,
                None => declined.store(true, Relaxed),
            }
        };
        let zip = Zip::from(x.lanes(Axis(self.axis)))
            .and(&mut out_p)
            .and(&mut out_f);
        #[cfg(not(target_family = "wasm"))]
        if crate::pool::splits(x.len()) {
            crate::pool::install(|| zip.par_for_each(lane));
            return self.settled(out_p, out_f, declined.into_inner());
        }
        zip.for_each(lane);
        self.settled(out_p, out_f, declined.into_inner())
    }

    fn settled<P: Sample>(
        &self,
        p: ArrayD<P>,
        f: ArrayD<f64>,
        declined: bool,
    ) -> Option<Described<P>> {
        if declined {
            return None;
        }
        Some(match self.in_power() {
            true => Described::Power(p),
            false => Described::Float(f),
        })
    }

    /// One lane's descriptor of its kept bins' powers.
    fn lane<P: Sample>(&self, p: &[P], order: Order) -> Option<Out<P>> {
        let view = ArrayView1::from(p);
        let total = sum::lane(view, order);
        // a power or total past the float: numpy's, which warns
        if !(total.is_finite() && p.iter().all(|v| v.is_finite())) {
            return None;
        }
        let freq = |k: usize| self.freqs[k];
        Some(match self.kind {
            Kind::Centroid => {
                let weighted: Vec<f64> = p
                    .iter()
                    .enumerate()
                    .map(|(k, v)| freq(k) * v.wide())
                    .collect();
                let numerator = sum::lane(ArrayView1::from(&weighted[..]), order);
                Out::Float(match total > P::zero() {
                    true => numerator / total.wide(),
                    false => f64::NAN,
                })
            }
            Kind::Median => {
                // numpy's running sum, in the power's float, and the first
                // bin it reaches half the total at
                let mut running = P::zero();
                let sums: Vec<P> = p
                    .iter()
                    .map(|v| {
                        running = running + *v;
                        running
                    })
                    .collect();
                let last = *sums.last()?;
                let half = P::narrow(0.5) * last;
                let at = sums.iter().position(|s| *s >= half).unwrap_or(0);
                Out::Float(match last > P::zero() {
                    true => freq(at),
                    false => f64::NAN,
                })
            }
            Kind::PeakFrequency => {
                let mut at = 0;
                for (k, v) in p.iter().enumerate() {
                    if *v > p[at] {
                        at = k;
                    }
                }
                let any = p.iter().any(|v| *v > P::zero());
                Out::Float(if any { freq(at) } else { f64::NAN })
            }
            Kind::PeakAmplitude => {
                let peak = p.iter().fold(P::neg_infinity(), |a, v| a.max(v.sqrt()));
                // a zero peak's sign is that of the zero numpy's reduction
                // meets last among its ties: numpy's to tell
                if peak == P::zero() {
                    return None;
                }
                Out::Power(peak)
            }
            Kind::Entropy { normalize } => {
                let shares = fractions(p, total);
                let terms: Vec<P> = shares
                    .iter()
                    .map(|s| match *s > P::zero() {
                        true => *s * s.log2(),
                        false => P::zero(),
                    })
                    .collect();
                let entropy = -sum::lane(ArrayView1::from(&terms[..]), order);
                // normalized over numpy's float64 logarithm of the count
                let entropy = match (normalize, p.len()) {
                    (false, _) => entropy,
                    (true, 1) => P::zero(),
                    (true, n) => P::narrow(entropy.wide() / (n as f64).log2()),
                };
                Out::Power(entropy)
            }
            Kind::Kurtosis => {
                let shares = fractions(p, total);
                let wide = |f: &dyn Fn(usize, f64) -> f64| -> f64 {
                    let terms: Vec<f64> = shares
                        .iter()
                        .enumerate()
                        .map(|(k, s)| f(k, s.wide()))
                        .collect();
                    sum::lane(ArrayView1::from(&terms[..]), order)
                };
                let mean = wide(&|k, s| freq(k) * s);
                let var = wide(&|k, s| (freq(k) - mean) * (freq(k) - mean) * s);
                let fourth = wide(&|k, s| (freq(k) - mean).powi(4) * s);
                Out::Float(match var > 0.0 {
                    true => fourth / (var * var),
                    false => f64::NAN,
                })
            }
            Kind::Flatness => {
                let peak = p.iter().fold(P::neg_infinity(), |a, v| a.max(*v));
                let scaled: Vec<P> = p
                    .iter()
                    .map(|v| match peak > P::zero() {
                        true => *v / peak,
                        false => P::zero(),
                    })
                    .collect();
                // a zero power's logarithm is minus infinity: numpy's mean of
                // those is too, and the flatness zero
                let logs: Vec<P> = scaled
                    .iter()
                    .map(|v| match *v > P::zero() {
                        true => v.ln(),
                        false => P::neg_infinity(),
                    })
                    .collect();
                // numpy's mean: the sum over an intp count, divided in float64
                let n = p.len() as f64;
                let mean = |v: &[P]| P::narrow(sum::lane(ArrayView1::from(v), order).wide() / n);
                let geometric = mean(&logs).exp();
                let arithmetic = mean(&scaled);
                let flatness = match arithmetic > P::zero() {
                    true => (geometric / arithmetic).max(P::zero()).min(P::one()),
                    false => P::nan(),
                };
                Out::Power(flatness)
            }
        })
    }
}

/// A lane's result: in the power's float, or float64.
enum Out<P> {
    Power(P),
    Float(f64),
}

/// The descriptors of the lanes: in the power's float, or float64.
pub enum Described<P> {
    Power(ArrayD<P>),
    Float(ArrayD<f64>),
}

impl<P: Sample> Described<P> {
    pub fn dense(self) -> super::dense::Dense {
        match self {
            Described::Power(a) => dense_of(a),
            Described::Float(a) => dense_of(a),
        }
    }
}

impl Described<f64> {
    /// The descriptors of real data of `T`: those in the power's float in
    /// `T`, as dascore casts single data's back.
    pub fn of_data<T: Sample>(self) -> super::dense::Dense {
        match self {
            Described::Power(a) => narrowed::<T>(a),
            Described::Float(a) => dense_of(a),
        }
    }
}

/// Each bin's share of the total, zero where there is none.
fn fractions<P: Sample>(p: &[P], total: P) -> Vec<P> {
    p.iter()
        .map(|v| match total > P::zero() {
            true => *v / total,
            false => P::zero(),
        })
        .collect()
}

/// numpy's magnitude of a complex sample (its vector loop): the larger
/// part times the root of one plus the square of the smaller over the
/// larger, fused; zero where both parts are.
#[inline(always)]
pub fn magnitude<T: Sample>(c: Complex<T>) -> T {
    let (re, im) = (c.re.abs(), c.im.abs());
    let (larger, smaller) = (re.max(im), im.min(re));
    let ratio = match larger == T::zero() {
        true => T::zero(),
        false => smaller / larger,
    };
    ratio.mul_add(ratio, T::one()).sqrt() * larger
}

/// `f` of each sample's magnitude into `out`, in the processor's fused
/// multiply-add (and wider vectors) where it has them, as numpy's loop
/// runs: a fused multiply-add the compiler cannot emit is a call a sample.
pub fn magnitudes<T: Sample>(values: &[Complex<T>], out: &mut [T], f: fn(T) -> T) {
    #[inline(always)]
    fn run<T: Sample>(values: &[Complex<T>], out: &mut [T], f: fn(T) -> T) {
        for (o, c) in out.iter_mut().zip(values) {
            *o = f(magnitude(*c));
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn fused<T: Sample>(values: &[Complex<T>], out: &mut [T], f: fn(T) -> T) {
            run(values, out, f)
        }
        // SAFETY: the processor has AVX2 and FMA.
        return unsafe { fused(values, out, f) };
    }
    run(values, out, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_magnitudes_are_the_plain_ones() {
        let values: Vec<Complex<f64>> = (0..300)
            .map(|k| Complex::new(k as f64 * 0.37 - 50.0, (k % 7) as f64 * 1.3 - 4.0))
            .collect();
        let mut out = vec![0.0; values.len()];
        magnitudes(&values, &mut out, |m| m * m);
        let plain: Vec<f64> = values
            .iter()
            .map(|&c| magnitude(c))
            .map(|m| m * m)
            .collect();
        assert_eq!(out, plain);
        let mut exact = [1.0; 2];
        magnitudes(
            &[Complex::new(3.0, -4.0), Complex::new(0.0, 0.0)],
            &mut exact,
            |m| m,
        );
        assert_eq!(exact, [5.0, 0.0]);
    }
}
