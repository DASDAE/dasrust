//! dascore's short-time transforms of real data along its last axis
//! (`Patch.stft`, `Patch.istft`) through realfft. dascore plans each
//! (`get_metadata`: the windows' size and stride, the taper, the FFT's
//! length, the bins' phases, the dual window); the engine cuts each lane
//! into windows as dascore's tile plan cuts it, transforms each window, and
//! for the inverse blends the windows back in the order dascore's
//! overlap-add sums them. The transforms are rustfft's, within the bound
//! scipy's and numpy's are held to (`docs/deviations.md`).

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use ndarray::{ArrayViewD, IxDyn};
use realfft::num_complex::Complex;
use realfft::{FftNum, RealFftPlanner};

use super::dense::Dense;
use super::lanes::{Sample, all_finite, complex_dense_of, dense_of, laid};
use super::spectral::in_blocks;

/// Where windows of `size` samples, `stride` apart, lie over a lane of
/// `n`: from `margin` samples before it, `grid` of them, every one that
/// reaches the lane, zeros where they reach past it (dascore's `TilePlan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tiles {
    size: usize,
    stride: usize,
    margin: usize,
    grid: usize,
    /// The lane with its zeros: long enough for the last window.
    extended: usize,
}

impl Tiles {
    fn of(n: usize, size: usize, stride: usize) -> Option<Tiles> {
        if n == 0 || stride == 0 || stride > size {
            return None;
        }
        let margin = (size.div_ceil(stride) - 1) * stride;
        let grid = (n - 1 + margin) / stride + 1;
        Some(Tiles {
            size,
            stride,
            margin,
            grid,
            extended: (n + margin).max((grid - 1) * stride + size),
        })
    }
}

/// Each bin's factor, as dascore's `_centre_phase` makes it: the step
/// times the bin's phase at the window's middle sample, the angle in
/// float64, the phase and the product in the data's float.
fn factors<T: Sample>(step: f64, cycles: &[f64], size: usize) -> Vec<Complex<T>> {
    let (step, middle) = (T::narrow(step), (size / 2) as f64);
    (cycles.iter())
        .map(|&c| {
            let angle = 2.0 * std::f64::consts::PI * c * middle;
            Complex::new(T::narrow(angle.cos()), T::narrow(angle.sin())) * step
        })
        .collect()
}

/// Whether every part of a complex sample is finite.
fn finite<T: Sample>(c: &Complex<T>) -> bool {
    c.re.is_finite() && c.im.is_finite()
}

/// Which values hold their bound: zeros, or values with one far enough
/// above the normal floats that rounding among the subnormals is no part
/// of it. Each value is told, with no running maximum, so the loops that
/// tell it stay vector code.
#[derive(Clone, Copy, Default)]
struct Floor {
    above: bool,
    nonzero: bool,
}

impl Floor {
    fn tell<T: Sample>(&mut self, v: T) {
        self.above |= v.abs() >= T::min_positive_value() / T::epsilon();
        self.nonzero |= v != T::zero();
    }

    fn holds(self) -> bool {
        self.above || !self.nonzero
    }
}

/// A complex number's reciprocal, scaled by its magnitude so that neither
/// its square nor the quotient leaves the floats where the reciprocal does
/// not.
fn reciprocal(c: Complex<f64>) -> Complex<f64> {
    let m = c.re.hypot(c.im);
    Complex::new(c.re / m / m, -c.im / m / m)
}

/// dascore's `stft` of real data along its last axis, `axis`: each window
/// times the taper in the data's float, transformed one-sided at `nfft`
/// samples (zeros past the window), each bin times its factor; laid out as
/// dascore's (each lane's windows in turn, their bins innermost) and
/// presented as dascore's (the bins where the axis was, the windows last).
#[derive(Clone, Debug, PartialEq)]
pub struct Stft {
    pub axis: usize,
    pub size: usize,
    pub stride: usize,
    pub nfft: usize,
    /// The analysis window, as `get_window_nd` makes it.
    pub taper: Vec<f64>,
    pub step: f64,
    /// Each bin's frequency in cycles a sample, as dascore's plan holds it.
    pub cycles: Vec<f64>,
}

impl Stft {
    fn bins(&self) -> usize {
        self.nfft / 2 + 1
    }

    /// Whether it runs on data of `shape`: along the last axis, a taper
    /// and a phase to each sample and bin, windows that tile it.
    pub fn fits(&self, shape: &[usize]) -> bool {
        self.axis + 1 == shape.len()
            && self.taper.len() == self.size
            && self.nfft >= self.size
            && self.cycles.len() == self.bins()
            && Tiles::of(shape[self.axis], self.size, self.stride).is_some()
    }

    /// The shape it makes of data of `shape`.
    pub fn shape(&self, shape: &[usize]) -> Vec<usize> {
        let mut out = shape.to_vec();
        let tiles = Tiles::of(shape[self.axis], self.size, self.stride);
        out[self.axis] = self.bins();
        out.push(tiles.map_or(0, |t| t.grid));
        out
    }

    /// The windows' spectra; None where a sample or a bin is not finite
    /// (numpy's to take by its rules), or where a window's bins lie among
    /// the subnormal floats, whose rounding the bound does not hold.
    pub fn of<T: Sample + FftNum>(&self, x: &ArrayViewD<'_, T>) -> Option<Dense> {
        if x.is_empty() || !self.fits(x.shape()) || !all_finite(x) {
            return None;
        }
        let n = x.shape()[self.axis];
        let (tiles, bins) = (Tiles::of(n, self.size, self.stride)?, self.bins());
        let mut held = x.shape().to_vec();
        held[self.axis] = tiles.grid * bins;
        let c_order: Vec<usize> = (0..held.len()).collect();
        let mut out = laid::<Complex<T>>(&held, &c_order);
        let forward = RealFftPlanner::<T>::new().plan_fft_forward(self.nfft);
        let taper: Vec<T> = self.taper.iter().map(|&w| T::narrow(w)).collect();
        let factors = factors::<T>(self.step, &self.cycles, self.size);
        let declined = AtomicBool::new(false);
        let init = || {
            let lane = vec![T::zero(); tiles.extended];
            (lane, vec![T::zero(); self.nfft], forward.make_scratch_vec())
        };
        in_blocks(
            x,
            &mut out,
            self.axis,
            init,
            |(lane, input, scratch), x, out| {
                // the zeros either side stay as the first lane left them
                lane[tiles.margin..tiles.margin + n].copy_from_slice(x);
                let mut ok = true;
                for (j, spectrum) in out.chunks_exact_mut(bins).enumerate() {
                    let window = &lane[j * tiles.stride..j * tiles.stride + tiles.size];
                    for ((i, &v), &w) in input.iter_mut().zip(window).zip(&taper) {
                        *i = v * w;
                    }
                    // the transform writes over its input
                    input[tiles.size..].fill(T::zero());
                    (forward.process_with_scratch(input, spectrum, scratch)).expect("the lengths");
                    let mut floor = Floor::default();
                    for (c, f) in spectrum.iter_mut().zip(&factors) {
                        *c = *c * *f;
                        ok &= finite(c);
                        floor.tell(c.re);
                        floor.tell(c.im);
                    }
                    ok &= floor.holds();
                }
                if !ok {
                    declined.store(true, Relaxed);
                }
            },
        );
        if declined.into_inner() {
            return None;
        }
        let mut stack = x.shape().to_vec();
        stack[self.axis] = tiles.grid;
        stack.push(bins);
        let mut out = (out.into_shape_with_order(IxDyn(&stack))).expect("a C-ordered array");
        out.swap_axes(self.axis, self.axis + 1);
        Some(complex_dense_of(out))
    }
}

/// dascore's `istft` of an `stft` of real data: the bins along `axis`, the
/// windows along the last axis, after it. Each window's spectrum over its
/// factors, transformed back at `nfft` samples and cut to the window; the
/// windows times the dual window `weights` in the data's float, added in
/// dascore's order (a colour of windows that do not overlap at a time),
/// and the lane's `n` samples kept; C-ordered, as dascore's.
#[derive(Clone, Debug, PartialEq)]
pub struct Istft {
    pub axis: usize,
    pub n: usize,
    pub size: usize,
    pub stride: usize,
    pub nfft: usize,
    pub weights: Vec<f64>,
    pub step: f64,
    pub cycles: Vec<f64>,
}

impl Istft {
    /// Whether it runs on data of `shape`: the bins and windows last, as
    /// many as the plan's.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let bins = self.nfft / 2 + 1;
        let tiles = Tiles::of(self.n, self.size, self.stride);
        self.axis + 2 == shape.len()
            && shape[self.axis] == bins
            && self.cycles.len() == bins
            && self.weights.len() == self.size
            && self.nfft >= self.size
            && tiles.is_some_and(|t| t.grid == shape[self.axis + 1])
    }

    /// Whether windows start at `starts`, every one in the order stft cut
    /// them, as numbers (dascore places the windows of any other stack one
    /// at a time; an interpolated stack's starts are floats).
    pub fn as_cut(&self, starts: &[f64]) -> bool {
        Tiles::of(self.n, self.size, self.stride).is_some_and(|t| {
            let at = |j: usize| (j * t.stride) as f64 - t.margin as f64;
            starts.len() == t.grid && starts.iter().enumerate().all(|(j, &s)| s == at(j))
        })
    }

    /// The shape it makes of data of `shape`.
    pub fn shape(&self, shape: &[usize]) -> Vec<usize> {
        let mut out = shape[..self.axis].to_vec();
        out.push(self.n);
        out
    }

    /// The lanes blended back; None where a bin or a sample made is not
    /// finite, or a lane's windows lie among the subnormal floats.
    pub fn of<T: Sample + FftNum>(&self, x: &ArrayViewD<'_, Complex<T>>) -> Option<Dense> {
        if x.is_empty() || !self.fits(x.shape()) {
            return None;
        }
        let tiles = Tiles::of(self.n, self.size, self.stride)?;
        let (n, size, bins) = (self.n, self.size, self.nfft / 2 + 1);
        // each lane's windows in turn, their bins innermost: as stft lays
        // them out, so a copy only of spectra that lie otherwise
        let mut windows = x.view();
        windows.swap_axes(self.axis, self.axis + 1);
        let spectra = windows.as_standard_layout();
        let spectra = spectra.as_slice().expect("a C-ordered array");
        let shape = self.shape(x.shape());
        let c_order: Vec<usize> = (0..shape.len()).collect();
        let mut out = laid::<T>(&shape, &c_order);
        let back = RealFftPlanner::<T>::new().plan_fft_inverse(self.nfft);
        // numpy divides by each factor; times its reciprocal, within the bound
        let mut inverse = factors::<T>(self.step, &self.cycles, size);
        for f in &mut inverse {
            let r = reciprocal(Complex::new(f.re.wide(), f.im.wide()));
            *f = Complex::new(T::narrow(r.re), T::narrow(r.im));
        }
        let weights: Vec<T> = self.weights.iter().map(|&w| T::narrow(w)).collect();
        let norm = T::narrow(1.0 / self.nfft as f64);
        let colours = size.div_ceil(tiles.stride);
        let zero = Complex::new(T::zero(), T::zero());
        let declined = AtomicBool::new(false);
        let init = || {
            let half = vec![zero; bins];
            let made = vec![T::zero(); self.nfft];
            let tiled = vec![T::zero(); tiles.grid * size];
            (
                half,
                made,
                tiled,
                vec![T::zero(); tiles.extended],
                back.make_scratch_vec(),
            )
        };
        let lane = |(half, made, tiled, summed, scratch): &mut Buffers<T>,
                    spectra: &[Complex<T>],
                    out: &mut [T]| {
            // each lane's bins checked as its task reads them
            if !spectra.iter().all(finite) {
                return declined.store(true, Relaxed);
            }
            for (spectrum, tile) in spectra.chunks_exact(bins).zip(tiled.chunks_exact_mut(size)) {
                for ((h, &c), &r) in half.iter_mut().zip(spectrum).zip(&inverse) {
                    *h = c * r;
                }
                // the parts a real signal's spectrum has none of, ignored
                // as numpy ignores them
                half[0].im = T::zero();
                if self.nfft.is_multiple_of(2) {
                    half[bins - 1].im = T::zero();
                }
                (back.process_with_scratch(half, made, scratch)).expect("the lengths");
                for (t, &v) in tile.iter_mut().zip(&made[..size]) {
                    *t = v * norm;
                }
            }
            let mut floor = Floor::default();
            tiled.iter().for_each(|&v| floor.tell(v));
            if !floor.holds() {
                return declined.store(true, Relaxed);
            }
            summed.fill(T::zero());
            for colour in 0..colours {
                let class = tiled.chunks_exact(size).enumerate().skip(colour);
                for (j, tile) in class.step_by(colours) {
                    let at = &mut summed[j * tiles.stride..j * tiles.stride + size];
                    for ((s, &v), &w) in at.iter_mut().zip(tile).zip(&weights) {
                        *s = *s + v * w;
                    }
                }
            }
            out.copy_from_slice(&summed[tiles.margin..tiles.margin + n]);
            if !out.iter().all(|v| v.is_finite()) {
                declined.store(true, Relaxed);
            }
        };
        let values = out.as_slice_mut().expect("a new array");
        let each = tiles.grid * bins;
        #[cfg(not(target_family = "wasm"))]
        if crate::pool::splits(values.len()) {
            use rayon::prelude::*;
            crate::pool::install(|| {
                (values.par_chunks_mut(n).zip(spectra.par_chunks(each)))
                    .for_each_init(init, |b, (o, s)| lane(b, s, o));
            });
            return (!declined.into_inner()).then(|| dense_of(out));
        }
        let mut buffers = init();
        for (o, s) in values.chunks_mut(n).zip(spectra.chunks(each)) {
            lane(&mut buffers, s, o);
        }
        (!declined.into_inner()).then(|| dense_of(out))
    }
}

/// A task's buffers for the inverse: a spectrum, its inverse, the lane's
/// windows, their sum, the FFT's scratch.
type Buffers<T> = (Vec<Complex<T>>, Vec<T>, Vec<T>, Vec<T>, Vec<Complex<T>>);

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, ArrayD};

    #[test]
    fn tiles_follow_dascores_plan() {
        // half overlap: one stride of zeros before; abutting: none
        let t = Tiles::of(10, 4, 2).expect("tiles");
        assert_eq!((t.margin, t.grid, t.extended), (2, 6, 14));
        let t = Tiles::of(10, 4, 4).expect("tiles");
        assert_eq!((t.margin, t.grid, t.extended), (0, 3, 12));
        // three quarters: three strides before
        let t = Tiles::of(9, 8, 2).expect("tiles");
        assert_eq!((t.margin, t.grid), (6, 8));
        assert!(Tiles::of(9, 2, 3).is_none() && Tiles::of(0, 2, 1).is_none());
    }

    #[test]
    fn the_inverse_blends_the_transform_back() {
        // a periodic Hann at half overlap sums to one, its own dual
        let (size, stride, n) = (8, 4, 37);
        let hann: Vec<f64> = (0..size)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / size as f64).cos())
            .collect();
        let x = Array2::from_shape_fn((3, n), |(r, c)| ((r * n + c) as f64 * 0.7).sin());
        let x: ArrayD<f64> = x.into_dyn();
        let cycles: Vec<f64> = (0..=size / 2).map(|k| k as f64 / size as f64).collect();
        let stft = Stft {
            axis: 1,
            size,
            stride,
            nfft: size,
            taper: hann,
            step: 0.5,
            cycles: cycles.clone(),
        };
        let made = stft.of(&x.view()).expect("a spectrum");
        let spectra = super::super::lanes::view::<Complex<f64>>(&made).expect("complex");
        assert_eq!(spectra.shape(), stft.shape(&[3, n]));
        let back = Istft {
            axis: 1,
            n,
            size,
            stride,
            nfft: size,
            weights: vec![1.0; size],
            step: 0.5,
            cycles,
        };
        // the plan's bins and windows, no others
        let shape = spectra.shape().to_vec();
        assert!(back.fits(&shape));
        for (axis, more) in [(1, 1), (2, 1), (1, -1)] {
            let mut other = shape.clone();
            other[axis] = other[axis].saturating_add_signed(more);
            assert!(!back.fits(&other), "{other:?}");
        }
        let out = back.of(&spectra).expect("the lanes");
        let out = super::super::lanes::view::<f64>(&out).expect("real");
        for (a, b) in out.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
    }
}
