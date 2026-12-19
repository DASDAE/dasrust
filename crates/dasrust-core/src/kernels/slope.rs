//! dascore's `slope_filter` of real two-axis data: the 2-D spectrum
//! (padded as dascore pads it), times the mask of slopes dascore plans, the
//! inverse, its real part, trimmed. The real part of an inverse is the
//! inverse of the spectrum's Hermitian part, and a real input's spectrum is
//! Hermitian, so the engine transforms one-sided along the second axis
//! (realfft), complex along the first (rustfft), and masks each bin by the
//! mean of the mask at it and at its mirror: half the transforms, the same
//! result. In float64 throughout, as dascore's mask makes the spectra of
//! float64 data (float32 data dascore transforms, masks and transforms back
//! in single precision, which the engine's result is cast to), with the
//! step dascore scales the spectrum by and divides out again left out.
//! Within a bound (`docs/deviations.md`): the FFTs' rounding of the input's
//! largest magnitude.

use ndarray::{ArrayD, ArrayViewD, Axis, IxDyn};
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use rustfft::FftPlanner;

use super::lanes::{Sample, all_finite};

/// Columns a task transforms together, gathered from the rows they cross.
const BLOCK: usize = 32;

/// dascore's slope filter plan for two-axis data.
#[derive(Clone, Debug, PartialEq)]
pub struct SlopeMask {
    /// Zeros before and after along each axis.
    pub pad: [(usize, usize); 2],
    /// The span of the inverse kept along each axis.
    pub keep: [(usize, usize); 2],
    /// The padded shape the spectrum has.
    pub sizes: [usize; 2],
    /// The mask, C-ordered over the centred spectrum (`fftshift`'s order);
    /// float32's values for float32 data.
    pub mask: Vec<f64>,
    /// The step dascore scales the spectrum by (in the data's float).
    pub step: f64,
}

/// A raw pointer the tasks write through at once, each its own samples.
struct Shared(*mut Complex<f64>);

// SAFETY: each task writes only its own columns (or rows), which no other
// task reads or writes meanwhile.
unsafe impl Sync for Shared {}

impl Shared {
    /// The sample `at` in.
    ///
    /// # Safety
    /// `at` lies inside the allocation, and no other task holds it.
    #[allow(clippy::mut_from_ref)]
    unsafe fn at(&self, at: usize) -> &mut Complex<f64> {
        // SAFETY: the caller's contract.
        unsafe { &mut *self.0.add(at) }
    }
}

impl SlopeMask {
    /// Whether it runs on data of `shape`: two axes, padded to the sizes,
    /// the spans kept within them and the mask of their shape.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let [m0, m1] = self.sizes;
        shape.len() == 2
            && (0..2).all(|a| {
                let (before, after) = self.pad[a];
                let (start, stop) = self.keep[a];
                shape[a] > 0
                    && before + shape[a] + after == self.sizes[a]
                    && start < stop
                    && stop <= self.sizes[a]
            })
            && self.mask.len() == m0 * m1
    }

    /// The shape of the result.
    pub fn shape(&self) -> Vec<usize> {
        self.keep.iter().map(|(start, stop)| stop - start).collect()
    }

    /// The mask's value at unshifted bins `(u0, u1)`, averaged with its
    /// mirror's.
    fn symmetric(&self, u0: usize, u1: usize) -> f64 {
        let [m0, m1] = self.sizes;
        let centred = |u: usize, m: usize| (u + m / 2) % m;
        let at = |u0: usize, u1: usize| self.mask[centred(u0, m0) * m1 + centred(u1, m1)];
        0.5 * (at(u0, u1) + at((m0 - u0) % m0, (m1 - u1) % m1))
    }

    /// The filtered data, float64, C-ordered; None where a sample is not
    /// finite.
    pub fn filtered<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<f64>> {
        if !self.fits(x.shape()) || !all_finite(x) {
            return None;
        }
        let [m0, m1] = self.sizes;
        // dascore transforms the data in their float, times the step: where
        // that could overflow (the bins are at most the samples' sum), or
        // the transform lies whole among the subnormal floats, before the
        // step or after it, its result is numpy's
        let top = x.iter().fold(0.0f64, |a, v| a.max(v.wide().abs()));
        let bound = (m0 * m1) as f64 * top;
        let tiny = (T::min_positive_value() / T::epsilon()).wide();
        let past = bound * self.step.abs().max(1.0) > T::max_value().wide() / 2.0;
        if past || (top > 0.0 && bound.min(bound * self.step.abs()) < tiny) {
            return None;
        }
        let bins = m1 / 2 + 1;
        let zero = Complex::new(0.0, 0.0);
        let mut half = vec![zero; m0 * bins];
        let rows = RealFftPlanner::<f64>::new().plan_fft_forward(m1);
        let large = crate::pool::splits(m0 * m1);
        let (before0, before1) = (self.pad[0].0, self.pad[1].0);
        // each row one-sided, the padded rows zeros
        let row = |r: usize, out: &mut [Complex<f64>], held: &mut (Vec<f64>, Vec<Complex<f64>>)| {
            let (input, scratch) = held;
            let Some(i) = r.checked_sub(before0).filter(|&i| i < x.shape()[0]) else {
                return;
            };
            input.fill(0.0);
            for (o, v) in input[before1..].iter_mut().zip(x.index_axis(Axis(0), i)) {
                *o = v.wide();
            }
            (rows.process_with_scratch(input, out, scratch)).expect("the lengths");
        };
        let held = || (vec![0.0; m1], vec![zero; rows.get_scratch_len()]);
        each_chunk(&mut half, bins, large, held, row);
        // each block of columns forward, masked and back, in place
        let forward = FftPlanner::<f64>::new().plan_fft_forward(m0);
        let back = FftPlanner::<f64>::new().plan_fft_inverse(m0);
        let need = forward
            .get_inplace_scratch_len()
            .max(back.get_inplace_scratch_len());
        let shared = Shared(half.as_mut_ptr());
        let columns = |first: usize, held: &mut (Vec<Complex<f64>>, Vec<Complex<f64>>)| {
            let (buffer, scratch) = held;
            let count = BLOCK.min(bins - first);
            for u0 in 0..m0 {
                for j in 0..count {
                    // SAFETY: inside `half`; this task's own columns.
                    buffer[j * m0 + u0] = unsafe { *shared.at(u0 * bins + first + j) };
                }
            }
            for j in 0..count {
                let column = &mut buffer[j * m0..(j + 1) * m0];
                forward.process_with_scratch(column, scratch);
                for (u0, c) in column.iter_mut().enumerate() {
                    *c *= self.symmetric(u0, first + j);
                }
                back.process_with_scratch(column, scratch);
            }
            for u0 in 0..m0 {
                for j in 0..count {
                    // SAFETY: as above.
                    unsafe { *shared.at(u0 * bins + first + j) = buffer[j * m0 + u0] };
                }
            }
        };
        let held = || (vec![zero; BLOCK * m0], vec![zero; need]);
        let firsts: Vec<usize> = (0..bins).step_by(BLOCK).collect();
        each_of(&firsts, large, held, |held, &first| columns(first, held));
        // each kept row back to real samples, scaled and trimmed
        let shape = self.shape();
        let mut out = vec![0.0; shape[0] * shape[1]];
        let inverse = RealFftPlanner::<f64>::new().plan_fft_inverse(m1);
        let norm = 1.0 / (m0 as f64 * m1 as f64);
        let (start0, (start1, stop1)) = (self.keep[0].0, self.keep[1]);
        let half = &half;
        let back_row =
            |i: usize,
             out: &mut [f64],
             held: &mut (Vec<Complex<f64>>, Vec<f64>, Vec<Complex<f64>>)| {
                let (spectrum, lane, scratch) = held;
                let r = start0 + i;
                spectrum.copy_from_slice(&half[r * bins..(r + 1) * bins]);
                spectrum[0].im = 0.0;
                if m1.is_multiple_of(2) {
                    spectrum[m1 / 2].im = 0.0;
                }
                (inverse.process_with_scratch(spectrum, lane, scratch)).expect("the lengths");
                for (o, v) in out.iter_mut().zip(&lane[start1..stop1]) {
                    *o = v * norm;
                }
            };
        let held = || {
            let scratch = inverse.get_scratch_len();
            (vec![zero; bins], vec![0.0; m1], vec![zero; scratch])
        };
        each_chunk(&mut out, shape[1], large, held, back_row);
        let made = ArrayD::from_shape_vec(IxDyn(&shape), out).expect("the shape");
        Some(made).filter(|o| o.iter().all(|v| v.is_finite()))
    }
}

/// `f(k, chunk, held)` for each `length`-long chunk `k` of `values`, on
/// the engine's pool where `large`, each task's scratch made by `init`.
fn each_chunk<U: Send, H>(
    values: &mut [U],
    length: usize,
    large: bool,
    init: impl Fn() -> H + Sync + Send,
    f: impl Fn(usize, &mut [U], &mut H) + Sync + Send,
) {
    #[cfg(not(target_family = "wasm"))]
    if large {
        use rayon::prelude::*;
        crate::pool::install(|| {
            values
                .par_chunks_mut(length)
                .enumerate()
                .for_each_init(&init, |held, (k, chunk)| f(k, chunk, held))
        });
        return;
    }
    let _ = large;
    let mut held = init();
    for (k, chunk) in values.chunks_mut(length).enumerate() {
        f(k, chunk, &mut held);
    }
}

/// `f(held, item)` for each item, on the engine's pool where `large`.
fn each_of<I: Sync, H>(
    items: &[I],
    large: bool,
    init: impl Fn() -> H + Sync + Send,
    f: impl Fn(&mut H, &I) + Sync + Send,
) {
    #[cfg(not(target_family = "wasm"))]
    if large {
        use rayon::prelude::*;
        crate::pool::install(|| items.par_iter().for_each_init(&init, &f));
        return;
    }
    let _ = large;
    let mut held = init();
    for item in items {
        f(&mut held, item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_all_pass_mask_gives_the_data_back() {
        // the second shape, padded, has more one-sided bins than a block
        let cases = [([6, 8], [(0, 0), (0, 0)]), ([3, 61], [(1, 0), (2, 1)])];
        for (shape, pad) in cases {
            let values: Vec<f64> = (0..shape[0] * shape[1])
                .map(|k| ((k * 7) % 11) as f64 - 5.0)
                .collect();
            let x = ArrayD::from_shape_vec(IxDyn(&shape), values).unwrap();
            let sizes = [0, 1].map(|a| pad[a].0 + shape[a] + pad[a].1);
            let mut plan = SlopeMask {
                pad,
                keep: [0, 1].map(|a| (pad[a].0, pad[a].0 + shape[a])),
                sizes,
                mask: vec![1.0; sizes[0] * sizes[1]],
                step: 1.0,
            };
            let out = plan.filtered(&x.view()).unwrap();
            assert_eq!(out.shape(), &shape);
            assert!(
                out.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-12),
                "{shape:?}"
            );
            // and a mask passing nothing gives nothing
            plan.mask.fill(0.0);
            let out = plan.filtered(&x.view()).unwrap();
            assert!(out.iter().all(|v| *v == 0.0), "{shape:?}");
        }
    }
}
