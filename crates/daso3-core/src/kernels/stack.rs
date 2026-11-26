//! dascore's `phase_weighted_stack`, as its numpy kernel computes it: the
//! analytic signal along the transform axis (the engine's `hilbert`,
//! within the FFT bound of scipy's), each sample over its magnitude (numpy's,
//! at least the float's epsilon), the phasors' mean along the stack axis,
//! its magnitude to the power, times the data's mean along the stack axis.
//! Within a bound (`docs/deviations.md`): the FFT's rounding of each sample
//! over its magnitude, as the phasors carry it.

use ndarray::{ArrayD, ArrayView1, Axis, Zip};
use realfft::FftNum;
use realfft::num_complex::Complex;

use super::dense::Dense;
use super::describe::{magnitude, magnitudes};
use super::lanes::{Sample, all_finite, laid, view};
use super::ops::Float;
use super::spectral::Spectral;
use super::sum::{self, Order};

/// A phase weighted stack along `stack`, the phases along `transform`.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseStack {
    pub transform: usize,
    pub stack: usize,
    pub power: f64,
    pub squeeze: bool,
}

impl PhaseStack {
    /// Whether it runs on data of `shape`: two distinct axes, neither empty.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let n = shape.len();
        self.transform != self.stack
            && self.transform < n
            && self.stack < n
            && shape[self.transform] > 0
            && shape[self.stack] > 0
    }

    /// The shape of the stack of data of `shape`.
    pub fn shape(&self, shape: &[usize]) -> Vec<usize> {
        let mut out = shape.to_vec();
        match self.squeeze {
            true => drop(out.remove(self.stack)),
            false => out[self.stack] = 1,
        }
        out
    }

    /// The stack of `input`, of `float`, C-ordered; None where the engine
    /// declines it (samples not finite, a transform it does not take).
    pub fn stacked<T: Sample + FftNum>(&self, input: &Dense, float: Float) -> Option<ArrayD<T>> {
        let x = view::<T>(input)?;
        if !self.fits(x.shape()) || !all_finite(&x) {
            return None;
        }
        let analytic = Spectral::Hilbert.run(input, self.transform, float)?;
        let a = view::<Complex<T>>(&analytic)?;
        // each sample's magnitude, as numpy's loop makes it, in one pass
        let values = a.as_slice()?;
        let mut amplitudes = vec![T::zero(); values.len()];
        magnitudes(values, &mut amplitudes, |m| m);
        let amplitudes = ndarray::ArrayView::from_shape(a.raw_dim(), &amplitudes).ok()?;
        let mut kept = x.shape().to_vec();
        kept[self.stack] = 1;
        let order: Vec<usize> = (0..kept.len()).collect();
        let mut out = laid::<T>(&kept, &order);
        let m = x.shape()[self.stack] as f64;
        let eps = T::epsilon();
        // numpy's orders: the data's as they lie, the phasors' as the
        // analytic signal lies (C order)
        let data_order = Order::along(&x, self.stack);
        let phasor_order = Order::along(&a, self.stack);
        // the weight of a phasors' mean, and the stack of a data sum
        let finish = |re: T, im: T, total: T| -> T {
            let mean = Complex::new(T::narrow(re.wide() / m), T::narrow(im.wide() / m));
            let coherence = magnitude(mean);
            // numpy squares for a power of two
            let weight = match self.power == 2.0 {
                true => coherence * coherence,
                false => T::narrow(coherence.wide().powf(self.power)),
            };
            T::narrow(total.wide() / m) * weight
        };
        let mut flat = out.index_axis_mut(Axis(self.stack), 0);
        if (data_order, phasor_order) == (Order::InOrder, Order::InOrder) {
            // across the stack's rows in order, as numpy runs a reduction of
            // an axis not innermost: each row read whole into running sums
            let rest = flat.raw_dim();
            let (mut re, mut im, mut total) = (
                ArrayD::<T>::zeros(rest.clone()),
                ArrayD::<T>::zeros(rest.clone()),
                ArrayD::<T>::zeros(rest),
            );
            let rows = a.axis_iter(Axis(self.stack));
            let rows = rows.zip(amplitudes.axis_iter(Axis(self.stack)));
            for ((row, amps), data) in rows.zip(x.axis_iter(Axis(self.stack))) {
                Zip::from(&mut re)
                    .and(&mut im)
                    .and(&mut total)
                    .and(&row)
                    .and(&amps)
                    .and(&data)
                    .for_each(|re, im, total, c, amp, v| {
                        let amp = amp.max(eps);
                        *re = *re + c.re / amp;
                        *im = *im + c.im / amp;
                        *total = *total + *v;
                    });
            }
            Zip::from(&mut flat)
                .and(&re)
                .and(&im)
                .and(&total)
                .for_each(|o, &re, &im, &total| *o = finish(re, im, total));
        } else {
            // along each lane, summed as numpy sums the layout it lies in
            let stack = |out: &mut T,
                         lane: ArrayView1<'_, Complex<T>>,
                         amps: ArrayView1<'_, T>,
                         data: ArrayView1<'_, T>| {
                let mut re = Vec::with_capacity(lane.len());
                let mut im = Vec::with_capacity(lane.len());
                for (c, a) in lane.iter().zip(amps) {
                    let amp = a.max(eps);
                    re.push(c.re / amp);
                    im.push(c.im / amp);
                }
                let part = |v: &[T]| sum::lane(ArrayView1::from(v), phasor_order);
                *out = finish(part(&re), part(&im), sum::lane(data, data_order));
            };
            let zip = Zip::from(&mut flat)
                .and(a.lanes(Axis(self.stack)))
                .and(amplitudes.lanes(Axis(self.stack)))
                .and(x.lanes(Axis(self.stack)));
            #[cfg(not(target_family = "wasm"))]
            if crate::pool::splits(x.len()) {
                crate::pool::install(|| zip.par_for_each(stack));
            } else {
                zip.for_each(stack);
            }
            #[cfg(target_family = "wasm")]
            zip.for_each(stack);
        }
        Some(match self.squeeze {
            true => out.index_axis_move(Axis(self.stack), 0),
            false => out,
        })
    }
}
