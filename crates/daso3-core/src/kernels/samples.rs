//! Samples moved, scaled at the ends or taken along an axis: `Patch.roll`,
//! `Patch.taper` and the samples `Patch.decimate` keeps, each as numpy
//! computes it, bit for bit.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis, Slice};

use super::lanes::{Plain, Sample, like};

/// The ends of a lane scaled by ramps (`Patch.taper`): the first
/// `head.len()` samples by `head`, the last `tail.len()` by `tail`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ramps {
    pub head: Vec<f64>,
    pub tail: Vec<f64>,
}

impl Ramps {
    /// Whether the ramps fit a lane of `n` samples without overlapping.
    pub fn fits(&self, n: usize) -> bool {
        self.head.len() + self.tail.len() <= n
    }
}

/// A lane with its ends scaled: each sample times its ramp in float64,
/// rounded to the data's float, as numpy scales a float32 copy by float64
/// ramps.
pub fn tapered<T: Sample>(x: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, ramps: &Ramps) {
    out.assign(&x);
    let scale = |o: &mut T, r: &f64| *o = T::narrow(o.wide() * r);
    let (head, tail) = (ramps.head.len(), x.len() - ramps.tail.len());
    let mut start = out.slice_axis_mut(Axis(0), Slice::from(..head));
    start
        .iter_mut()
        .zip(&ramps.head)
        .for_each(|(o, r)| scale(o, r));
    let mut end = out.slice_axis_mut(Axis(0), Slice::from(tail..));
    end.iter_mut()
        .zip(&ramps.tail)
        .for_each(|(o, r)| scale(o, r));
}

/// A lane rolled by `shift` samples, as `numpy.roll` rolls it: sample `i`
/// lands at `(i + shift) mod n`.
pub fn rolled<T: Sample>(x: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, shift: i64) {
    let n = x.len();
    let s = shift.rem_euclid(n as i64) as usize;
    let (head, tail) = (Slice::from(..n - s), Slice::from(n - s..));
    out.slice_axis_mut(Axis(0), Slice::from(s..))
        .assign(&x.slice_axis(Axis(0), head));
    out.slice_axis_mut(Axis(0), Slice::from(..s))
        .assign(&x.slice_axis(Axis(0), tail));
}

/// Every `factor`-th sample along `axis` from the first, copied into an
/// array laid out as the taken samples lie (numpy's copy of the slice).
pub fn taken<T: Plain>(x: &ArrayViewD<'_, T>, axis: usize, factor: usize) -> ArrayD<T> {
    let view = x.slice_axis(Axis(axis), Slice::new(0, None, factor as isize));
    let mut out = like(&view);
    out.assign(&view);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, arr1, arr2};

    #[test]
    fn rolls_and_tapers_follow_numpy() {
        let x = arr1(&[1.0f64, 2.0, 3.0, 4.0]);
        let mut out = Array1::zeros(4);
        rolled(x.view(), out.view_mut(), -5);
        assert_eq!(out.to_vec(), [2.0, 3.0, 4.0, 1.0]);
        let ramps = Ramps {
            head: vec![0.5],
            tail: vec![0.25],
        };
        assert!(ramps.fits(2) && !ramps.fits(1));
        tapered(x.view(), out.view_mut(), &ramps);
        assert_eq!(out.to_vec(), [0.5, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn takes_every_factor_th() {
        let x = arr2(&[[0f32, 1.0, 2.0, 3.0, 4.0]]).into_dyn();
        let out = taken(&x.view(), 1, 2);
        assert_eq!(out.iter().copied().collect::<Vec<_>>(), [0.0, 2.0, 4.0]);
    }
}
