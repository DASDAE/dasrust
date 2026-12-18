//! Samples moved, scaled at the ends, taken or padded along an axis:
//! `Patch.roll`, `Patch.taper`, the samples `Patch.decimate` keeps and
//! `Patch.pad`'s constant, each as numpy computes it, bit for bit.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, Slice};

use super::lanes::{Plain, Sample, laid, like};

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

/// A lane of lags rolled by half its length, as `numpy.roll` rolls it, and
/// each sample divided by `step` in the data's float, in one pass
/// (`Patch.correlate_shift`).
pub fn lagged<T: Sample>(x: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, step: f64) {
    let n = x.len();
    let (s, d) = (n / 2, T::narrow(step));
    let divided = |mut o: ArrayViewMut1<'_, T>, x: ArrayView1<'_, T>| {
        o.zip_mut_with(&x, |o, &v| *o = v / d);
    };
    divided(
        out.slice_axis_mut(Axis(0), Slice::from(s..)),
        x.slice_axis(Axis(0), Slice::from(..n - s)),
    );
    divided(
        out.slice_axis_mut(Axis(0), Slice::from(..s)),
        x.slice_axis(Axis(0), Slice::from(n - s..)),
    );
}

/// Every `factor`-th sample along `axis` from the first, copied into an
/// array laid out as the taken samples lie (numpy's copy of the slice).
pub fn taken<T: Plain>(x: &ArrayViewD<'_, T>, axis: usize, factor: usize) -> ArrayD<T> {
    let view = x.slice_axis(Axis(axis), Slice::new(0, None, factor as isize));
    let mut out = like(&view);
    out.assign(&view);
    out
}

/// numpy's `pad` with a constant (`Patch.pad`): a new array, C-ordered
/// (F-ordered where the data lie so alone, as numpy's), holding the data
/// with `value` around them, `widths[a]` samples before and after along
/// axis `a`.
pub fn padded<T: Sample>(
    x: &ArrayViewD<'_, T>,
    widths: &[(usize, usize)],
    value: f64,
) -> ArrayD<T> {
    let shape: Vec<usize> = (x.shape().iter().zip(widths))
        .map(|(n, (before, after))| before + n + after)
        .collect();
    let fortran = !x.is_standard_layout() && x.t().is_standard_layout();
    let order: Vec<usize> = match fortran {
        true => (0..shape.len()).rev().collect(),
        false => (0..shape.len()).collect(),
    };
    let mut out = laid::<T>(&shape, &order);
    padded_into(x, widths, value, true, out.view_mut());
    out
}

/// The data with `value` around them into `out`, of the padded shape,
/// which the engine hands it: the value cast to the data's float, as numpy
/// casts it, written along each axis's margins only, and not at all where
/// `out` holds zeros already and the value is zero.
pub fn padded_into<T: Sample>(
    x: &ArrayViewD<'_, T>,
    widths: &[(usize, usize)],
    value: f64,
    zeroed: bool,
    mut out: ArrayViewMutD<'_, T>,
) {
    let inner = |a: usize| widths[a].0..widths[a].0 + x.len_of(Axis(a));
    if !(zeroed && value == 0.0 && value.is_sign_positive()) {
        for a in 0..x.ndim() {
            let (before, after) = (inner(a).start, inner(a).end);
            out.slice_axis_mut(Axis(a), Slice::from(..before))
                .fill(T::narrow(value));
            out.slice_axis_mut(Axis(a), Slice::from(after..))
                .fill(T::narrow(value));
        }
    }
    out.slice_each_axis_mut(|ax| Slice::from(inner(ax.axis.index())))
        .assign(x);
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
    fn pads_with_the_constant() {
        let x = arr2(&[[1f32, 2.0], [3.0, 4.0]]).into_dyn();
        let out = padded(&x.view(), &[(1, 0), (0, 2)], 9.0);
        let rows: Vec<f32> = out.iter().copied().collect();
        assert_eq!(
            rows,
            [9.0, 9.0, 9.0, 9.0, 1.0, 2.0, 9.0, 9.0, 3.0, 4.0, 9.0, 9.0]
        );
        // F-ordered data come out F-ordered, as numpy's
        let f = x.t().to_owned();
        assert!(
            padded(&f.view(), &[(0, 0), (1, 1)], 0.0)
                .t()
                .is_standard_layout()
        );
    }

    #[test]
    fn takes_every_factor_th() {
        let x = arr2(&[[0f32, 1.0, 2.0, 3.0, 4.0]]).into_dyn();
        let out = taken(&x.view(), 1, 2);
        assert_eq!(out.iter().copied().collect::<Vec<_>>(), [0.0, 2.0, 4.0]);
    }
}
