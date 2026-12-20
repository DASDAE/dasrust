//! A lane less its mean, or less its least-squares line. Lanes that lie
//! across memory are run some neighbours side by side, a row of their
//! samples read and written at once, so a line of memory serves every lane
//! it holds and no lane is copied.

use std::array::from_fn;
use std::ops::{Add, Neg};

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis};
use num_traits::Zero;

use super::lanes::{Sample, faulted, in_blocks, like};
use super::sum::{self, Order};

/// Lanes run side by side, where there are as many: those a line of memory
/// holds a float32 sample of each of.
const LANES: usize = 16;

/// Each lane along `axis` less its mean, or its line, as a lane alone gives
/// it; None where a result is not finite, as it is of any lane that is not.
pub(super) fn across<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    line: bool,
) -> Option<ArrayD<T>> {
    let order = Order::along(x, axis);
    let mut out = like(x);
    faulted(&mut out);
    let ins: Vec<_> = x.lanes(Axis(axis)).into_iter().collect();
    let mut outs: Vec<_> = out.lanes_mut(Axis(axis)).into_iter().collect();
    let all = in_blocks(&mut outs, LANES, x.len(), |first, outs| {
        let mut at = 0;
        while at < outs.len() {
            let (ins, outs) = (&ins[first + at..], &mut outs[at..]);
            let (width, finite) = match beside(ins, outs) {
                16 => (16, levelled::<T, 16>(ins, outs, line, order)),
                8 => (8, levelled::<T, 8>(ins, outs, line, order)),
                4 => (4, levelled::<T, 4>(ins, outs, line, order)),
                2 => (2, levelled::<T, 2>(ins, outs, line, order)),
                _ => (1, levelled::<T, 1>(ins, outs, line, order)),
            };
            if !finite {
                return false;
            }
            at += width;
        }
        true
    });
    all.then_some(out)
}

/// How many of these lanes run side by side: a power of two, and one where
/// their samples do not follow each other in memory.
fn beside<T>(ins: &[ArrayView1<'_, T>], outs: &[ArrayViewMut1<'_, T>]) -> usize {
    let width = 1 << outs.len().min(LANES).ilog2();
    let next = |k: usize| {
        ins[k].as_ptr() == ins[0].as_ptr().wrapping_add(k)
            && outs[k].as_ptr() == outs[0].as_ptr().wrapping_add(k)
    };
    match (1..width).all(next) {
        true => width,
        false => 1,
    }
}

/// The first `W` lanes, which lie beside each other, run into `outs`; false
/// where a result is not finite.
fn levelled<T: Sample, const W: usize>(
    ins: &[ArrayView1<'_, T>],
    outs: &mut [ArrayViewMut1<'_, T>],
    line: bool,
    order: Order,
) -> bool {
    assert!(ins.len() >= W && outs.len() >= W && ins[0].len() == outs[0].len());
    let (n, mut finite) = (ins[0].len(), true);
    let (x, step) = (ins[0].as_ptr(), ins[0].strides()[0]);
    let (out, stride) = (outs[0].as_mut_ptr(), outs[0].strides()[0]);
    // SAFETY: row `k` of the lanes, their `k`-th samples, which follow each
    // other from the first lane's (`beside`).
    let at = |k: usize| unsafe { x.offset(k as isize * step).cast::<[T; W]>().read() };
    let put = |k: usize, row: [T; W]| {
        finite &= row.iter().fold(true, |all, v| all & v.is_finite());
        // SAFETY: as above, of lanes no other thread holds.
        unsafe { out.offset(k as isize * stride).cast::<[T; W]>().write(row) };
    };
    match line {
        true => detrended(n, at, put),
        false => demeaned(n, order, at, put),
    }
    finite
}

/// `put(k, row)` for each row `at(k)` of `n`, a sample of each lane, less
/// the lanes' means.
fn demeaned<T: Sample, const W: usize>(
    n: usize,
    order: Order,
    at: impl Fn(usize) -> [T; W],
    mut put: impl FnMut(usize, [T; W]),
) {
    let Row(totals) = sum::of(n, order, &|k| Row(at(k)));
    let means = totals.map(|total| T::narrow(total.wide() / n as f64));
    for k in 0..n {
        let x = at(k);
        put(k, from_fn(|lane| x[lane] - means[lane]));
    }
}

/// `put(k, row)` for each row `at(k)` of `n`, a sample of each lane, less
/// the lanes' least-squares lines, fitted in float64 about their middle.
pub(super) fn detrended<T: Sample, const W: usize>(
    n: usize,
    at: impl Fn(usize) -> [T; W],
    mut put: impl FnMut(usize, [T; W]),
) {
    let length = n as f64;
    let Row(totals) = sum::pairwise_of(0..n, &|k| Row(at(k).map(T::wide)));
    let means = totals.map(|total| total / length);
    let middle = (length - 1.0) / 2.0;
    // the sum of squared offsets from the middle, n(n² - 1)/12
    let spread = length * (length * length - 1.0) / 12.0;
    let product = |k: usize| {
        let (offset, x) = (k as f64 - middle, at(k));
        Row(from_fn(|lane| offset * (x[lane].wide() - means[lane])))
    };
    let slopes = match n {
        0 | 1 => [0.0; W],
        _ => sum::pairwise_of(0..n, &product)
            .0
            .map(|total| total / spread),
    };
    for k in 0..n {
        let (offset, x) = (k as f64 - middle, at(k));
        put(
            k,
            from_fn(|lane| T::narrow(x[lane].wide() - (means[lane] + slopes[lane] * offset))),
        );
    }
}

/// A sample of each of some lanes, each summed apart.
#[derive(Clone, Copy)]
struct Row<T, const W: usize>([T; W]);

impl<T: Sample, const W: usize> Add for Row<T, W> {
    type Output = Self;

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Row(from_fn(|lane| self.0[lane] + other.0[lane]))
    }
}

impl<T: Sample, const W: usize> Neg for Row<T, W> {
    type Output = Self;

    fn neg(self) -> Self {
        Row(self.0.map(T::neg))
    }
}

impl<T: Sample, const W: usize> Zero for Row<T, W> {
    fn zero() -> Self {
        Row([T::zero(); W])
    }

    fn is_zero(&self) -> bool {
        self.0.iter().all(|v| *v == T::zero())
    }
}

#[cfg(test)]
mod tests {
    use super::super::ops::{Along, along};
    use super::*;
    use ndarray::{Array2, Array3, IxDyn};

    /// `across` of these samples, and each lane of them alone.
    fn both<T: Sample>(x: &ArrayViewD<'_, T>, axis: usize, line: bool) -> [ArrayD<T>; 2] {
        let op = if line { Along::Detrend } else { Along::Demean };
        let order = Order::along(x, axis);
        let mut alone = ArrayD::zeros(IxDyn(x.shape()));
        for (lane, out) in x
            .lanes(Axis(axis))
            .into_iter()
            .zip(alone.lanes_mut(Axis(axis)))
        {
            along(&op, lane, out, order);
        }
        [across(x, axis, line).expect("finite"), alone]
    }

    #[test]
    fn lanes_side_by_side_are_as_alone() {
        // every width: 31 lanes are 16, 8, 4, 2 and 1
        let value = |(k, lane): (usize, usize)| ((k * 7919 + lane * 31) % 1000) as f64 * 1.1 - 3e2;
        let x = Array2::from_shape_fn((300, 31), value);
        let single = x.mapv(|v| v as f32);
        // neighbours that do not follow each other in memory
        let apart = x.slice(ndarray::s![..;-1, ..;3]);
        let cube = Array3::from_shape_fn((4, 300, 5), |(a, k, b)| value((k, a * 5 + b)));
        for line in [true, false] {
            for (x, axis) in [
                (x.view().into_dyn(), 0),
                (apart.into_dyn(), 0),
                (cube.view().into_dyn(), 1),
            ] {
                let [found, alone] = both(&x, axis, line);
                assert_eq!(found, alone);
            }
            let [found, alone] = both(&single.view().into_dyn(), 0, line);
            assert_eq!(found, alone);
        }
        let mut holed = x;
        holed[[7, 3]] = f64::NAN;
        assert!(across(&holed.view().into_dyn(), 0, true).is_none());
    }
}
