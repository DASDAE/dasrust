//! A lane less its mean, or less its least-squares line. Lanes that lie
//! across memory are run some neighbours side by side, a row of their
//! samples read and written at once, so a line of memory serves every lane
//! it holds and no lane is copied.

use std::array::from_fn;
use std::cell::Cell;
use std::ops::{Add, Neg};

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis};
use num_traits::Zero;

use super::lanes::{Sample, faulted, in_blocks, like};
use super::ops::{Along, finite, subnormal};
use super::sum::{self, Order};

/// Lanes run side by side, where there are as many: those a line of memory
/// holds a float32 sample of each of.
const LANES: usize = 16;

/// Each lane along `axis` detrended, or else demeaned, as a lane alone is;
/// None where the engine declines one of them, as it declines it alone.
pub(super) fn across<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    op: &Along,
) -> Option<ArrayD<T>> {
    let line = matches!(op, Along::Detrend);
    let order = Order::along(x, axis);
    let mut out = like(x);
    faulted(&mut out);
    let ins: Vec<_> = x.lanes(Axis(axis)).into_iter().collect();
    let mut outs: Vec<_> = out.lanes_mut(Axis(axis)).into_iter().collect();
    let all = in_blocks(&mut outs, LANES, x.len(), |first, outs| {
        let mut at = 0;
        if ins[first..][..outs.len()].iter().any(|&x| subnormal(op, x)) {
            return false;
        }
        while at < outs.len() {
            let (ins, outs) = (&ins[first + at..], &mut outs[at..]);
            let (width, taken) = match beside(ins, outs) {
                16 => (16, levelled::<T, 16>(ins, outs, line, order)),
                8 => (8, levelled::<T, 8>(ins, outs, line, order)),
                4 => (4, levelled::<T, 4>(ins, outs, line, order)),
                2 => (2, levelled::<T, 2>(ins, outs, line, order)),
                _ => (1, levelled::<T, 1>(ins, outs, line, order)),
            };
            if !taken {
                return false;
            }
            at += width;
        }
        true
    });
    all.then_some(out)
}

/// How many of these lanes run side by side: a power of two of them, whose
/// samples follow each other in memory.
fn beside<T>(ins: &[ArrayView1<'_, T>], outs: &[ArrayViewMut1<'_, T>]) -> usize {
    let next = |&k: &usize| {
        ins[k].as_ptr() == ins[0].as_ptr().wrapping_add(k)
            && outs[k].as_ptr() == outs[0].as_ptr().wrapping_add(k)
    };
    let run = 1 + (1..outs.len().min(LANES)).take_while(next).count();
    1 << run.ilog2()
}

/// The first `W` lanes run into `outs`: lanes of one array, and of another
/// laid out as it, so all as long and as far strided, that lie `beside` each
/// other. False where the engine declines one of them.
fn levelled<T: Sample, const W: usize>(
    ins: &[ArrayView1<'_, T>],
    outs: &mut [ArrayViewMut1<'_, T>],
    line: bool,
    order: Order,
) -> bool {
    assert!(ins.len() >= W && outs.len() >= W && ins[0].len() == outs[0].len());
    let (n, mut all_finite) = (ins[0].len(), true);
    let (x, step) = (ins[0].as_ptr(), ins[0].strides()[0]);
    let (out, stride) = (outs[0].as_mut_ptr(), outs[0].strides()[0]);
    // SAFETY: row `k` of the lanes, their `k`-th samples, which follow each
    // other from the first lane's.
    let at = move |k: usize| unsafe { x.offset(k as isize * step).cast::<[T; W]>().read() };
    let put = |k: usize, row: [T; W]| {
        all_finite &= row.iter().fold(true, |all, v| all & v.is_finite());
        // SAFETY: as above, of lanes no other thread holds.
        unsafe { out.offset(k as isize * stride).cast::<[T; W]>().write(row) };
    };
    match line {
        true => detrended(n, at, put),
        false => demeaned(n, order, at, put),
    }
    // finite samples whose mean overflows are numpy's answer all the same
    all_finite || !line && ins[..W].iter().all(|&x| finite(x))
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

/// Samples less their least-squares line, in place, as `Along::Detrend`
/// takes it from a lane.
pub fn detrend<T: Sample>(values: &mut [T]) {
    let values = Cell::from_mut(values).as_slice_of_cells();
    let at = |k: usize| [values[k].get()];
    detrended(values.len(), at, |k, [v]| values[k].set(v));
}

/// `put(k, row)` for each row `at(k)` of `n`, a sample of each lane, less
/// the lanes' least-squares lines, fitted in float64 about their middle.
pub(super) fn detrended<T: Sample, const W: usize>(
    n: usize,
    at: impl Fn(usize) -> [T; W] + Copy,
    mut put: impl FnMut(usize, [T; W]),
) {
    let length = n as f64;
    let Row(totals) = sum::pairwise_of(0..n, &|k| Row(at(k).map(T::wide)));
    let means = totals.map(|total| total / length);
    let middle = (length - 1.0) / 2.0;
    // the sum of squared offsets from the middle, n(n² - 1)/12
    let spread = length * (length * length - 1.0) / 12.0;
    // holds what it reads by value: through references it is a third slower
    let product = move |k: usize| {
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
    use super::super::ops::along;
    use super::*;
    use ndarray::{Array2, Array3, IxDyn, Slice};

    /// The bits of `across` of these samples, and of each lane of them alone.
    fn both<T: Sample>(x: &ArrayViewD<'_, T>, axis: usize, op: &Along) -> [ArrayD<u64>; 2] {
        let order = Order::along(x, axis);
        let mut alone = ArrayD::zeros(IxDyn(x.shape()));
        for (lane, out) in x
            .lanes(Axis(axis))
            .into_iter()
            .zip(alone.lanes_mut(Axis(axis)))
        {
            along(op, lane, out, order);
        }
        [across(x, axis, op).expect("taken"), alone].map(|a| a.mapv(|v: T| v.wide().to_bits()))
    }

    fn value((k, lane): (usize, usize)) -> f64 {
        ((k * 7919 + lane * 31) % 1000) as f64 * 1.1 - 3e2
    }

    #[test]
    fn lanes_side_by_side_are_as_alone() {
        // every width: 31 lanes are 16, 8, 4, 2 and 1
        let x = Array2::from_shape_fn((300, 31), value);
        let single = x.mapv(|v| v as f32);
        let cube = Array3::from_shape_fn((4, 300, 5), |(a, k, b)| value((k, a * 5 + b)));
        // neighbours that do not follow each other in memory, and lanes
        // strided along the axis numpy sums pairwise
        let apart = x.slice(ndarray::s![..;-1, ..;3]);
        let long = Array2::from_shape_fn((3, 600), value);
        let pairwise = long.slice(ndarray::s![.., ..;2]).into_dyn();
        assert_eq!(Order::along(&pairwise, 1), Order::Pairwise);
        for op in [Along::Detrend, Along::Demean] {
            for (x, axis) in [
                (x.view().into_dyn(), 0),
                (cube.view().into_dyn(), 1),
                (apart.into_dyn(), 0),
                (pairwise.view(), 1),
            ] {
                let [found, alone] = both(&x, axis, &op);
                assert_eq!(found, alone);
            }
            let [found, alone] = both(&single.view().into_dyn(), 0, &op);
            assert_eq!(found, alone);
        }
    }

    #[test]
    fn samples_lose_their_line_in_place() {
        for n in [0, 1, 2, 300] {
            let x = ndarray::Array1::from_shape_fn(n, |k| value((k, 3)));
            let (mut out, mut found) = (x.clone(), x.to_vec());
            along(&Along::Detrend, x.view(), out.view_mut(), Order::Pairwise);
            detrend(&mut found);
            assert_eq!(found, out.to_vec());
        }
    }

    #[test]
    fn as_many_lanes_run_as_lie_beside_each_other() {
        let width = |x: ArrayViewD<'_, f64>, lanes: usize| {
            let mut out = like(&x);
            let ins: Vec<_> = x.lanes(Axis(1)).into_iter().take(lanes).collect();
            let outs: Vec<_> = out.lanes_mut(Axis(1)).into_iter().take(lanes).collect();
            beside(&ins, &outs)
        };
        let x = Array3::<f64>::zeros((2, 3, 40)).into_dyn();
        assert_eq!([40, 15, 1].map(|lanes| width(x.view(), lanes)), [16, 8, 1]);
        // sixteen lanes from two groups of eight that lie apart
        let x = Array3::<f64>::zeros((2, 3, 8)).into_dyn();
        assert_eq!(width(x.view(), 16), 8);
        assert_eq!(width(x.slice_axis(Axis(2), Slice::new(0, None, 2)), 4), 1);
    }

    #[test]
    fn lanes_are_declined_as_alone() {
        let mut x = Array2::from_shape_fn((300, 5), value).into_dyn();
        x[[7, 3]] = f64::NAN;
        assert!(across(&x.view(), 0, &Along::Detrend).is_none());
        assert!(across(&x.view(), 0, &Along::Demean).is_none());
        // a lane of subnormal floats is not fitted; a mean may overflow
        x.index_axis_mut(Axis(1), 3).fill(1e-310);
        assert!(across(&x.view(), 0, &Along::Detrend).is_none());
        x.index_axis_mut(Axis(1), 3).fill(f64::MAX);
        assert!(across(&x.view(), 0, &Along::Detrend).is_none());
        let [found, alone] = both(&x.view(), 0, &Along::Demean);
        assert_eq!(found, alone);
    }
}
