//! Sums in numpy's order, so a sum matches numpy's bit for bit: a lane
//! that is the innermost of a C-ordered array is summed pairwise, in
//! blocks of 128 with eight running sums (numpy's `pairwise_sum`); a lane
//! across rows is summed in order from its first sample, as numpy adds
//! one row into the next.

use std::ops::{Neg, Range};

use ndarray::{ArrayView1, ArrayViewD};
use num_traits::Zero;

use super::lanes::{Sample, k_order};

const BLOCK: usize = 128;

/// What is summed: a number, or one of each of several lanes.
pub trait Term: Copy + Zero + Neg<Output = Self> {}

impl<T: Copy + Zero + Neg<Output = T>> Term for T {}

/// numpy's pairwise sum of contiguous values.
pub fn pairwise<T: Term>(values: &[T]) -> T {
    let n = values.len();
    if n < 8 {
        return values.iter().fold(-T::zero(), |acc, &x| acc + x);
    }
    if n <= BLOCK {
        let mut r = [T::zero(); 8];
        r.copy_from_slice(&values[..8]);
        let whole = n - n % 8;
        for chunk in values[8..whole].as_chunks::<8>().0 {
            for (acc, &x) in r.iter_mut().zip(chunk) {
                *acc = *acc + x;
            }
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &values[whole..] {
            res = res + x;
        }
        return res;
    }
    let half = halved(n);
    pairwise(&values[..half]) + pairwise(&values[half..])
}

/// Where numpy cuts a sum of `n` values in two.
fn halved(n: usize) -> usize {
    n / 2 - n / 2 % 8
}

/// `pairwise` of `f` of each of these places, which holds no more than a
/// block of them at a time.
pub fn pairwise_of<T: Term>(at: Range<usize>, f: &impl Fn(usize) -> T) -> T {
    let n = at.len();
    if n <= BLOCK {
        let mut held = [T::zero(); BLOCK];
        for (v, k) in held.iter_mut().zip(at) {
            *v = f(k);
        }
        return pairwise(&held[..n]);
    }
    let middle = at.start + halved(n);
    pairwise_of(at.start..middle, f) + pairwise_of(middle..at.end, f)
}

/// The order numpy sums a lane in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Pairwise,
    InOrder,
}

impl Order {
    /// numpy's order along `axis` of `x`. Its NaN-skipping reductions sum
    /// a copy of the data laid out in order K, so the order is that copy's:
    /// pairwise where the axis is the fastest-varying of the axes longer
    /// than one (ties going to the later axis, as C order breaks them),
    /// whichever way it runs; else in order from the first sample, a row
    /// into the next.
    pub fn along<T>(x: &ArrayViewD<'_, T>, axis: usize) -> Order {
        let fastest = k_order(x.strides())
            .into_iter()
            .rev()
            .find(|&a| x.shape()[a] > 1);
        match fastest.is_none_or(|a| a == axis) {
            true => Order::Pairwise,
            false => Order::InOrder,
        }
    }
}

/// The sum of `f` of each of `n` places, in numpy's order.
pub fn of<T: Term>(n: usize, order: Order, f: &impl Fn(usize) -> T) -> T {
    match order {
        Order::InOrder => (0..n).fold(T::zero(), |acc, k| acc + f(k)),
        Order::Pairwise => T::zero() + pairwise_of(0..n, f),
    }
}

/// The sum of `f` of each sample of a lane, in numpy's order.
pub fn lane_of<T: Sample>(lane: ArrayView1<'_, T>, order: Order, f: impl Fn(T) -> T) -> T {
    match lane.as_slice() {
        Some(values) => of(values.len(), order, &|k| f(values[k])),
        None => of(lane.len(), order, &|k| f(lane[k])),
    }
}

/// A lane's sum, in numpy's order.
pub fn lane<T: Sample>(lane: ArrayView1<'_, T>, order: Order) -> T {
    match (order, lane.as_slice()) {
        // numpy's reduction starts from its identity, +0
        (Order::Pairwise, Some(values)) => T::zero() + pairwise(values),
        _ => lane_of(lane, order, |x| x),
    }
}

/// numpy's mean of the samples of a lane but NaN (`nanmean`): their sum
/// over their count; NaN where it holds none.
pub fn mean<T: Sample>(lane: ArrayView1<'_, T>, order: Order) -> T {
    averaged(self::lane(lane, order), lane, order, |x| x)
}

/// `total`, the sum of `f` of each sample of a lane, over their count,
/// divided in float64 and rounded back (`_divide_by_count`). A sum of NaN
/// is made again without the samples that are: every lane pays for one sum,
/// and only a lane with a sample missing for a second.
fn averaged<T: Sample>(total: T, lane: ArrayView1<'_, T>, order: Order, f: impl Fn(T) -> T) -> T {
    if !total.is_nan() {
        return T::narrow(total.wide() / lane.len() as f64);
    }
    let count = lane.iter().filter(|x| !x.is_nan()).count();
    T::narrow(valid_of(lane, order, f).wide() / count as f64)
}

/// numpy's sum of `f` of each sample but NaN (`nansum`), which adds nothing.
pub fn valid_of<T: Sample>(lane: ArrayView1<'_, T>, order: Order, f: impl Fn(T) -> T) -> T {
    let or_zero = |x: T| if x.is_nan() { T::zero() } else { f(x) };
    lane_of(lane, order, or_zero)
}

/// numpy's population standard deviation of the samples of a lane but NaN
/// (`nanvar`, ddof 0): the squared deviations from the mean summed as the
/// lane is.
pub fn std<T: Sample>(lane: ArrayView1<'_, T>, order: Order) -> T {
    let m = mean(lane, order);
    let square = |x: T| (x - m) * (x - m);
    averaged(lane_of(lane, order, square), lane, order, square).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_cuts_on_the_unroll() {
        // 1 + 1e-16 * 8 loses each small term in order, keeps them pairwise
        let mut values = vec![1.0f64];
        values.extend([1e-16; 300]);
        let ordered = values.iter().fold(0.0, |a, &x| a + x);
        assert_eq!(ordered, 1.0);
        assert!(pairwise(&values) > 1.0);
    }

    #[test]
    fn sums_of_places_are_those_of_their_values() {
        for n in [0, 5, 8, 127, 128, 129, 1000, 4099] {
            let of = |k: usize| (k as f64 * 0.7).sin();
            let values: Vec<f64> = (0..n).map(of).collect();
            assert_eq!(
                pairwise_of(0..n, &of).to_bits(),
                pairwise(&values).to_bits()
            );
        }
    }

    #[test]
    fn missing_samples_are_left_out() {
        let x = ndarray::arr1(&[1.0, f64::NAN, 3.0]);
        for order in [Order::Pairwise, Order::InOrder] {
            assert_eq!((mean(x.view(), order), std(x.view(), order)), (2.0, 1.0));
        }
        let none = ndarray::arr1(&[f64::NAN]);
        assert!(mean(none.view(), Order::InOrder).is_nan());
        assert!(std(none.view(), Order::InOrder).is_nan());
        // infinities of both signs sum to NaN, and none of them is missing
        let both = ndarray::arr1(&[f64::INFINITY, 1.0, f64::NEG_INFINITY]);
        assert!(mean(both.view(), Order::Pairwise).is_nan());
    }

    #[test]
    fn short_sums_keep_a_negative_zero() {
        assert!(pairwise::<f64>(&[-0.0]).is_sign_negative());
        assert_eq!(pairwise::<f64>(&[]), 0.0);
    }
}
