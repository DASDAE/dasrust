//! Sums in numpy's order, so a sum matches numpy's bit for bit: a lane
//! that is the innermost of a C-ordered array is summed pairwise, in
//! blocks of 128 with eight running sums (numpy's `pairwise_sum`); a lane
//! across rows is summed in order from its first sample, as numpy adds
//! one row into the next.

use ndarray::{ArrayView1, ArrayViewD};

use super::lanes::{Sample, k_order};

const BLOCK: usize = 128;

/// numpy's pairwise sum of contiguous values.
pub fn pairwise<T: Sample>(values: &[T]) -> T {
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
    let mut half = n / 2;
    half -= half % 8;
    pairwise(&values[..half]) + pairwise(&values[half..])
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

/// The sum of `f` of each sample of a lane, in numpy's order.
pub fn lane_of<T: Sample>(lane: ArrayView1<'_, T>, order: Order, f: impl Fn(T) -> T) -> T {
    match (order, lane.as_slice()) {
        (Order::InOrder, _) => lane.iter().fold(T::zero(), |acc, &x| acc + f(x)),
        (Order::Pairwise, Some(values)) => {
            let mapped: Vec<T> = values.iter().map(|&x| f(x)).collect();
            T::zero() + pairwise(&mapped)
        }
        (Order::Pairwise, None) => {
            let mapped: Vec<T> = lane.iter().map(|&x| f(x)).collect();
            T::zero() + pairwise(&mapped)
        }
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

/// numpy's mean of a lane of floats: its sum over its count, divided in
/// float64 and rounded back (`_divide_by_count`).
pub fn mean<T: Sample>(lane: ArrayView1<'_, T>, order: Order) -> T {
    T::narrow(self::lane(lane, order).wide() / lane.len() as f64)
}

/// numpy's sum of `f` of each sample but NaN (`nansum`), which adds nothing.
pub fn valid_of<T: Sample>(lane: ArrayView1<'_, T>, order: Order, f: impl Fn(T) -> T) -> T {
    let or_zero = |x: T| if x.is_nan() { T::zero() } else { f(x) };
    lane_of(lane, order, or_zero)
}

/// The mean and the population standard deviation of a lane's samples but
/// NaN (`nanmean`, `nanstd`); NaN where it holds none.
pub fn valid_moments<T: Sample>(lane: ArrayView1<'_, T>, order: Order) -> (T, T) {
    let count = lane.iter().filter(|x| !x.is_nan()).count() as f64;
    let m = T::narrow(valid_of(lane, order, |x| x).wide() / count);
    let squares = valid_of(lane, order, |x| (x - m) * (x - m));
    (m, T::narrow(squares.wide() / count).sqrt())
}

/// numpy's population standard deviation of a lane (`nanvar`, ddof 0):
/// the squared deviations from the mean summed as the lane is.
pub fn std<T: Sample>(lane: ArrayView1<'_, T>, order: Order) -> T {
    let m = mean(lane, order);
    let squares = lane_of(lane, order, |x| (x - m) * (x - m));
    T::narrow(squares.wide() / lane.len() as f64).sqrt()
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
    fn missing_samples_are_left_out() {
        let x = ndarray::arr1(&[1.0, f64::NAN, 3.0]);
        let (mean, std) = valid_moments(x.view(), Order::Pairwise);
        assert_eq!((mean, std), (2.0, 1.0));
        let none = ndarray::arr1(&[f64::NAN]);
        assert!(valid_moments(none.view(), Order::InOrder).0.is_nan());
    }

    #[test]
    fn short_sums_keep_a_negative_zero() {
        assert!(pairwise::<f64>(&[-0.0]).is_sign_negative());
        assert_eq!(pairwise::<f64>(&[]), 0.0);
    }
}
