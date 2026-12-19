//! numpy's float64 reductions where a reader's result depends on their
//! rounding: `np.add.reduce` (pairwise summation), `np.mean`, and
//! `np.percentile`'s linear method.

/// numpy's pairwise summation of float64 values (`pairwise_sum_DOUBLE`).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// `np.mean` of float64 values; NaN for none.
pub fn mean(a: &[f64]) -> f64 {
    pairwise_sum(a) / a.len() as f64
}

/// `np.mean` of int64 values (`mean_of_cast`).
pub fn mean_of_ints(a: &[i64]) -> f64 {
    let cast: Vec<f64> = a.iter().map(|&x| x as f64).collect();
    mean_of_cast(&cast)
}

/// `np.mean` of integers, here cast to float64: numpy casts them, and sums
/// them, a buffer at a time.
pub fn mean_of_cast(a: &[f64]) -> f64 {
    const BUFFER: usize = 8192;
    let sum = (a.chunks(BUFFER)).fold(0.0, |sum, chunk| sum + pairwise_sum(chunk));
    sum / a.len() as f64
}

/// `np.percentile(a, q)` with the linear method, of values without NaN;
/// None for none.
fn percentile(a: &[f64], q: f64) -> Option<f64> {
    if a.is_empty() {
        return None;
    }
    let mut sorted = a.to_vec();
    sorted.sort_by(f64::total_cmp);
    let virtual_index = q / 100.0 * (sorted.len() - 1) as f64;
    let below = virtual_index.floor();
    let gamma = virtual_index - below;
    let below = below as usize;
    let above = (below + 1).min(sorted.len() - 1);
    let (lo, hi) = (sorted[below], sorted[above]);
    // numpy's _lerp, from the nearer end
    let diff = hi - lo;
    Some(if gamma >= 0.5 {
        hi - diff * (1.0 - gamma)
    } else {
        lo + diff * gamma
    })
}

/// `dascore.utils.misc.tukey_fence`: the range of values without outliers,
/// of values without NaN; None where any is NaN or there are none.
pub fn tukey_fence(a: &[f64]) -> Option<(f64, f64)> {
    if a.iter().any(|x| x.is_nan()) {
        return None;
    }
    let (q1, q3) = (percentile(a, 25.0)?, percentile(a, 75.0)?);
    let lo = a.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let diff = q3 - q1;
    Some(((q1 - diff * 1.5).max(lo), (q3 + diff * 1.5).min(hi)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_pairwise() {
        // np.add.reduce(np.full(1000, 0.1)), which Python's sum gives as 100.0
        assert_eq!(pairwise_sum(&[0.1; 1000]), 100.000_000_000_000_01);
        assert_eq!(pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
        assert_eq!(mean(&[1.0, 2.0, 3.0, 4.0]), 2.5);
        assert_eq!(mean_of_ints(&[1, 2, 3, 4]), 2.5);
    }

    #[test]
    fn percentiles() {
        let a = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(percentile(&a, 25.0), Some(1.75));
        assert_eq!(percentile(&a, 75.0), Some(3.25));
        assert_eq!(tukey_fence(&[1.0, 1.0, 1.0, 9.0]), Some((1.0, 6.0)));
        // a low outlier fenced off below
        let low = [-20.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(tukey_fence(&low), Some((-2.5, 5.0)));
        assert_eq!(percentile(&[], 25.0), None);
        assert_eq!(tukey_fence(&[]), None);
        assert_eq!(tukey_fence(&[1.0, f64::NAN]), None);
    }
}
