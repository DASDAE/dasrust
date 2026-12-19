//! numpy's and Python's arithmetic as the planner reads it, on the engine's
//! numbers (`values::Num`, NEP 50 kinds and all): numpy's NaN rules, its
//! `x * 0`, true division that never refuses, and searching.

use std::cmp::Ordering;

use super::lattice::Label;
use crate::values::{FloatTy, Num, NumTy};

/// numpy's `nan_to_num` of one value.
pub fn nan_to_num(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x == f64::INFINITY {
        f64::MAX
    } else if x == f64::NEG_INFINITY {
        f64::MIN
    } else {
        x
    }
}

/// numpy's elementwise maximum: NaN wins.
pub fn np_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// Fewest significant digits in a step or in its rate; 99 for neither
/// (`chunk_plan._roundness`, from the same twelve-digit spelling).
pub fn roundness(step: f64) -> i64 {
    if step == 0.0 || !step.is_finite() {
        return 99;
    }
    [step, 1.0 / step]
        .iter()
        .map(|x| {
            let text = format!("{x:.12e}");
            let mantissa = text.split('e').next().unwrap_or("");
            let kept = mantissa.trim_end_matches(['0', '.']);
            kept.chars().filter(|&c| c != '.').count() as i64
        })
        .min()
        .unwrap_or(99)
}
pub fn fmax(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a >= b {
        a
    } else {
        b
    }
}

pub fn fmin(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a <= b {
        a
    } else {
        b
    }
}

/// `x * 0`: numpy's zero of a number's kind, which a NaN or an infinity
/// keeps as NaN.
pub fn zero(x: Num) -> Num {
    (x * Num::PyInt(0)).expect("a plain number times zero")
}

/// `a / b`, true division as numpy makes it (in float32 where both are,
/// else float64), which never refuses a zero divisor.
pub fn ratio(a: Num, b: Num) -> f64 {
    match NumTy::promote(a.ty(), b.ty()) {
        Some(NumTy::Float(FloatTy::F32)) => f64::from(a.as_f64() as f32 / b.as_f64() as f32),
        _ => a.as_f64() / b.as_f64(),
    }
}

/// The number as `int()` reads it: an integer as itself, a float
/// truncated.
pub fn whole(x: Num) -> i64 {
    x.int_value().map_or(x.as_f64() as i64, |v| v as i64)
}

/// `isinstance(x, float)`: a Python float or a float64, not a float32.
pub fn is_python_float(x: Num) -> bool {
    matches!(x, Num::PyFloat(_) | Num::Float(_, FloatTy::F64))
}

/// numpy's ordering of numbers: NaN last.
pub fn num_less(a: Num, b: Num) -> bool {
    match a.compare(b) {
        Some(o) => o == Ordering::Less,
        None => !a.is_null() && b.is_null(),
    }
}

/// `np.searchsorted(array, key, side)` over a sorted array.
pub fn search<A: Copy>(array: &[A], key: A, right: bool, less: impl Fn(A, A) -> bool) -> usize {
    let (mut lo, mut hi) = (0usize, array.len());
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let go_right = if right {
            !less(key, array[mid])
        } else {
            less(array[mid], key)
        };
        if go_right {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `np.maximum` of a label and a number, numpy's kind promotion and NaN.
pub fn num_max<T: Label>(a: T, b: Num) -> Num {
    let a = a.num();
    if a.is_null() || b.is_null() {
        return Num::f64(f64::NAN);
    }
    let pick = if a.lt(b) { b } else { a };
    if is_python_float(a) || is_python_float(b) {
        Num::f64(pick.as_f64())
    } else {
        pick
    }
}

/// numpy's elementwise minimum: NaN wins.
pub fn np_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

/// `np.minimum` of two labels: NaN wins.
pub fn t_min<T: Label>(a: T, b: T) -> T {
    if a.is_nan() || b.is_nan() {
        T::from_f64(f64::NAN)
    } else if b < a {
        b
    } else {
        a
    }
}

/// `np.maximum` of two labels: NaN wins.
pub fn t_max<T: Label>(a: T, b: T) -> T {
    if a.is_nan() || b.is_nan() {
        T::from_f64(f64::NAN)
    } else if b > a {
        b
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infinities_and_nans_as_numpy_takes_them() {
        // np.nan_to_num(np.inf) is the largest float64, -np.inf the least
        assert_eq!(nan_to_num(f64::INFINITY), f64::MAX);
        assert_eq!(nan_to_num(f64::NEG_INFINITY), f64::MIN);
        // np.minimum and np.maximum: a NaN on either side wins
        assert!(np_min(f64::NAN, 1.0).is_nan());
        assert_eq!(np_min(2.0, 1.0), 1.0);
        assert!(t_min(f64::NAN, 1.0).is_nan());
        assert!(t_max(1.0, f64::NAN).is_nan());
        assert!(num_max(f64::NAN, Num::PyInt(1)).as_f64().is_nan());
        // np.sort puts NaN last
        assert!(num_less(Num::f64(1.0), Num::f64(f64::NAN)));
        assert!(!num_less(Num::f64(f64::NAN), Num::f64(1.0)));
    }

    #[test]
    fn float32_division_stays_float32() {
        // np.float32(1) / np.float32(3) is 0.33333334, not 1 / 3
        let third = ratio(Num::Float(1.0, FloatTy::F32), Num::Float(3.0, FloatTy::F32));
        assert_eq!(third, f64::from(1.0f32 / 3.0));
        assert_ne!(third, 1.0 / 3.0);
    }

    #[test]
    fn no_step_has_no_roundness() {
        assert_eq!(roundness(0.0), 99);
        assert_eq!(roundness(f64::INFINITY), 99);
        assert_eq!(roundness(0.25), 1);
    }
}
