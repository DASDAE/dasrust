//! numpy's and Python's arithmetic as the planner reads it, on the engine's
//! numbers (`values::Num`, NEP 50 kinds and all): numpy's NaN rules, its
//! `x * 0`, true division that never refuses, and searching.

use std::cmp::Ordering;

use super::lattice::Label;
use crate::values::{FloatTy, Num, NumTy};

/// Slack, in steps, so an edge a float rounding short of a label holds it.
pub const GRID_SNAP_RTOL: f64 = 1e-9;
/// The float allowance's relative part (`dascore.core.coords._GRID_RTOL`).
pub const GRID_RTOL: f64 = 1e-6;
/// The float allowance's ulps (`_GRID_ULPS`).
pub const GRID_ULPS: f64 = 4.0;
/// The smallest fractional tick step (`_MIN_FRACTION_TICKS`).
pub const MIN_FRACTION_TICKS: f64 = 100.0;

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
