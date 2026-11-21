//! numpy's and Python's arithmetic on the planner's numbers: numpy's
//! scalar kinds and their promotion (NEP 50), its NaN rules, Python's
//! integer floor division, and exact fractions.

use std::cmp::Ordering;

use super::lattice::Label;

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

/// The next float64 up (`np.nextafter(x, inf)` of a finite value).
pub fn float_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    f64::from_bits(if x > 0.0 { bits + 1 } else { bits - 1 })
}

/// The next float64 down (`np.nextafter(x, -inf)`).
pub fn float_down(x: f64) -> f64 {
    -float_up(-x)
}

/// The next float32 up.
fn float32_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let bits = x.to_bits();
    f32::from_bits(if x > 0.0 { bits + 1 } else { bits - 1 })
}

/// numpy's `spacing` of a float64 at or above zero.
pub fn spacing64(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    float_up(x) - x
}

/// numpy's `spacing` of a float32 at or above zero.
pub fn spacing32(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    float32_up(x) - x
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

/// `a // b` as Python floors it; None on a zero divisor or overflow.
pub fn floor_div(a: i128, b: i128) -> Option<i128> {
    let q = a.checked_div(b)?;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

/// numpy's `rint`: to the nearest, ties to even.
pub fn rint(x: f64) -> f64 {
    x.round_ties_even()
}

/// Python's `math.gcd` of ints.
pub fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a as i128
}

/// Python's `divmod` of ints: floor quotient, remainder of the divisor's sign.
pub fn divmod(a: i128, b: i128) -> (i128, i128) {
    let q = floor_div(a, b).expect("a nonzero divisor");
    (q, a - q * b)
}
/// The closest fraction to `num / den` with a denominator at most `limit`
/// (Python's `Fraction.limit_denominator`); `den` is positive.
pub fn limit_denominator(num: i128, den: i128, limit: i128) -> (i128, i128) {
    if den <= limit {
        return (num, den);
    }
    let (mut p0, mut q0, mut p1, mut q1) = (0i128, 1i128, 1i128, 0i128);
    let (mut n, mut d) = (num, den);
    loop {
        let a = floor_div(n, d).expect("a nonzero denominator");
        let q2 = q0 + a * q1;
        if q2 > limit {
            break;
        }
        (p0, q0, p1, q1) = (p1, q1, p0 + a * p1, q2);
        (n, d) = (d, n - a * d);
    }
    let k = floor_div(limit - q0, q1).expect("a nonzero denominator");
    if 2 * d * (q0 + k * q1) <= den {
        (p1, q1)
    } else {
        (p0 + k * p1, q0 + k * q1)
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

/// A number as numpy holds it, with its strength: numpy scalars (int64,
/// float64, float32) are strong, and Python's ints and floats weak, taking
/// the kind of the numpy scalar they meet (NEP 50).
#[derive(Clone, Copy, Debug)]
pub enum Num {
    I(i64),
    F(f64),
    F32(f32),
    /// A Python int.
    WI(i64),
    /// A Python float.
    WF(f64),
}

/// The kind numpy computes a pair of numbers in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    WeakInt,
    Int,
    WeakFloat,
    F32,
    Float,
}

impl Kind {
    pub fn ints(self) -> bool {
        matches!(self, Kind::Int | Kind::WeakInt)
    }

    pub fn promote(a: Kind, b: Kind) -> Kind {
        let any = |k: Kind| a == k || b == k;
        if a.ints() && b.ints() {
            if any(Kind::Int) {
                Kind::Int
            } else {
                Kind::WeakInt
            }
        } else if any(Kind::Float) {
            Kind::Float
        } else if any(Kind::F32) {
            // a float32 meeting an int64 is computed in float64
            if any(Kind::Int) {
                Kind::Float
            } else {
                Kind::F32
            }
        } else if any(Kind::Int) {
            Kind::Float
        } else {
            Kind::WeakFloat
        }
    }
}

#[allow(clippy::should_implement_trait)]
impl Num {
    pub fn f(self) -> f64 {
        match self {
            Num::I(x) | Num::WI(x) => x as f64,
            Num::F(x) | Num::WF(x) => x,
            Num::F32(x) => f64::from(x),
        }
    }

    pub fn i(self) -> i64 {
        match self {
            Num::I(x) | Num::WI(x) => x,
            _ => self.f() as i64,
        }
    }

    pub fn kind(self) -> Kind {
        match self {
            Num::I(_) => Kind::Int,
            Num::WI(_) => Kind::WeakInt,
            Num::F(_) => Kind::Float,
            Num::WF(_) => Kind::WeakFloat,
            Num::F32(_) => Kind::F32,
        }
    }

    /// `isinstance(self, float)`: a Python float or a numpy float64.
    pub fn is_float(self) -> bool {
        matches!(self, Num::F(_) | Num::WF(_))
    }

    pub fn is_nan(self) -> bool {
        self.f().is_nan()
    }

    pub fn bin(
        self,
        other: Num,
        int: fn(i64, i64) -> i64,
        float: fn(f64, f64) -> f64,
        single: fn(f32, f32) -> f32,
    ) -> Num {
        let kind = Kind::promote(self.kind(), other.kind());
        match kind {
            Kind::Int => Num::I(int(self.i(), other.i())),
            Kind::WeakInt => Num::WI(int(self.i(), other.i())),
            Kind::Float => Num::F(float(self.f(), other.f())),
            Kind::WeakFloat => Num::WF(float(self.f(), other.f())),
            Kind::F32 => Num::F32(single(self.f() as f32, other.f() as f32)),
        }
    }

    pub fn add(self, other: Num) -> Num {
        self.bin(other, i64::wrapping_add, |a, b| a + b, |a, b| a + b)
    }

    pub fn sub(self, other: Num) -> Num {
        self.bin(other, i64::wrapping_sub, |a, b| a - b, |a, b| a - b)
    }

    pub fn mul(self, other: Num) -> Num {
        self.bin(other, i64::wrapping_mul, |a, b| a * b, |a, b| a * b)
    }

    /// `self / other`: true division (ints divide as float64).
    pub fn div(self, other: Num) -> f64 {
        match Kind::promote(self.kind(), other.kind()) {
            Kind::F32 => f64::from((self.f() as f32) / (other.f() as f32)),
            _ => self.f() / other.f(),
        }
    }

    /// `self * 0`, numpy's zero of the same kind.
    pub fn zero(self) -> Num {
        self.mul(Num::WI(0))
    }

    pub fn cmp(self, other: Num) -> Option<Ordering> {
        match Kind::promote(self.kind(), other.kind()) {
            Kind::Int | Kind::WeakInt => Some(self.i().cmp(&other.i())),
            Kind::F32 => (self.f() as f32).partial_cmp(&(other.f() as f32)),
            _ => self.f().partial_cmp(&other.f()),
        }
    }

    pub fn lt(self, other: Num) -> bool {
        self.cmp(other) == Some(Ordering::Less)
    }

    pub fn le(self, other: Num) -> bool {
        matches!(self.cmp(other), Some(Ordering::Less | Ordering::Equal))
    }

    pub fn gt(self, other: Num) -> bool {
        self.cmp(other) == Some(Ordering::Greater)
    }

    pub fn ge(self, other: Num) -> bool {
        matches!(self.cmp(other), Some(Ordering::Greater | Ordering::Equal))
    }

    pub fn eq(self, other: Num) -> bool {
        self.cmp(other) == Some(Ordering::Equal)
    }

    /// `bool(self)`: zero is false, NaN true.
    pub fn truthy(self) -> bool {
        match self {
            Num::I(x) | Num::WI(x) => x != 0,
            _ => self.f() != 0.0,
        }
    }

    /// The number as Python's `abs` gives it.
    pub fn abs(self) -> Num {
        match self {
            Num::I(x) => Num::I(x.wrapping_abs()),
            Num::WI(x) => Num::WI(x.wrapping_abs()),
            Num::F(x) => Num::F(x.abs()),
            Num::WF(x) => Num::WF(x.abs()),
            Num::F32(x) => Num::F32(x.abs()),
        }
    }

    /// A label of kind `T` as a number, float32 if the frame stores them so.
    pub fn of<T: Label>(x: T) -> Num {
        if T::TICKS {
            Num::I(x.as_i128() as i64)
        } else {
            Num::F(x.f())
        }
    }

    /// The number as a label of kind `T` (a float truncated to a tick).
    pub fn to<T: Label>(self) -> T {
        match self {
            Num::I(v) | Num::WI(v) => T::from_i64(v),
            _ => T::from_f64(self.f()),
        }
    }
}

/// numpy's ordering of numbers: NaN last.
pub fn num_less(a: Num, b: Num) -> bool {
    match a.cmp(b) {
        Some(o) => o == Ordering::Less,
        None => !a.f().is_nan() && b.f().is_nan(),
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

/// Python's `round` of a fraction: to the nearest, ties to even.
pub fn round_fraction(num: i128, den: i128) -> i128 {
    let (q, r) = divmod(num, den);
    match (2 * r).cmp(&den.abs()) {
        Ordering::Less => q,
        Ordering::Greater => q + 1,
        Ordering::Equal if q % 2 == 0 => q,
        Ordering::Equal => q + 1,
    }
}

/// A float's exact ratio (`float.as_integer_ratio`), where i128 holds it.
pub fn float_ratio(x: f64) -> Option<(i128, i128)> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some((0, 1));
    }
    let bits = x.to_bits();
    let sign: i128 = if bits >> 63 == 1 { -1 } else { 1 };
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let fraction = (bits & ((1u64 << 52) - 1)) as i128;
    let (mut mantissa, mut exp) = if exponent == 0 {
        (fraction, -1074i64)
    } else {
        (fraction | (1i128 << 52), exponent - 1075)
    };
    while mantissa % 2 == 0 && exp < 0 {
        mantissa /= 2;
        exp += 1;
    }
    if exp >= 0 {
        return (exp <= 60).then(|| (sign * (mantissa << exp), 1));
    }
    (-exp <= 120).then(|| (sign * mantissa, 1i128 << (-exp)))
}

/// `np.maximum` of a label and a number, numpy's kind promotion and NaN.
pub fn num_max<T: Label>(a: T, b: Num) -> Num {
    let a = Num::of(a);
    if a.is_nan() || b.is_nan() {
        return Num::F(f64::NAN);
    }
    let pick = if a.lt(b) { b } else { a };
    if a.is_float() || b.is_float() {
        Num::F(pick.f())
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

/// `np.nextafter(x, -inf)`.
pub fn next_down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        x
    } else {
        float_down(x)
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
