//! Python's `int` and `float` as pint computes with them: each operation
//! keeps Python's result type and value, and refuses (None) where Python
//! would raise, return a complex, or need an integer past `i128`.

use std::fmt::Write;

/// A Python number: an `int` (held while it fits `i128`) or a `float`.
#[derive(Clone, Copy, Debug)]
pub enum Num {
    Int(i128),
    Float(f64),
}

use Num::{Float, Int};

impl From<Num> for crate::values::Num {
    fn from(number: Num) -> crate::values::Num {
        match number {
            Int(i) => crate::values::Num::PyInt(i),
            Float(f) => crate::values::Num::PyFloat(f),
        }
    }
}

/// The integers a float holds exactly, and so the ones mixed arithmetic
/// converts as Python does without rounding twice.
const EXACT: i128 = 1 << 53;

// Python's arithmetic, None where Python raises or would round an int
#[expect(clippy::should_implement_trait)]
impl Num {
    /// The value as a float, as Python's `float()` gives it.
    pub fn float(self) -> f64 {
        match self {
            Int(i) => i as f64,
            Float(f) => f,
        }
    }

    /// Python's `==`, which compares an int and a float exactly.
    pub fn same(self, other: Num) -> bool {
        match (self, other) {
            (Int(a), Int(b)) => a == b,
            (Float(a), Float(b)) => a == b,
            (Int(i), Float(f)) | (Float(f), Int(i)) => {
                f.fract() == 0.0 && f.abs() < 1e38 && f as i128 == i
            }
        }
    }

    /// The same type and value, as `repr` tells numbers apart.
    pub fn identical(self, other: Num) -> bool {
        match (self, other) {
            (Int(a), Int(b)) => a == b,
            (Float(a), Float(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }

    /// Whether the number is zero, as Python's truth reads it.
    pub fn is_zero(self) -> bool {
        self.same(Int(0))
    }

    /// Python's `<` against zero.
    pub fn negative(self) -> bool {
        match self {
            Int(i) => i < 0,
            Float(f) => f < 0.0,
        }
    }

    /// Python's `abs`, refused for the one int whose magnitude is past
    /// `i128`.
    pub fn abs(self) -> Option<Num> {
        match self {
            Int(i) => i.checked_abs().map(Int),
            Float(f) => Some(Float(f.abs())),
        }
    }

    /// Python's `+`.
    pub fn add(self, other: Num) -> Option<Num> {
        match (self, other) {
            (Int(a), Int(b)) => a.checked_add(b).map(Int),
            _ => Some(Float(self.mixed()? + other.mixed()?)),
        }
    }

    /// Python's `-`.
    pub fn sub(self, other: Num) -> Option<Num> {
        self.add(other.neg()?)
    }

    /// Python's unary `-`.
    pub fn neg(self) -> Option<Num> {
        match self {
            Int(i) => i.checked_neg().map(Int),
            Float(f) => Some(Float(-f)),
        }
    }

    /// Python's `*`.
    pub fn mul(self, other: Num) -> Option<Num> {
        match (self, other) {
            (Int(a), Int(b)) => a.checked_mul(b).map(Int),
            _ => Some(Float(self.mixed()? * other.mixed()?)),
        }
    }

    /// Python's `/`: a float, and a refusal for a zero divisor.
    pub fn div(self, other: Num) -> Option<Num> {
        let (a, b) = (self.mixed()?, other.mixed()?);
        (b != 0.0).then_some(Float(a / b))
    }

    /// Python's `**`: an int for an int to a power not below zero, else
    /// the platform's `pow` as CPython's `float_pow` calls it.
    pub fn pow(self, exp: Num) -> Option<Num> {
        if let (Int(base), Int(e)) = (self, exp)
            && e >= 0
        {
            return base.checked_pow(u32::try_from(e).ok()?).map(Int);
        }
        // float_pow's own cases, then the platform's pow on a positive base
        let (mut x, y) = (self.mixed()?, exp.mixed()?);
        if y == 0.0 {
            return Some(Float(1.0));
        }
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let odd = (y.abs() % 2.0) == 1.0;
        if x == 0.0 {
            return (y > 0.0).then_some(Float(if odd { x } else { 0.0 }));
        }
        let negate = x < 0.0;
        if negate {
            if y != y.floor() {
                return None;
            }
            x = -x;
        }
        let sign = if negate && odd { -1.0 } else { 1.0 };
        if x == 1.0 {
            return Some(Float(sign));
        }
        let out = std::hint::black_box(x).powf(std::hint::black_box(y));
        out.is_finite().then_some(Float(sign * out))
    }

    /// The float an int becomes beside a float, where it holds exactly.
    fn mixed(self) -> Option<f64> {
        match self {
            Int(i) => (-EXACT < i && i < EXACT).then_some(i as f64),
            Float(f) => Some(f),
        }
    }

    /// Python's `format(x, "n")` in the C locale: an int's digits, a
    /// float's six significant digits as `%g` writes them.
    pub fn general(self) -> String {
        match self {
            Int(i) => i.to_string(),
            Float(f) => general(f),
        }
    }

    /// Python's `str`: an int's digits, a float's `repr`.
    pub fn repr(self) -> String {
        match self {
            Int(i) => i.to_string(),
            Float(f) => repr(f),
        }
    }
}

/// A float's digits and decimal exponent: `d.ddd × 10^exp`, the digits
/// without a point. `precision` digits rounded half to even, or the
/// shortest that read back as the float where None.
fn digits(x: f64, precision: Option<usize>) -> (String, i32) {
    let text = match precision {
        Some(p) => format!("{:.*e}", p - 1, x.abs()),
        None => format!("{:e}", x.abs()),
    };
    let (mantissa, exp) = text.split_once('e').unwrap_or((&text, "0"));
    (mantissa.replace('.', ""), exp.parse().unwrap_or(0))
}

/// `%g` at six digits: fixed where the exponent lies in [-4, 6), else
/// scientific, trailing zeros dropped.
fn general(x: f64) -> String {
    if !x.is_finite() {
        return python_special(x);
    }
    let (digits, exp) = digits(x, Some(6));
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if (-4..6).contains(&exp) {
        format!("{sign}{}", fixed(digits, exp, false))
    } else {
        format!("{sign}{}", scientific(digits, exp))
    }
}

/// Python's `repr` of a float: the shortest digits that read back, fixed
/// where the exponent lies in [-4, 16) with at least one decimal, else
/// scientific.
fn repr(x: f64) -> String {
    if !x.is_finite() {
        return python_special(x);
    }
    let (digits, exp) = digits(x, None);
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if (-4..16).contains(&exp) {
        format!("{sign}{}", fixed(&digits, exp, true))
    } else {
        format!("{sign}{}", scientific(&digits, exp))
    }
}

/// Digits `d.ddd` times `10^exp` written out with a point, and a ".0"
/// where `point` asks for one and nothing follows the point.
fn fixed(digits: &str, exp: i32, point: bool) -> String {
    let mut out = String::new();
    if exp < 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-exp - 1) as usize));
        out.push_str(digits);
        return out;
    }
    let whole = exp as usize + 1;
    if digits.len() <= whole {
        out.push_str(digits);
        out.extend(std::iter::repeat_n('0', whole - digits.len()));
        if point {
            out.push_str(".0");
        }
    } else {
        out.push_str(&digits[..whole]);
        out.push('.');
        out.push_str(&digits[whole..]);
    }
    out
}

/// Digits `d.ddd` times `10^exp` as `d.ddde±XX`, at least two exponent
/// digits.
fn scientific(digits: &str, exp: i32) -> String {
    let mut out = digits[..1].to_string();
    if digits.len() > 1 {
        out.push('.');
        out.push_str(&digits[1..]);
    }
    let sign = if exp < 0 { '-' } else { '+' };
    let _ = write!(out, "e{sign}{:02}", exp.unsigned_abs());
    out
}

fn python_special(x: f64) -> String {
    match (x.is_nan(), x > 0.0) {
        (true, _) => "nan".into(),
        (false, true) => "inf".into(),
        (false, false) => "-inf".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn general_is_pythons_n_format() {
        // format(x, "n") in CPython, C locale
        for (x, text) in [
            (1234565.0, "1.23456e+06"),
            (0.5, "0.5"),
            (2.0, "2"),
            (1e-7, "1e-07"),
            (1234567.0, "1.23457e+06"),
            (1.0 / 3.0, "0.333333"),
            (1e16, "1e+16"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (100.0, "100"),
            (123456.5, "123456"),
            (999999.5, "1e+06"),
            (1.234565e-05, "1.23456e-05"),
            (-0.25, "-0.25"),
            (0.0, "0"),
        ] {
            assert_eq!(general(x), text, "{x:?}");
        }
    }

    #[test]
    fn repr_is_pythons() {
        for (x, text) in [
            (1.0 / 3.0, "0.3333333333333333"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (2.0, "2.0"),
            (-0.5, "-0.5"),
            (0.30479999999999996, "0.30479999999999996"),
            (1e-300, "1e-300"),
            (123.456, "123.456"),
        ] {
            assert_eq!(repr(x), text, "{x:?}");
        }
    }

    #[test]
    fn arithmetic_keeps_pythons_types() {
        assert!(matches!(Int(2).mul(Int(3)), Some(Int(6))));
        assert!(matches!(Int(1).div(Int(1)), Some(Float(f)) if f == 1.0));
        assert!(matches!(Int(2).pow(Int(-1)), Some(Float(f)) if f == 0.5));
        assert!(matches!(Int(2).pow(Int(3)), Some(Int(8))));
        assert!(matches!(Float(-1.0).pow(Int(3)), Some(Float(f)) if f == -1.0));
        assert!(Float(2.0).pow(Float(f64::NAN)).is_none());
        assert!(Int(1).div(Int(0)).is_none());
        assert!(Float(-8.0).pow(Float(1.0 / 3.0)).is_none());
        assert!(Int(i128::MAX).add(Int(1)).is_none());
        assert!(Int(1 << 60).mul(Float(1.0)).is_none());
        assert!(Int(2).same(Float(2.0)) && !Int(2).same(Float(2.5)));
    }

    #[test]
    fn the_least_int_is_refused_not_overflowed() {
        assert!(Int(i128::MIN).abs().is_none());
        assert!(matches!(Int(-3).abs(), Some(Int(3))));
        assert!(Int(i128::MIN).add(Float(1.0)).is_none());
        assert!(Int(1).pow(Int(i128::MIN)).is_none());
        assert!(matches!(Int(-(1 << 52)).mul(Float(1.0)), Some(Float(_))));
    }
}
