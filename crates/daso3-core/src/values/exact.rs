//! Exact integer and fraction arithmetic with Python's semantics, and the
//! float roundings Python and numpy apply.

use std::cmp::Ordering;

/// Floor division, as Python's `//` on ints; None for a zero divisor,
/// which Python refuses, or a quotient past i128.
pub fn checked_floor_div(a: i128, b: i128) -> Option<i128> {
    let q = a.checked_div(b)?;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

/// Floor division by a divisor known to be nonzero.
pub fn floor_div(a: i128, b: i128) -> i128 {
    checked_floor_div(a, b).expect("a nonzero divisor")
}

/// Python's `divmod` on ints.
pub fn divmod(a: i128, b: i128) -> (i128, i128) {
    let q = floor_div(a, b);
    (q, a - q * b)
}

/// Ceiling division.
pub fn ceil_div(a: i128, b: i128) -> i128 {
    -floor_div(-a, b)
}

pub fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a as i128
}

/// An exact fraction, as Python's `Fraction`: always reduced, with a
/// positive denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Frac {
    pub num: i128,
    pub den: i128,
}

impl Frac {
    pub fn new(num: i128, den: i128) -> Frac {
        assert!(den != 0, "a fraction needs a nonzero denominator");
        let g = gcd(num, den).max(1);
        let sign = if den < 0 { -1 } else { 1 };
        Frac {
            num: sign * num / g,
            den: sign * den / g,
        }
    }

    pub fn int(value: i128) -> Frac {
        Frac { num: value, den: 1 }
    }

    pub fn is_int(self) -> bool {
        self.den == 1
    }

    pub fn floor(self) -> i128 {
        floor_div(self.num, self.den)
    }

    pub fn ceil(self) -> i128 {
        ceil_div(self.num, self.den)
    }

    /// Python's `round(Fraction)`: half to even.
    pub fn round(self) -> i128 {
        let (q, r) = divmod(self.num, self.den);
        match (2 * r).cmp(&self.den) {
            Ordering::Less => q,
            Ordering::Greater => q + 1,
            Ordering::Equal => q + (q & 1),
        }
    }

    pub fn abs(self) -> Frac {
        Frac {
            num: self.num.abs(),
            den: self.den,
        }
    }

    pub fn checked_add(self, other: Frac) -> Option<Frac> {
        let g = gcd(self.den, other.den);
        let den = (self.den / g).checked_mul(other.den)?;
        let num = self
            .num
            .checked_mul(other.den / g)?
            .checked_add(other.num.checked_mul(self.den / g)?)?;
        Some(Frac::new(num, den))
    }

    pub fn checked_sub(self, other: Frac) -> Option<Frac> {
        self.checked_add(Frac {
            num: -other.num,
            den: other.den,
        })
    }

    pub fn checked_mul(self, other: Frac) -> Option<Frac> {
        let g1 = gcd(self.num, other.den).max(1);
        let g2 = gcd(other.num, self.den).max(1);
        let num = (self.num / g1).checked_mul(other.num / g2)?;
        let den = (self.den / g2).checked_mul(other.den / g1)?;
        Some(Frac::new(num, den))
    }

    pub fn checked_div(self, other: Frac) -> Option<Frac> {
        if other.num == 0 {
            return None;
        }
        self.checked_mul(Frac::new(other.den, other.num))
    }

    /// `Fraction.limit_denominator`: the closest fraction with a
    /// denominator at most `max`, the smaller denominator on a tie; None
    /// where `max` is below one, which Python refuses.
    pub fn limit_denominator(self, max: i128) -> Option<Frac> {
        if max < 1 {
            return None;
        }
        if self.den <= max {
            return Some(self);
        }
        let (mut p0, mut q0, mut p1, mut q1) = (0i128, 1i128, 1i128, 0i128);
        let (mut n, mut d) = (self.num, self.den);
        loop {
            let a = n.div_euclid(d);
            let q2 = q0 + a * q1;
            if q2 > max {
                break;
            }
            (p0, q0, p1, q1) = (p1, q1, p0 + a * p1, q2);
            (n, d) = (d, n - a * d);
        }
        let k = (max - q0).div_euclid(q1);
        Some(if 2 * d * (q0 + k * q1) <= self.den {
            Frac::new(p1, q1)
        } else {
            Frac::new(p0 + k * p1, q0 + k * q1)
        })
    }

    pub fn recip(self) -> Frac {
        Frac::new(self.den, self.num)
    }

    /// `float(Fraction)`: correctly rounded.
    pub fn to_f64(self) -> f64 {
        int_ratio_to_f64(self.num, self.den)
    }
}

impl PartialOrd for Frac {
    fn partial_cmp(&self, other: &Frac) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Frac {
    fn cmp(&self, other: &Frac) -> Ordering {
        // a/b < c/d  <=>  a*d < c*b for positive denominators
        match (
            self.num.checked_mul(other.den),
            other.num.checked_mul(self.den),
        ) {
            (Some(x), Some(y)) => x.cmp(&y),
            _ => {
                let (a, b) = (self.floor(), other.floor());
                if a != b {
                    return a.cmp(&b);
                }
                let fa = Frac::new(self.num - a * self.den, self.den);
                let fb = Frac::new(other.num - b * other.den, other.den);
                fa.num
                    .signum()
                    .cmp(&fb.num.signum())
                    .then_with(|| fb.recip().cmp(&fa.recip()))
            }
        }
    }
}

/// The least-denominator fraction strictly between low and high (low < high),
/// the least of any tie (`_simplest_between`).
pub fn simplest_between(low: Frac, high: Frac) -> Option<Frac> {
    let whole = low.floor();
    if Frac::int(whole + 1) < high {
        return Some(Frac::int(whole + 1));
    }
    if low == Frac::int(whole) {
        let gap = high.checked_sub(Frac::int(whole))?;
        let step = gap.recip().floor() + 1;
        return Frac::int(whole).checked_add(Frac::new(1, step));
    }
    let a = high.checked_sub(Frac::int(whole))?.recip();
    let b = low.checked_sub(Frac::int(whole))?.recip();
    let inner = simplest_between(a, b)?;
    Frac::int(whole).checked_add(inner.recip())
}

/// `n / d` as Python's int true division gives it: correctly rounded, ties
/// to even.
pub fn int_ratio_to_f64(n: i128, d: i128) -> f64 {
    assert!(d != 0, "division by zero");
    let negative = (n < 0) != (d < 0);
    let (n, d) = (n.unsigned_abs(), d.unsigned_abs());
    if n == 0 {
        return if negative { -0.0 } else { 0.0 };
    }
    let mut q = n / d;
    let mut r = n % d;
    let mut exp: i32 = 0;
    // gather at least 55 significant bits, then round on them and the rest
    let mut bits = 128 - q.leading_zeros() as i32;
    while bits < 55 {
        r <<= 1;
        q <<= 1;
        if r >= d {
            q |= 1;
            r -= d;
        }
        exp -= 1;
        if q != 0 {
            bits = 128 - q.leading_zeros() as i32;
        }
    }
    let mut sticky = r != 0;
    let extra = bits - 53;
    if extra > 0 {
        let dropped = q & ((1u128 << extra) - 1);
        sticky |= dropped & ((1u128 << (extra - 1)) - 1) != 0;
        let half = dropped >> (extra - 1) & 1 == 1;
        q >>= extra;
        exp += extra;
        if half && (sticky || q & 1 == 1) {
            q += 1;
        }
    }
    let out = ldexp(q as f64, exp);
    if negative { -out } else { out }
}

/// `x * 2**exp` for an exactly held `x`.
pub fn ldexp(x: f64, exp: i32) -> f64 {
    let mut out = x;
    let mut e = exp;
    while e > 1000 {
        out *= 2f64.powi(1000);
        e -= 1000;
    }
    while e < -1000 {
        out *= 2f64.powi(-1000);
        e += 1000;
    }
    out * 2f64.powi(e)
}

/// A finite float as `mantissa * 2**exp` with an odd mantissa, or zero.
pub fn float_parts(x: f64) -> (i64, i32) {
    if x == 0.0 {
        return (0, 0);
    }
    let bits = x.to_bits();
    let sign = if bits >> 63 == 1 { -1 } else { 1 };
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = (bits & ((1u64 << 52) - 1)) as i64;
    let (mut m, mut e) = if raw_exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1 << 52), raw_exp - 1075)
    };
    while m & 1 == 0 {
        m >>= 1;
        e += 1;
    }
    (sign * m, e)
}

/// numpy's `rint`: round half to even.
pub fn rint(x: f64) -> f64 {
    x.round_ties_even()
}

/// numpy's `round(x, decimals)` for a float64 (`decimals >= 0`).
pub fn np_round(x: f64, decimals: i32) -> f64 {
    if decimals == 0 {
        return x.round_ties_even();
    }
    let scale = 10f64.powi(decimals);
    (x * scale).round_ties_even() / scale
}

/// Python's `round(x, ndigits)` on a float: exactly half to even on the
/// float's own value, as its correctly rounded decimal conversion does.
pub fn py_round(x: f64, ndigits: u32) -> f64 {
    if !x.is_finite() || x == 0.0 || ndigits > 22 {
        return x;
    }
    let (m, e) = float_parts(x);
    if e >= 0 {
        return x;
    }
    let k = (-e) as u32;
    let scaled = (m.unsigned_abs() as u128) * 10u128.pow(ndigits);
    let n = if k >= 127 {
        0
    } else {
        let q = scaled >> k;
        let r = scaled & ((1u128 << k) - 1);
        let half = 1u128 << (k - 1);
        match r.cmp(&half) {
            Ordering::Less => q,
            Ordering::Greater => q + 1,
            Ordering::Equal => q + (q & 1),
        }
    };
    let out = int_ratio_to_f64(n as i128, 10i128.pow(ndigits));
    if x < 0.0 { -out } else { out }
}

/// Python's `round(x)` on a float, as an int.
pub fn py_round_int(x: f64) -> i128 {
    x.round_ties_even() as i128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_division() {
        assert_eq!(divmod(-7, 2), (-4, 1));
        assert_eq!(divmod(7, -2), (-4, -1));
        assert_eq!(divmod(-7, -2), (3, -1));
        assert_eq!(ceil_div(7, 2), 4);
        assert_eq!(ceil_div(-7, 2), -3);
    }

    #[test]
    fn fractions_reduce() {
        assert_eq!(Frac::new(6, -4), Frac { num: -3, den: 2 });
        assert_eq!(Frac::new(5, 2).round(), 2);
        assert_eq!(Frac::new(7, 2).round(), 4);
        assert_eq!(Frac::new(-5, 2).round(), -2);
        assert!(Frac::new(1, 3) < Frac::new(1, 2));
        assert!(Frac::new(i128::MAX / 3, 7) > Frac::new(i128::MAX / 5, 7));
    }

    #[test]
    fn denominators_limit_as_python_does() {
        // Fraction(3141592653589793, 10**15).limit_denominator(10) == 22/7
        let pi = Frac::new(3_141_592_653_589_793, 1_000_000_000_000_000);
        assert_eq!(pi.limit_denominator(10), Some(Frac::new(22, 7)));
        assert_eq!(pi.limit_denominator(100), Some(Frac::new(311, 99)));
        let x = Frac::new(4321, 8765);
        assert_eq!(x.limit_denominator(10_000), Some(x));
        assert_eq!(x.limit_denominator(0), None);
    }

    #[test]
    fn simplest_fraction_in_an_interval() {
        let between = |a, b, c, d| simplest_between(Frac::new(a, b), Frac::new(c, d)).unwrap();
        assert_eq!(between(1, 3, 1, 2), Frac::new(2, 5));
        assert_eq!(between(0, 1, 1, 1), Frac::new(1, 2));
        assert_eq!(between(3, 2, 7, 2), Frac::int(2));
        assert_eq!(between(976562, 1, 976563, 1), Frac::new(1953125, 2));
    }

    /// The simplest fraction found by brute force over small denominators.
    #[test]
    fn simplest_between_matches_brute_force() {
        for (a, b) in [(1, 7), (3, 11), (22, 7), (355, 113)] {
            let low = Frac::new(a, b);
            let high = Frac::new(a * 1000 + 1, b * 1000);
            let found = simplest_between(low, high).unwrap();
            let brute = (1..2000)
                .find_map(|den| {
                    let num = low.num * den / low.den + 1;
                    let f = Frac::new(num, den);
                    (low < f && f < high).then_some(f)
                })
                .unwrap();
            assert_eq!(found.den, brute.den, "{a}/{b}");
        }
    }

    #[test]
    fn correctly_rounded_division() {
        assert_eq!(int_ratio_to_f64(1, 3), 1.0 / 3.0);
        assert_eq!(int_ratio_to_f64(10, 4), 2.5);
        assert_eq!(int_ratio_to_f64(-1, 10), -0.1);
        // 2**60 + 1 is not a float; the quotient rounds once
        assert_eq!(int_ratio_to_f64((1 << 60) + 1, 1), (1u64 << 60) as f64);
        assert_eq!(int_ratio_to_f64(i128::MAX, 3), 5.671372782015641e37);
        assert_eq!(int_ratio_to_f64((1 << 53) + 1, 2), 4503599627370496.5);
    }

    #[test]
    fn rounding_like_python() {
        assert_eq!(py_round(0.15, 1), 0.1);
        assert_eq!(py_round(0.25, 1), 0.2);
        assert_eq!(py_round(2.675, 2), 2.67);
        assert_eq!(py_round(-0.04, 1), -0.0);
        assert_eq!(py_round(1.23456789012345, 10), 1.2345678901);
        assert_eq!(py_round(1e22, 1), 1e22);
        assert_eq!(py_round_int(2.5), 2);
        assert_eq!(py_round_int(3.5), 4);
    }

    #[test]
    fn rounding_like_numpy() {
        assert_eq!(np_round(0.15, 1), 0.2);
        assert_eq!(np_round(2.675, 2), 2.68);
        assert_eq!(np_round(2.5, 0), 2.0);
        assert_eq!(rint(-0.5), -0.0);
        assert_eq!(rint(1.5), 2.0);
    }

    #[test]
    fn parts_of_a_float() {
        assert_eq!(float_parts(0.5), (1, -1));
        assert_eq!(float_parts(-12.0), (-3, 2));
        assert_eq!(float_parts(f64::MIN_POSITIVE / 2.0), (1, -1023));
    }
}
