//! Filters designed as second-order sections, inspired by SciPy's `butter`
//! and `iirnotch`, whose coefficients dascore filters with.
//!
//! A Butterworth filter's poles lie evenly on the left half of the unit circle. The
//! bilinear transform, its corners warped by `tan` so they land where they
//! were asked, makes one digital pole `(1 + s) / (1 - s)` of each analogue
//! pole `s`. The sections pair the poles and zeros as SciPy's `zpk2sos`
//! documents: the poles nearest the unit circle with the zeros nearest
//! them, those sections last, and the gain in the first.

use std::f64::consts::PI;

use realfft::num_complex::Complex;

use crate::err;
use crate::error::Result;

/// The frequencies a filter passes, as fractions of the Nyquist frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Band {
    Below(f64),
    Above(f64),
    Between(f64, f64),
}

/// The highest order designed: far past where the gain underflows.
const MAX_ORDER: usize = 1000;

/// The digital poles and zeros of a filter, each pair of conjugate poles
/// by the one above the real axis.
struct Roots {
    pairs: Vec<Complex<f64>>,
    reals: Vec<f64>,
    zeros: Vec<f64>,
    gain: f64,
}

/// The sections of a Butterworth filter of this order passing a band, each
/// its b0, b1, b2, a1 and a2 with a0 one. Refused where a corner is not
/// between 0 and the Nyquist frequency, where a band's corners do not
/// ascend, and where the order is past what float64 holds on these corners.
pub fn butterworth(order: usize, band: Band) -> Result<Vec<[f64; 5]>> {
    let corners = match band {
        Band::Below(high) => [high, high],
        Band::Above(low) => [low, low],
        Band::Between(low, high) => [low, high],
    };
    if corners.iter().any(|&w| w <= 0.0) {
        let msg = "filter critical frequencies must be greater than 0";
        return Err(err!(Value, msg));
    }
    if corners.iter().any(|&w| w.is_nan() || w >= 1.0) {
        let msg = "Digital filter critical frequencies must be 0 < Wn < 1";
        return Err(err!(Value, msg));
    }
    if matches!(band, Band::Between(low, high) if low >= high) {
        return Err(err!(Value, "Wn[0] must be less than Wn[1]"));
    }
    if order == 0 {
        // no pole and no zero: the samples as they are
        return Ok(vec![[1.0, 0.0, 0.0, 0.0, 0.0]]);
    }
    let past = || {
        let msg = "A filter of {} corners on this band is past what float64 holds.";
        err!(Value, msg, order)
    };
    if order > MAX_ORDER {
        return Err(past());
    }
    let mut roots = roots(order, band);
    if !roots.paired() {
        return Err(past());
    }
    let gain = roots.gain;
    let mut sections = roots.sections();
    for b in &mut sections[0][..3] {
        *b *= gain;
    }
    let held = gain.is_normal() && sections.iter().flatten().all(|c| c.is_finite());
    held.then_some(sections).ok_or_else(past)
}

/// The digital poles and zeros of the order's filter, from its analogue
/// poles on the unit circle: the upper one of each conjugate pair, and the
/// real one of an odd order.
fn roots(order: usize, band: Band) -> Roots {
    let warped = |corner: f64| (PI * corner / 2.0).tan();
    let mut out = Roots {
        pairs: vec![],
        reals: vec![],
        zeros: vec![],
        gain: 1.0,
    };
    for k in (1 - order as i64..=0).step_by(2) {
        let angle = PI * k as f64 / (2.0 * order as f64);
        let (pole, pair) = (Complex::new(-angle.cos(), -angle.sin()), k != 0);
        // a pair's factor counts for both
        let mut scale = |factor: Complex<f64>| {
            out.gain *= if pair { factor.norm_sqr() } else { factor.re };
        };
        let twice = if pair { 2 } else { 1 };
        match band {
            // a Butterworth's poles are their own inverses' conjugates, so
            // both bands have the same; the zeros lie at the far end
            Band::Below(corner) | Band::Above(corner) => {
                let w = warped(corner);
                let s = pole * w;
                let (top, zero) = match band {
                    Band::Below(_) => (w, -1.0),
                    _ => (1.0, 1.0),
                };
                scale(top / (1.0 - s));
                out.zeros.extend([zero].repeat(twice));
                out.push(s);
            }
            // each pole is two, the roots of s^2 - 2 half s + centre
            Band::Between(low, high) => {
                let (a, b) = (warped(low), warped(high));
                let (half, centre) = (pole * ((b - a) / 2.0), a * b);
                scale((b - a) / (1.0 - 2.0 * half + centre));
                out.zeros.extend([1.0, -1.0].repeat(twice));
                let root = root(half * half - centre);
                // the larger root first, as the sum that does not cancel
                let same = half.re * root.re + half.im * root.im >= 0.0;
                let one = if same { half + root } else { half - root };
                let two = centre / one;
                if pair || one.im == 0.0 {
                    out.push(one);
                    out.push(two);
                } else {
                    out.push(one);
                }
            }
        }
    }
    if out.reals.len() % 2 == 1 {
        out.reals.push(0.0);
        out.zeros.push(0.0);
    }
    out
}

impl Roots {
    /// Add the digital pole of an analogue one, a complex one for its
    /// conjugate as well.
    fn push(&mut self, s: Complex<f64>) {
        // (1 + s) / (1 - s), its parts written out, so neither cancels
        let z = Complex::new(1.0 - s.norm_sqr(), 2.0 * s.im.abs()) / (1.0 - s).norm_sqr();
        match s.im == 0.0 {
            true => self.reals.push(z.re),
            false => self.pairs.push(z),
        }
    }

    /// Whether float64 held the roots: each finite, and as many poles as
    /// zeros (a pair whose imaginary part underflows is one pole).
    fn paired(&self) -> bool {
        let poles = 2 * self.pairs.len() + self.reals.len();
        poles == self.zeros.len()
            && self.pairs.iter().all(|p| p.is_finite())
            && self.reals.iter().all(|p| p.is_finite())
    }

    /// The sections, gain left out, using the roots up.
    fn sections(&mut self) -> Vec<[f64; 5]> {
        let distance = |size: f64| (1.0 - size).abs();
        let mut out = vec![];
        while !(self.pairs.is_empty() && self.reals.is_empty()) {
            let pair = least(&self.pairs, |p| distance(p.norm()));
            let real = least(&self.reals, |p| distance(p.abs()));
            let pair = pair.filter(|p| real.is_none_or(|r| p.1 <= r.1));
            let (pole, a1, a2) = match (pair, real) {
                (Some((at, _)), _) => {
                    let p = self.pairs.remove(at);
                    (p, -2.0 * p.re, p.norm_sqr())
                }
                (None, real) => {
                    let p = self.reals.remove(real.expect("a pole").0);
                    let next = least(&self.reals, |q| distance(q.abs()));
                    let q = self.reals.remove(next.expect("real poles in twos").0);
                    (p.into(), -p - q, p * q)
                }
            };
            let mut zero = || {
                let found = least(&self.zeros, |z| (pole - z).norm_sqr());
                self.zeros.remove(found.expect("a zero for each pole").0)
            };
            let (z, y) = (zero(), zero());
            out.push([1.0, -z - y, z * y, a1, a2]);
        }
        out.reverse();
        out
    }
}

/// The first value `of` is least for: its place and that least.
fn least<T>(values: &[T], of: impl Fn(&T) -> f64) -> Option<(usize, f64)> {
    let each = values.iter().map(of).enumerate();
    each.reduce(|a, b| if b.1 < a.1 { b } else { a })
}

/// The section of a notch at a fraction of the Nyquist frequency, as
/// `butterworth` lays one out: zeros on the unit circle there, and poles
/// behind them, so that `quality` is the notch over its width at half power.
pub fn notch(at: f64, quality: f64) -> Result<[f64; 5]> {
    if !(0.0..=1.0).contains(&at) && !at.is_nan() {
        return Err(err!(Value, "w0 should be such that 0 < w0 < 1"));
    }
    if quality == 0.0 {
        return Err(err!(ZeroDivision, "float division by zero"));
    }
    let width = at / quality * PI;
    let gain = 1.0 / (1.0 + (width / 2.0).tan());
    let middle = -2.0 * (at * PI).cos();
    let outer = 2.0 * gain - 1.0;
    Ok([gain, gain * middle, gain, gain * middle, outer])
}

/// The square root in the right half-plane, its smaller part by division,
/// so neither cancels.
fn root(z: Complex<f64>) -> Complex<f64> {
    let larger = ((z.re.abs() + z.norm()) / 2.0).sqrt();
    if larger == 0.0 {
        return z;
    }
    let smaller = z.im / (2.0 * larger);
    match z.re >= 0.0 {
        true => Complex::new(larger, smaller),
        false => Complex::new(smaller.abs(), larger.copysign(z.im)),
    }
}

/// The states each section starts from to answer a step of one with its
/// own steady value at once, every section fed the steady value of the one
/// before; None where one has a pole at one, so no steady value.
pub fn steady(sections: &[[f64; 5]]) -> Option<Vec<[f64; 2]>> {
    let mut fed = 1.0;
    let mut out = vec![];
    for &[b0, b1, b2, a1, a2] in sections {
        let below = 1.0 + a1 + a2;
        if below == 0.0 {
            return None;
        }
        let made = (b0 + b1 + b2) / below;
        let second = b2 - made * a2;
        out.push([fed * (second + (b1 - made * a1)), fed * second]);
        fed *= made;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // scipy 1.18.1: iirfilter(order, corners, btype=, output="sos") of a
    // low pass, a band with two real poles, and a high pass near zero
    const LOW_3: [[f64; 5]; 2] = [
        [
            0.018098933007514428,
            0.036197866015028855,
            0.018098933007514428,
            -0.5095254494944288,
            0.0,
        ],
        [1.0, 1.0, 0.0, -1.2505164308487402, 0.5457233155094579],
    ];
    const WIDE_3: [[f64; 5]; 3] = [
        [
            0.44590290622280604,
            0.8918058124456121,
            0.44590290622280604,
            1.2525187590847273,
            0.5562222300005042,
        ],
        [1.0, 0.0, -1.0, -0.3573426924403809, -0.414213562373095],
        [1.0, -2.0, 1.0, -1.8352024457230003, 0.8586356752984934],
    ];
    const HIGH_4: [[f64; 5]; 2] = [
        [
            0.9597822300872386,
            -1.9195644601744772,
            0.9597822300872386,
            -1.9426382305401135,
            0.9435972784703671,
        ],
        [1.0, -2.0, 1.0, -1.975269634851873, 0.9762447923594398],
    ];

    /// The gain of sections at a fraction of the Nyquist frequency.
    fn gain(sections: &[[f64; 5]], at: f64) -> f64 {
        let z = Complex::from_polar(1.0, -PI * at);
        let one = |&[b0, b1, b2, a1, a2]: &[f64; 5]| {
            ((b0 + z * (b1 + z * b2)) / (1.0 + z * (a1 + z * a2))).norm()
        };
        sections.iter().map(one).product()
    }

    fn close(a: &[[f64; 5]], b: &[[f64; 5]]) -> bool {
        let pairs = a.iter().flatten().zip(b.iter().flatten());
        a.len() == b.len() && pairs.fold(true, |all, (x, y)| all && (x - y).abs() <= 1e-13)
    }

    #[test]
    fn corners_lie_at_half_power() {
        for order in 1..9 {
            for (low, high) in [(0.01, 0.02), (0.1, 0.3), (0.05, 0.9)] {
                let band = butterworth(order, Band::Between(low, high)).unwrap();
                let below = butterworth(order, Band::Below(high)).unwrap();
                let above = butterworth(order, Band::Above(low)).unwrap();
                let half = [
                    gain(&band, low),
                    gain(&band, high),
                    gain(&below, high),
                    gain(&above, low),
                ];
                assert!(half.iter().all(|g| (g - 0.5f64.sqrt()).abs() < 1e-9));
                assert!((gain(&below, 0.0) - 1.0).abs() < 1e-9);
                assert!((gain(&above, 1.0) - 1.0).abs() < 1e-12);
                assert!(gain(&band, 0.0) < 1e-9 && gain(&band, 1.0) < 1e-9);
            }
        }
    }

    #[test]
    fn sections_are_scipys() {
        let odd = butterworth(3, Band::Below(0.2)).unwrap();
        assert!(close(&odd, &LOW_3), "{odd:?}");
        let wide = butterworth(3, Band::Between(0.05, 0.8)).unwrap();
        assert!(close(&wide, &WIDE_3), "{wide:?}");
        let high = butterworth(4, Band::Above(0.01)).unwrap();
        assert!(close(&high, &HIGH_4), "{high:?}");
    }

    #[test]
    fn a_notch_is_as_wide_as_its_quality_says() {
        for (at, quality) in [(0.01, 30.0), (0.25, 2.0), (0.6, 5.0)] {
            let section = [notch(at, quality).unwrap()];
            assert!(gain(&section, at) < 1e-9);
            assert!((gain(&section, 0.0) - 1.0).abs() < 1e-9);
            assert!((gain(&section, 1.0) - 1.0).abs() < 1e-9);
            // half power at two fractions, whose warped product is the
            // notch's squared and whose distance is the width
            let warped = |x: f64| (PI * x / 2.0).tan();
            let width = at / quality;
            let half = |x: f64| gain(&section, x) - 0.5f64.sqrt();
            let (mut low, mut high) = (at, (at + 2.0 * width).min(1.0));
            for _ in 0..60 {
                let middle = (low + high) / 2.0;
                match half(middle) < 0.0 {
                    true => low = middle,
                    false => high = middle,
                }
            }
            let below = (warped(at).powi(2) / warped(high)).atan() * 2.0 / PI;
            assert!(half(below).abs() < 1e-9);
            assert!((high - below - width).abs() < 1e-9);
        }
    }

    #[test]
    fn what_is_not_designed_is_refused() {
        let refused = |order, band| butterworth(order, band).unwrap_err().message();
        assert!(refused(4, Band::Above(0.0)).contains("greater than 0"));
        assert!(refused(4, Band::Between(0.5, 1.0)).contains("0 < Wn < 1"));
        assert!(refused(4, Band::Below(f64::NAN)).contains("0 < Wn < 1"));
        assert!(refused(2, Band::Between(0.6, 0.2)).contains("must be less than"));
        assert!(refused(2, Band::Between(0.3, 0.3)).contains("must be less than"));
        assert!(refused(1001, Band::Below(0.5)).contains("1001 corners"));
        assert!(refused(900, Band::Below(1e-3)).contains("900 corners"));
        // the product of the corners underflows, and the poles with it
        for order in 1..5 {
            assert!(refused(order, Band::Between(1e-200, 2e-200)).contains("corners"));
        }
        let refused = |at, quality| notch(at, quality).unwrap_err().message();
        assert!(refused(-0.1, 2.0).contains("0 < w0 < 1"));
        assert!(refused(1.1, 2.0).contains("0 < w0 < 1"));
        assert!(refused(0.5, 0.0).contains("division by zero"));
        let none = butterworth(0, Band::Below(0.5)).unwrap();
        assert_eq!(none, [[1.0, 0.0, 0.0, 0.0, 0.0]]);
    }

    #[test]
    fn a_step_starts_in_its_steady_state() {
        let sections = butterworth(5, Band::Below(0.1)).unwrap();
        let states = steady(&sections).unwrap();
        let mut x = 1.0;
        for (&[b0, b1, b2, a1, a2], &[z0, z1]) in sections.iter().zip(&states) {
            let y = b0 * x + z0;
            // the states after a sample are the ones before it
            assert!((b1 * x - a1 * y + z1 - z0).abs() < 1e-12);
            assert!((b2 * x - a2 * y - z1).abs() < 1e-12);
            x = y;
        }
        assert!((x - 1.0).abs() < 1e-12);
        assert_eq!(steady(&[[1.0, 0.0, 0.0, -1.0, 0.0]]), None);
    }
}
