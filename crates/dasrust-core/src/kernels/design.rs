//! Filters designed as second-order sections, inspired by SciPy's `butter`,
//! `cheby1`, `iirnotch` and `firwin`, whose coefficients dascore filters with.
//!
//! A Butterworth filter's poles lie evenly on the left half of the unit
//! circle, a Chebyshev filter's on an ellipse in it. The bilinear transform,
//! its corners warped by `tan` so they land where they were asked, makes one
//! digital pole `(1 + s) / (1 - s)` of each analogue pole `s`. The sections pair the poles and zeros as SciPy's `zpk2sos`
//! documents: the poles nearest the unit circle with the zeros nearest
//! them, those sections last, and the gain in the first.

use std::f64::consts::PI;

use realfft::num_complex::Complex;

use super::lanes::Sample;
use super::sum;
use super::tapers::Window;
use crate::err;
use crate::error::{Error, Result};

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
    if order > MAX_ORDER {
        return Err(past(order));
    }
    // the poles on the unit circle
    roots(order, band, |angle| {
        Complex::new(-angle.cos(), -angle.sin())
    })
    .designed(order)
}

/// The sections of a Chebyshev (type I) low pass of this order whose gain
/// ripples by `ripple` decibels below `corner`, as `butterworth` lays them
/// out: its poles lie on an ellipse.
pub fn chebyshev(order: usize, ripple: f64, corner: f64) -> Result<Vec<[f64; 5]>> {
    if order == 0 || order > MAX_ORDER {
        return Err(past(order));
    }
    let swing = (10f64.powf(0.1 * ripple) - 1.0).sqrt();
    let flat = (1.0 / swing).asinh() / order as f64;
    let (wide, high) = (flat.sinh(), flat.cosh());
    let pole = |angle: f64| Complex::new(-wide * angle.cos(), -high * angle.sin());
    let mut roots = roots(order, Band::Below(corner), pole);
    // a pole off the unit circle counts for its size, and an even order
    // starts at the foot of a ripple
    for angle in angles(order) {
        roots.gain *= match angle == 0.0 {
            true => pole(angle).norm(),
            false => pole(angle).norm_sqr(),
        };
    }
    if order.is_multiple_of(2) {
        roots.gain /= swing.hypot(1.0);
    }
    roots.designed(order)
}

/// The weights of a low pass that sums `2 half + 1` samples about each, its
/// corner a fraction of the Nyquist frequency: the ideal filter's under a
/// Hamming window, summing to one (`firwin`).
pub fn windowed_sinc(half: usize, corner: f64) -> Vec<f64> {
    let window = Window::Hamming.samples(2 * half + 1);
    let ideal = |k: usize| {
        let x = PI * (corner * (k as f64 - half as f64));
        corner * if x == 0.0 { 1.0 } else { x.sin() / x }
    };
    let weights: Vec<f64> = (window.iter().enumerate())
        .map(|(k, w)| ideal(k) * w)
        .collect();
    let total = sum::pairwise(&weights);
    weights.iter().map(|w| w / total).collect()
}

/// An order whose filter float64 does not hold.
fn past(order: usize) -> Error {
    let msg = "A filter of {} corners on this band is past what float64 holds.";
    err!(Value, msg, order)
}

/// The angles from the negative real axis of an order's analogue poles: of
/// the upper one of each conjugate pair, and zero for an odd order's real one.
fn angles(order: usize) -> impl Iterator<Item = f64> {
    let all = (1 - order as i64..=0).step_by(2);
    all.map(move |k| PI * k as f64 / (2.0 * order as f64))
}

/// The digital poles and zeros of the order's filter, from its analogue
/// poles, `pole` of each angle.
fn roots(order: usize, band: Band, pole: impl Fn(f64) -> Complex<f64>) -> Roots {
    let warped = |corner: f64| (PI * corner / 2.0).tan();
    let mut out = Roots {
        pairs: vec![],
        reals: vec![],
        zeros: vec![],
        gain: 1.0,
    };
    for angle in angles(order) {
        let (pole, pair) = (pole(angle), angle != 0.0);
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
    /// The sections, refused where float64 does not hold the order's.
    fn designed(mut self, order: usize) -> Result<Vec<[f64; 5]>> {
        if !self.paired() {
            return Err(past(order));
        }
        let gain = self.gain;
        let mut sections = self.sections();
        for b in &mut sections[0][..3] {
            *b *= gain;
        }
        let held = gain.is_normal() && sections.iter().flatten().all(|c| c.is_finite());
        held.then_some(sections).ok_or_else(|| past(order))
    }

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
/// before; None where one has a pole at one, so no steady value. Float32
/// sections' are computed in float32, as scipy computes them.
pub fn steady<T: Sample>(sections: &[[T; 5]]) -> Option<Vec<[T; 2]>> {
    let mut fed = T::one();
    let mut out = vec![];
    for &[b0, b1, b2, a1, a2] in sections {
        let below = T::one() + a1 + a2;
        if below == T::zero() {
            return None;
        }
        let made = (b0 + b1 + b2) / below;
        let second = b2 - made * a2;
        out.push([fed * (second + (b1 - made * a1)), fed * second]);
        fed = fed * made;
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

    // cheby1(8, 0.05, 0.2, output="sos")
    const RIPPLED_8: [[f64; 5]; 4] = [
        [
            4.035929289347816e-06,
            8.071858578695632e-06,
            4.035929289347816e-06,
            -1.56114551504306,
            0.6208867204122571,
        ],
        [1.0, 2.0, 1.0, -1.5250458329054375, 0.6766201966243859],
        [1.0, 2.0, 1.0, -1.4921757093741046, 0.7792186655259177],
        [1.0, 2.0, 1.0, -1.5187459010488156, 0.9185404655031641],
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
    fn a_chebyshev_ripples_below_its_corner() {
        let made = chebyshev(8, 0.05, 0.2).unwrap();
        assert!(close(&made, &RIPPLED_8), "{made:?}");
        let foot = 10f64.powf(-0.05 / 20.0);
        for order in [1, 4, 5, 8] {
            let made = chebyshev(order, 0.05, 0.3).unwrap();
            let within = |at: f64| (foot - 1e-9..=1.0 + 1e-9).contains(&gain(&made, at));
            assert!((0..=30).all(|k| within(f64::from(k) / 100.0)));
            assert!((gain(&made, 0.3) - foot).abs() < 1e-9);
            let start = if order % 2 == 0 { foot } else { 1.0 };
            assert!((gain(&made, 0.0) - start).abs() < 1e-9);
        }
    }

    #[test]
    fn a_windowed_sinc_is_scipys() {
        // firwin(7, 1 / 2)
        let expected = [
            -0.008721828105096877,
            6.2084235941293e-18,
            0.2518427865346721,
            0.5137580831408495,
        ];
        let made = windowed_sinc(3, 0.5);
        let same = |(a, b): (&f64, &f64)| (a - b).abs() < 1e-15;
        assert!(made.iter().zip(&expected).all(same), "{made:?}");
        assert!((0..3).all(|k| made[k] == made[6 - k]));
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
        assert_eq!(steady(&[[1.0f64, 0.0, 0.0, -1.0, 0.0]]), None);
    }
}
