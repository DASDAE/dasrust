//! The windows dascore names (`dascore.utils.signal.WINDOW_NAMES`) and the
//! rising edges of them it tapers with, from their definitions.

use std::f64::consts::PI;

/// A window dascore names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Window {
    Barthann,
    Bartlett,
    Blackman,
    Blackmanharris,
    Bohman,
    Boxcar,
    Hamming,
    /// The raised cosine.
    #[default]
    Hann,
    Nuttall,
    Parzen,
    /// A triangle whose ends do not reach zero.
    Triang,
}

impl Window {
    /// Every window, by the name dascore takes.
    pub const NAMED: [(&str, Window); 11] = [
        ("barthann", Window::Barthann),
        ("bartlett", Window::Bartlett),
        ("blackman", Window::Blackman),
        ("blackmanharris", Window::Blackmanharris),
        ("bohman", Window::Bohman),
        ("boxcar", Window::Boxcar),
        ("hamming", Window::Hamming),
        ("hann", Window::Hann),
        ("nuttall", Window::Nuttall),
        ("parzen", Window::Parzen),
        ("triang", Window::Triang),
    ];

    /// The name dascore takes.
    pub fn name(self) -> &'static str {
        let named = Window::NAMED.iter().find(|(_, w)| *w == self);
        named.expect("a named window").0
    }

    /// The symmetric window of `size` samples; one sample is one.
    pub fn samples(self, size: usize) -> Vec<f64> {
        if size < 2 {
            return vec![1.0; size];
        }
        let last = (size - 1) as f64;
        // from the ends in, so both halves are one
        let at = |n: usize| self.at(n.min(size - 1 - n) as f64, last);
        (0..size).map(at).collect()
    }

    /// The rising edge: the `length` samples before the middle of the
    /// window of `2 * length + 1` (`get_ramp`).
    pub fn ramp(self, length: usize) -> Vec<f64> {
        let last = (2 * length) as f64;
        (0..length).map(|n| self.at(n as f64, last)).collect()
    }

    /// The sample `n` from the nearer end, of a window whose last sample is
    /// `last` from its first.
    fn at(self, n: f64, last: f64) -> f64 {
        // the distance from the middle as a fraction of the half width
        let off = 1.0 - 2.0 * n / last;
        let cosines = |weights: &[f64]| -> f64 {
            let terms = weights.iter().enumerate();
            terms.map(|(k, w)| w * (k as f64 * PI * off).cos()).sum()
        };
        match self {
            Window::Barthann => 0.62 - 0.24 * off + 0.38 * (PI * off).cos(),
            Window::Bartlett => 1.0 - off,
            Window::Blackman => cosines(&[0.42, 0.5, 0.08]),
            Window::Blackmanharris => cosines(&[0.35875, 0.48829, 0.14128, 0.01168]),
            Window::Bohman if n == 0.0 => 0.0,
            Window::Bohman => (1.0 - off) * (PI * off).cos() + (PI * off).sin() / PI,
            Window::Boxcar => 1.0,
            Window::Hamming => cosines(&[0.54, 0.46]),
            Window::Hann => cosines(&[0.5, 0.5]),
            Window::Nuttall => cosines(&[0.3635819, 0.4891775, 0.1365995, 0.0106411]),
            Window::Parzen => {
                // the distance from the middle over half the samples
                let off = off * last / (last + 1.0);
                match last / 2.0 - n <= last / 4.0 {
                    true => 1.0 - 6.0 * off * off * (1.0 - off),
                    false => 2.0 * (1.0 - off).powi(3),
                }
            }
            // an odd count of samples peaks at one, an even count beside it
            Window::Triang if last % 2.0 == 0.0 => (n + 1.0) / (last / 2.0 + 1.0),
            Window::Triang => (2.0 * n + 1.0) / (last + 1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_are_symmetric_and_peak_at_one() {
        for (name, window) in Window::NAMED {
            assert_eq!(window.name(), name);
            let held = window.samples(9);
            assert!((held[4] - 1.0).abs() < 1e-15, "{name}: {held:?}");
            assert!(held.iter().eq(held.iter().rev()), "{name}: {held:?}");
            assert_eq!(window.ramp(4), held[..4], "{name}");
            assert_eq!(window.samples(1), [1.0]);
            assert!(window.samples(0).is_empty() && window.ramp(0).is_empty());
        }
    }

    #[test]
    fn shapes_are_their_definitions() {
        assert_eq!(Window::Triang.samples(4), [0.25, 0.75, 0.75, 0.25]);
        assert_eq!(Window::Triang.samples(3), [0.5, 1.0, 0.5]);
        assert_eq!(Window::Bartlett.samples(5), [0.0, 0.5, 1.0, 0.5, 0.0]);
        let hann = Window::Hann.samples(5);
        for (got, expected) in hann.iter().zip([0.0, 0.5, 1.0, 0.5, 0.0]) {
            assert!((got - expected).abs() < 1e-15, "{hann:?}");
        }
    }
}
