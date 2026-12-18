//! Where a neighbourhood filter reads a sample past an axis's end
//! (`Patch.median_filter`, `gaussian_filter`, `sobel_filter`,
//! `savgol_filter`): the boundary modes of dascore's filters, each mapping
//! a place before or after the axis to the sample it reads, or to the
//! constant, as scipy's filters map them.

/// A boundary mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `d c b a | a b c d | d c b a` (also `grid-mirror`).
    Reflect,
    /// `d c b | a b c d | c b a`.
    Mirror,
    /// `a a a | a b c d | d d d`.
    Nearest,
    /// `a b c d | a b c d | a b c d` (also `grid-wrap`).
    Wrap,
    /// The constant past either end (also `grid-constant`).
    Constant,
}

impl Mode {
    /// The mode a filter takes for its name; None for any other.
    pub fn named(name: &str) -> Option<Mode> {
        Some(match name {
            "reflect" | "grid-mirror" => Mode::Reflect,
            "mirror" => Mode::Mirror,
            "nearest" => Mode::Nearest,
            "wrap" | "grid-wrap" => Mode::Wrap,
            "constant" | "grid-constant" => Mode::Constant,
            _ => return None,
        })
    }

    /// The sample place `at` reads along an axis of `n` samples, however
    /// far past its ends; None for the constant.
    pub fn source(self, at: isize, n: usize) -> Option<usize> {
        let len = n as isize;
        if (0..len).contains(&at) {
            return Some(at as usize);
        }
        if n <= 1 && self != Mode::Constant {
            return Some(0);
        }
        let mapped = match self {
            Mode::Constant => return None,
            Mode::Nearest => at.clamp(0, len - 1),
            Mode::Reflect => {
                let period = 2 * len;
                let at = at.rem_euclid(period);
                if at >= len { period - at - 1 } else { at }
            }
            Mode::Mirror => {
                let period = 2 * len - 2;
                let at = at.rem_euclid(period);
                if at >= len { period - at } else { at }
            }
            Mode::Wrap => at.rem_euclid(len),
        };
        Some(mapped as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(mode: Mode, n: usize, from: isize, to: isize) -> Vec<Option<usize>> {
        (from..to).map(|at| mode.source(at, n)).collect()
    }

    #[test]
    fn each_mode_extends_as_named() {
        let s = |v: &[usize]| v.iter().map(|&k| Some(k)).collect::<Vec<_>>();
        assert_eq!(read(Mode::Reflect, 4, -3, 0), s(&[2, 1, 0]));
        assert_eq!(read(Mode::Reflect, 4, 4, 7), s(&[3, 2, 1]));
        assert_eq!(read(Mode::Mirror, 4, -3, 0), s(&[3, 2, 1]));
        assert_eq!(read(Mode::Mirror, 4, 4, 7), s(&[2, 1, 0]));
        assert_eq!(read(Mode::Nearest, 4, -2, 0), s(&[0, 0]));
        assert_eq!(read(Mode::Wrap, 4, -2, 0), s(&[2, 3]));
        assert_eq!(read(Mode::Wrap, 4, 4, 6), s(&[0, 1]));
        assert_eq!(read(Mode::Constant, 4, -1, 0), vec![None]);
        // past a whole period, and an axis of one sample
        assert_eq!(read(Mode::Reflect, 3, -8, -5), s(&[1, 0, 0]));
        assert_eq!(read(Mode::Mirror, 3, 6, 9), s(&[2, 1, 0]));
        assert_eq!(read(Mode::Reflect, 1, -2, 2), s(&[0, 0, 0, 0]));
    }
}
