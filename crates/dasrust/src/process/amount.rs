//! Amounts along a dimension as a caller states them: plain numbers, in
//! the units the operation reads them in, or numbers of stated units.

use dasrust_core::units::num::Num;
use dasrust_core::units::{self, registry::Reads};
use dasrust_core::values::text::py_float;

/// A number, or a number of units: `2.5`, `10`, `(200.0, "ft")`, the units
/// in any spelling dascore reads (`200.0 * get_quantity("ft")`).
#[derive(Clone, Debug)]
pub struct Amount {
    number: Num,
    units: Option<String>,
}

impl PartialEq for Amount {
    /// Whether the numbers are one, an int no float, of units spelled alike.
    fn eq(&self, other: &Amount) -> bool {
        self.number.identical(other.number) && self.units == other.units
    }
}

impl From<i64> for Amount {
    fn from(value: i64) -> Amount {
        Amount {
            number: Num::Int(value.into()),
            units: None,
        }
    }
}

impl From<f64> for Amount {
    fn from(value: f64) -> Amount {
        Amount {
            number: Num::Float(value),
            units: None,
        }
    }
}

impl From<(i64, &str)> for Amount {
    fn from((value, units): (i64, &str)) -> Amount {
        Amount {
            units: Some(units.into()),
            ..value.into()
        }
    }
}

impl From<(f64, &str)> for Amount {
    fn from((value, units): (f64, &str)) -> Amount {
        Amount {
            units: Some(units.into()),
            ..value.into()
        }
    }
}

impl Amount {
    /// The number, and its units where it has them.
    pub(crate) fn parts(&self) -> (Num, Option<&str>) {
        (self.number, self.units.as_deref())
    }

    /// Whether the number is NaN once its units are read (an infinity of
    /// "0 Hz" is), which dascore reads as none.
    pub(crate) fn is_nan(&self) -> bool {
        let (number, units) = self.parts();
        let read = units.and_then(|text| units::times(number, text, &mut Reads::default()));
        read.map_or(number, |(number, _)| number).float().is_nan()
    }

    /// The amount as Python's `str` shows it; units the core does not read
    /// as they were given.
    pub(crate) fn shown(&self) -> String {
        match self.parts() {
            (number, Some(text)) => units::shown(number, text, &mut Reads::default())
                .unwrap_or_else(|| format!("{} {text}", number.repr())),
            (Num::Int(n), None) => n.to_string(),
            (Num::Float(x), None) => py_float(x),
        }
    }

    /// The amount as Python's `repr` shows it, in a message.
    pub(crate) fn repr(&self) -> String {
        let (number, units) = self.parts();
        units
            .and_then(|text| units::repr(number, text, &mut Reads::default()))
            .unwrap_or_else(|| self.shown())
    }
}

/// The band a filter passes along a dimension: between two limits, or from
/// or up to one. Plain limits are frequencies or wavenumbers, in one over
/// the coordinate's units; limits with units are those, or periods or
/// wavelengths, as dascore reads them.
///
/// ```
/// use dasrust::Band;
///
/// let hertz: Band = (1.0, 10.0).into();
/// let periods: Band = ((0.1, "s"), (1.0, "s")).into();
/// let longer = Band::above((200.0, "ft"));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Band {
    pub(crate) low: Option<Amount>,
    pub(crate) high: Option<Amount>,
}

impl Band {
    /// `(low, ...)`: in frequencies, a high pass.
    pub fn above(low: impl Into<Amount>) -> Band {
        Band {
            low: Some(low.into()),
            high: None,
        }
    }

    /// `(..., high)`: in frequencies, a low pass.
    pub fn below(high: impl Into<Amount>) -> Band {
        Band {
            low: None,
            high: Some(high.into()),
        }
    }
}

impl<A: Into<Amount>, B: Into<Amount>> From<(A, B)> for Band {
    fn from((low, high): (A, B)) -> Band {
        Band {
            low: Some(low.into()),
            high: Some(high.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_is_nan_once_its_units_are_read() {
        let is_nan = |a: Amount| a.is_nan();
        assert!(is_nan(f64::NAN.into()) && is_nan((f64::NAN, "s").into()));
        assert!(is_nan((f64::INFINITY, "0 Hz").into()));
        assert!(is_nan((f64::NAN, "not a unit").into()));
        assert!(!is_nan((f64::INFINITY, "Hz").into()) && !is_nan(1.into()));
    }

    #[test]
    fn amounts_show_as_python_shows_them() {
        let shown = |a: Amount| a.shown();
        assert_eq!(shown(1.into()), "1");
        assert_eq!(shown(1.0.into()), "1.0");
        assert_eq!(shown((10, "Hz").into()), "10 Hz");
        assert_eq!(shown((0.5, "1/m").into()), "0.5 / m");
        assert_eq!(shown((2.0, "not a unit").into()), "2.0 not a unit");
        let repr = |a: Amount| a.repr();
        assert_eq!(repr(1.0.into()), "1.0");
        assert_eq!(repr((1, "Hz").into()), "Quantity(1, \"hertz\")");
        assert_eq!(
            repr((2.0, "m/s^2").into()),
            "Quantity(2.0, \"meter / second ** 2\")"
        );
        assert_eq!(repr((2.0, "not a unit").into()), "2.0 not a unit");
    }
}
