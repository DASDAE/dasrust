//! `Patch.stalta`.

use dasrust_core::error::Kind;
use dasrust_core::kernels::{detect, lanes};
use dasrust_core::units::{bounds, num::Num, registry::Reads, times};

use super::amount::Amount;
use super::call::{Arg, Call};
use super::rate::even;
use super::units::{pints, with_units};
use super::window::window;
use super::{PLACED, by_float, refused, regridded};
use crate::attrs::Value;
use crate::data::Data;
use crate::error::Result;
use crate::patch::Patch;

/// The options of `Patch::stalta`, dascore's defaults by `Default`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Stalta {
    samples: bool,
}

impl Stalta {
    /// Whether a window given as a plain number is in samples, not in the
    /// units of the dimension.
    pub fn samples(mut self, samples: bool) -> Stalta {
        self.samples = samples;
        self
    }
}

impl Patch {
    /// The patch with the mean of a short window over that of a long one,
    /// both ending at each sample (`Patch.stalta`): NaN until the long
    /// window is full, and where either holds one. The windows are
    /// `(short, long)`, in seconds along times.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Patch, Ratio, exact_time, manager};
    /// use dasrust::Stalta;
    /// # let time = exact_time(0, Ratio::from_integer(500_000_000), 4)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let data = Data::from_vec(vec![1.0, 1.0, 1.0, 4.0], vec![4])?;
    /// # let patch = Patch::new(data, coords, Attrs::new())?;
    ///
    /// let ratio = patch.stalta("time", (0.5, 1.5), &Stalta::default())?;
    /// # assert_eq!(ratio.view::<f64>()?[[3]], 2.0);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn stalta(
        &self,
        dim: &str,
        windows: (impl Into<Amount>, impl Into<Amount>),
        options: &Stalta,
    ) -> Result<Patch> {
        let (short, long) = (windows.0.into(), windows.1.into());
        if !exceeds(&long, &short)? {
            let message = format!(
                "The long-term window must exceed the short-term window, got {}.",
                long.shown()
            );
            return Err(refused(Kind::Parameter, message));
        }
        let axis = self.one_axis(dim, &short.clone().into())?;
        // as dascore names what asks
        even(self.coords(), dim, "_roller")?;
        let count = |amount| window(self.coords(), dim, amount, options.samples, false);
        let mut op = detect::Stalta {
            short: count(&short)?,
            long: count(&long)?,
            scale: None,
        };
        let mut attrs = self.attrs().clone();
        if let Some(Value::Str(units)) = self.attrs().get("data_units").filter(|u| **u != "".into())
        {
            attrs = with_units(&attrs, true, &[units])?;
            // a number in the units scales both means, as dascore's do
            let number = times(Num::Int(1), units, &mut Reads::default());
            let number = number.ok_or_else(|| pints(units))?.0.float();
            op.scale = (number != 1.0).then_some(number);
        }
        let attrs = attrs.restated("data_type", "stalta".into());
        let coords = regridded(self.coords().clone(), dim)?;
        // dascore rolls a lone trace with pandas, to which infinity is NaN
        let alone = self.shape().iter().filter(|n| **n != 1).count() < 2;
        let (dense, float) = self.data().floats()?;
        let out = match dense.size() {
            0 => dense,
            _ => by_float!(float, T => {
                let x = lanes::view::<T>(&dense).expect(PLACED);
                let ratio = op.ratio_any(&x, axis, alone).ok_or_else(|| {
                    refused(Kind::Overflow, "The sum of a window is past float64.")
                })?;
                lanes::narrowed::<T>(ratio)
            }),
        };
        let data = Data::made(out, float)?;
        let call = Call::new("stalta", "1.1")
            .given(dim, Arg::Tuple(vec![short.into(), long.into()]))
            .option("samples", Arg::Bool(options.samples), Arg::Bool(false));
        self.processed(&attrs, coords, data, &call)
    }
}

/// Whether one amount is more than another, in its units: as pint compares
/// them, a plain number with one of no dimension alone.
fn exceeds(long: &Amount, short: &Amount) -> Result<bool> {
    let ((high, of), (low, to)) = (long.parts(), short.parts());
    let high = match of == to {
        true => high,
        false => {
            let [of, to] = [of, to].map(|units| units.unwrap_or("dimensionless"));
            let read = bounds::converted((high, of), Some(to), &mut Reads::default());
            let read = read.ok_or_else(|| pints(of))?;
            match (long.parts().1.is_some(), short.parts().1.is_some()) {
                (true, true) => read?,
                (known, _) => read.map_err(|_| {
                    let plain = match if known { low } else { high } {
                        Num::Int(_) => "int",
                        Num::Float(_) => "float",
                    };
                    let message = format!("Cannot compare PlainQuantity and <class '{plain}'>");
                    refused(Kind::Value, message)
                })?,
            }
        }
    };
    Ok(match (high, low) {
        (Num::Int(high), Num::Int(low)) => high > low,
        _ => high.float() > low.float(),
    })
}
