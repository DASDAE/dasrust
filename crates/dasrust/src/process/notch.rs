//! `Patch.notch_filter`.

use dasrust_core::error::Kind;
use dasrust_core::kernels::design;
use dasrust_core::kernels::iir::{self, Filtfilt};
use dasrust_core::kernels::lanes;
use dasrust_core::units::bounds;
use dasrust_core::values::text::{py_float, py_repr};

use super::amount::Amount;
use super::call::Call;
use super::filter::{long_enough, unstable};
use super::rate::sampling_rate;
use super::units::pints_along;
use super::{PLACED, by_float, refused};
use crate::coords::Number;
use crate::data::{Data, dtype_of};
use crate::error::Result;
use crate::patch::Patch;

impl Patch {
    /// The patch with one frequency taken out along each dimension named,
    /// in turn (`Patch.notch_filter`), by a second-order filter run forward
    /// and back. `q` is the frequency over the width of what goes with it,
    /// so a higher one takes less. A plain number is a frequency or a
    /// wavenumber, in one over the coordinate's units; one with units is
    /// that, or a period or a wavelength. The labels must be evenly spaced.
    /// float32 samples stay float32, and integers and bools become float64.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager};
    /// use dasrust::Patch;
    /// # let time = exact_time(0, Ratio::from_integer(1_000_000), 500)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let samples = (0..500).map(f64::from).collect();
    /// # let patch = Patch::new(Data::from_vec(samples, vec![500])?, coords, Attrs::new())?;
    ///
    /// let mains = patch.notch_filter(&[("time", 60.0)], 30.0)?;
    /// let hum = patch.notch_filter(&[("time", (20.0, "ms"))], 30.0)?;
    /// # assert_eq!((mains.shape(), hum.shape()), (&[500][..], &[500][..]));
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn notch_filter<A: Into<Amount> + Clone>(
        &self,
        notches: &[(&str, A)],
        q: impl Number + Into<Amount>,
    ) -> Result<Patch> {
        // a dimension given twice has its last value, as a keyword has
        let mut given: Vec<(&str, Amount)> = vec![];
        for (dim, at) in notches {
            let at = at.clone().into();
            match given.iter_mut().find(|(held, _)| held == dim) {
                Some((_, held)) => *held = at,
                None => given.push((dim, at)),
            }
        }
        self.named(&given.iter().map(|(dim, _)| *dim).collect::<Vec<_>>())?;
        let q: Amount = q.into();
        let quality = q.parts().0.float();
        let each = given.iter().map(|(dim, at)| self.notch(dim, at, quality));
        // dascore designs every notch before it runs one
        let sections = each.collect::<Result<Vec<_>>>()?;
        let filters = given
            .iter()
            .zip(sections)
            .map(|((dim, _), (axis, section))| {
                let filter = Filtfilt::of_section(axis, section).ok_or_else(unstable)?;
                let fix = "Use a longer record.";
                long_enough(dim, self.shape()[axis], filter.edge(), fix)?;
                Ok(filter)
            });
        let filters = filters.collect::<Result<Vec<_>>>()?;
        let (coords, made) = (self.coords().clone(), dtype_of(self.data().float()?));
        let call = Call::new("notch_filter", "1.1").given("q", q);
        let call = (given.into_iter()).fold(call, |call, (dim, at)| call.given(dim, at));
        self.processed(self.attrs(), coords, &call, made, move |data| {
            notched(data, &filters)
        })
    }

    /// The axis of a dimension, and the section of a notch along it.
    fn notch(&self, dim: &str, at: &Amount, q: f64) -> Result<(usize, [f64; 5])> {
        let hertz = match (at.parts(), self.coords().coord(dim)?.units()) {
            ((number, None), _) => number.float(),
            (_, None) => {
                let message = format!(
                    "Cannot filter {} with {}: the coordinate has no units, so a quantity \
                     cannot be interpreted against it. Pass a plain number instead.",
                    py_repr(dim),
                    at.shown()
                );
                return Err(refused(Kind::Unit, message));
            }
            ((number, Some(units)), Some(to)) => {
                let inverted = bounds::inverse((number, units), to);
                inverted
                    .ok_or_else(|| pints_along("a filter", dim))??
                    .float()
            }
        };
        let rate = sampling_rate(self.coords(), dim, "notch_filter")?;
        let nyquist = 0.5 * rate.hertz;
        if rate.round(hertz) > nyquist {
            let (top, hertz) = (py_float(nyquist), py_float(hertz));
            let message = format!(
                "The frequency of a notch must lie above 0 and no higher than {top}, half the \
                 sampling rate; {hertz} does not."
            );
            return Err(refused(Kind::FilterValue, message));
        }
        let section = design::notch(2.0 * hertz / rate.hertz, q)?;
        Ok((self.coords().axis(dim)?, section))
    }
}

/// The samples run through each filter in turn, in float64, float32 ones
/// stored in float32 again.
fn notched(data: &Data, filters: &[Filtfilt]) -> Result<Data> {
    let (dense, float) = data.floats()?;
    if dense.size() == 0 {
        return Data::made(dense, float);
    }
    let out = by_float!(float, T => {
        let x = lanes::view::<T>(&dense).expect(PLACED);
        iir::in_turn(filters, &x, true)
    });
    Data::made(out.expect("lanes past each filter's extension"), float)
}
