//! `Patch.notch_filter`.

use dasrust_core::error::Kind;
use dasrust_core::kernels::dense::Dense;
use dasrust_core::kernels::design;
use dasrust_core::kernels::iir::Filtfilt;
use dasrust_core::kernels::lanes::{self, Sample};
use dasrust_core::kernels::ops::Float;
use dasrust_core::units::{bounds, registry::Reads};
use dasrust_core::values::text::{py_float, py_repr, py_tuple};

use super::amount::Amount;
use super::call::{Arg, Call};
use super::filter::{padded, unstable};
use super::rate::sampling_rate;
use super::refused;
use crate::data::Data;
use crate::error::{Error, Result};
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
        q: f64,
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
        self.named(&given)?;
        let each = given.iter().map(|(dim, at)| self.notch(dim, at, q));
        let filters: Vec<Filtfilt> = each.collect::<Result<_>>()?;
        let data = notched(self.data(), &filters)?;
        let call = Call::new("notch_filter", "1.1").given("q", Arg::Amount(q.into()));
        let call = (given.into_iter()).fold(call, |call, (dim, at)| call.given(dim, at.into()));
        Ok(self.processed(self.coords().clone(), data, &call))
    }

    /// Refused unless every name is a dimension's, and there is one
    /// (`get_dim_axis_value`).
    fn named(&self, given: &[(&str, Amount)]) -> Result<()> {
        let known = |(dim, _): &&(&str, Amount)| self.dims().iter().any(|held| held == dim);
        if !given.iter().any(|one| known(&one)) {
            let shown = |(dim, at): &(&str, Amount)| format!("{}: {}", py_repr(dim), at.shown());
            let message = format!(
                "You must specify at least one dimension name in args or kwargs. You passed the \
                 following kwargs: {{{}}} args: () to a patch with dimensions {}",
                given.iter().map(shown).collect::<Vec<_>>().join(", "),
                py_tuple(self.dims())
            );
            return Err(refused(Kind::Parameter, message));
        }
        let unknown: Vec<String> = (given.iter().filter(|one| !known(one)))
            .map(|(dim, _)| py_repr(dim))
            .collect();
        if !unknown.is_empty() {
            let message = format!(
                "The following input dimensions are not found in the patch. {{{}}}",
                unknown.join(", ")
            );
            return Err(refused(Kind::PatchCoordinate, message));
        }
        Ok(())
    }

    /// The filter of a notch along a dimension.
    fn notch(&self, dim: &str, at: &Amount, q: f64) -> Result<Filtfilt> {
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
                let inverted = bounds::inverse((number, units), to, &mut Reads::default());
                let number = inverted.ok_or_else(|| Error::NeedsDascore {
                    why: format!("the units of a filter along {dim} are pint's to read"),
                })?;
                number?.float()
            }
        };
        let rate = sampling_rate(self.coords(), dim, "notch_filter")?;
        let nyquist = 0.5 * rate.hertz;
        if rate.round(hertz) > nyquist {
            let (top, hertz) = (py_float(nyquist), py_float(hertz));
            let message = format!("possible filter values are in [0, {top}] you passed {hertz}");
            return Err(refused(Kind::FilterValue, message));
        }
        let section = design::notch(2.0 * hertz / rate.hertz, q)?;
        let axis = self.coords().axis(dim)?;
        Filtfilt::of_section(axis, section).ok_or_else(unstable)
    }
}

/// The samples run through each filter in turn, in float64, float32 ones
/// stored in float32 again.
fn notched(data: &Data, filters: &[Filtfilt]) -> Result<Data> {
    fn run<T: Sample>(dense: &Dense, filters: &[Filtfilt]) -> Option<Dense> {
        let (first, rest) = filters.split_first()?;
        let mut held = first.filtered_any(&lanes::view::<T>(dense)?)?;
        for filter in rest {
            held = filter.filtered_any(&held.view())?;
        }
        Some(lanes::narrowed::<T>(held))
    }
    let (dense, float) = data.floats()?;
    for filter in filters {
        padded(dense.shape()[filter.axis], filter.edge())?;
    }
    if dense.size() == 0 {
        return Data::made(dense, float);
    }
    let out = match float {
        Float::F32 => run::<f32>(&dense, filters),
        _ => run::<f64>(&dense, filters),
    };
    Data::made(out.expect("lanes past each filter's extension"), float)
}
