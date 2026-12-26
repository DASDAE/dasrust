//! `Patch.pass_filter`.

use dasrust_core::error::Kind;
use dasrust_core::kernels::design::{self, butterworth};
use dasrust_core::kernels::filter::Sections;
use dasrust_core::kernels::lanes;
use dasrust_core::units::bounds;
use dasrust_core::units::num::Num;
use dasrust_core::values::text::py_float;

use super::amount::{Amount, Band};
use super::call::{Arg, Call};
use super::rate::{Rate, sampling_rate};
use super::units::pints_along;
use super::{PLACED, by_float, refused};
use crate::data::{Data, dtype_of};
use crate::error::{Error, Result};
use crate::patch::Patch;

/// The options of `Patch::pass_filter`, dascore's defaults by `Default`,
/// each set by its builder method:
///
/// ```
/// use dasrust::PassFilter;
///
/// let options = PassFilter::default().corners(2).zerophase(false);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PassFilter {
    /// The filter's order; 4 by default. Rounding grows with it, as with
    /// scipy: from about 100 the answer does not hold.
    pub corners: usize,
    /// Whether the filter runs forward and back, so it shifts no phase, as
    /// it does by default.
    pub zerophase: bool,
}

impl Default for PassFilter {
    fn default() -> PassFilter {
        PassFilter {
            corners: 4,
            zerophase: true,
        }
    }
}

impl PassFilter {
    pub fn corners(mut self, corners: usize) -> PassFilter {
        self.corners = corners;
        self
    }

    pub fn zerophase(mut self, zerophase: bool) -> PassFilter {
        self.zerophase = zerophase;
        self
    }

    fn call(&self, dim: &str, band: &Band) -> Call {
        let ends = [&band.low, &band.high].map(|end| Arg::from(end.as_ref()));
        let default = PassFilter::default();
        Call::new("pass_filter", "1.2")
            .given(dim, Arg::Tuple(ends.into()))
            .option("corners", self.corners, default.corners)
            .option("zerophase", self.zerophase, default.zerophase)
    }
}

impl Patch {
    /// The patch passed through a Butterworth filter along a dimension
    /// (`Patch.pass_filter`): a band of it, or what lies above or below one
    /// limit (`Band`). The labels must be evenly spaced. float32 samples
    /// stay float32, and integers and bools become float64; a NaN reaches
    /// every sample the filter reads it for, as with scipy.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager};
    /// use dasrust::{Band, PassFilter, Patch};
    /// # let time = exact_time(0, Ratio::from_integer(10_000_000), 500)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let samples = (0..500).map(f64::from).collect();
    /// # let patch = Patch::new(Data::from_vec(samples, vec![500])?, coords, Attrs::new())?;
    ///
    /// let band = patch.pass_filter("time", (1.0, 10.0), &PassFilter::default())?;
    /// let slow = Band::above((0.5, "s"));
    /// let once = PassFilter::default().corners(2).zerophase(false);
    /// let slow = patch.pass_filter("time", slow, &once)?;
    /// # assert_eq!((band.shape(), slow.shape()), (&[500][..], &[500][..]));
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn pass_filter(
        &self,
        dim: &str,
        band: impl Into<Band>,
        options: &PassFilter,
    ) -> Result<Patch> {
        let band = band.into();
        let ends = [&band.low, &band.high].map(Option::as_ref);
        let unlimited = || {
            let message = "pass_filter needs a limit, and those given are NaN.";
            refused(Kind::FilterValue, message)
        };
        if ends.iter().flatten().all(|end| end.is_nan()) {
            return Err(unlimited());
        }
        let axis = self.coords().axis(dim)?;
        // a limit of NaN is none, once its units are read
        let limits = self.limits(dim, ends)?;
        let limits = limits.map(|limit| limit.filter(|x| !x.float().is_nan()));
        if limits.iter().all(Option::is_none) {
            return Err(unlimited());
        }
        let rate = sampling_rate(self.coords(), dim, "pass_filter")?;
        let sections = designed(rate, limits, options)?;
        let made = dtype_of(self.data().float()?);
        if sections.start.is_some() {
            let fix = "Use a longer record or fewer corners, or turn zerophase off.";
            long_enough(dim, self.shape()[axis], sections.edge, fix)?;
        }
        let (call, coords) = (options.call(dim, &band), self.coords().clone());
        self.processed(self.attrs(), coords, &call, made, move |data| {
            filtered(data, axis, &sections)
        })
    }

    /// A filter's limits along a dimension in one over its units
    /// (`get_filter_units`): plain numbers as they are.
    fn limits(&self, dim: &str, ends: [Option<&Amount>; 2]) -> Result<[Option<Num>; 2]> {
        let given = ends.map(|end| end.map(Amount::parts));
        if given.iter().flatten().all(|(_, units)| units.is_none()) {
            return Ok(given.map(|end| end.map(|(number, _)| number)));
        }
        let given = given.map(|end| end.map(|(n, units)| (n, units.unwrap_or("dimensionless"))));
        let to = self.coords().coord(dim)?.units().map(|u| &**u);
        let limits = bounds::inverted(given, to, dim);
        Ok(limits.ok_or_else(|| pints_along("a filter", dim))??)
    }
}

/// The sections passing the band between these limits (`_design`).
fn designed(rate: Rate, limits: [Option<Num>; 2], options: &PassFilter) -> Result<Sections> {
    let round = |x: f64| rate.round(x);
    let nyquist = 0.5 * rate.hertz;
    let fraction = |limit: Num| round(round(limit.float()) / nyquist);
    let [low, high] = limits;
    let limits = || [low, high].into_iter().flatten();
    for limit in limits() {
        let within = fraction(limit);
        if !(0.0 < within && within < 1.0) {
            let (top, limit) = (py_float(nyquist), limit.repr());
            let message = format!(
                "The limits of a filter must lie between 0 and {top}, half the sampling rate, \
                 both left out; {limit} does not."
            );
            // dascore leaves a limit at either end to scipy
            let kind = match limits().all(|x| (0.0..=1.0).contains(&fraction(x))) {
                true => Kind::Value,
                false => Kind::FilterValue,
            };
            return Err(refused(kind, message));
        }
    }
    let band = match (low, high) {
        (Some(low), Some(high)) if fraction(high) <= fraction(low) => {
            let (low, high) = (low.repr(), high.repr());
            let message =
                format!("The low limit of a filter, {low}, must be below the high one, {high}.");
            return Err(refused(Kind::FilterValue, message));
        }
        (Some(low), Some(high)) => design::Band::Between(fraction(low), fraction(high)),
        (Some(low), None) => design::Band::Above(fraction(low)),
        (None, Some(high)) => design::Band::Below(fraction(high)),
        (None, None) => unreachable!("a band has a limit"),
    };
    let sections = butterworth(options.corners, band)?;
    Sections::new(sections, options.zerophase).ok_or_else(unstable)
}

/// The refusal of a filter with no steady state to start from.
pub(super) fn unstable() -> Error {
    let message = "The filter is not stable. Give it other values.";
    refused(Kind::Value, message)
}

/// Refuses a dimension of no more samples than a filter run forward and back
/// reads past each end, its `edge`.
pub(super) fn long_enough(dim: &str, length: usize, edge: usize, fix: &str) -> Result<()> {
    if length > edge {
        return Ok(());
    }
    let message = format!(
        "{dim} has {length} samples, and the filter needs at least {}. {fix}",
        edge + 1
    );
    Err(refused(Kind::Value, message))
}

/// The samples run through sections along an axis longer than their edge,
/// in float64, float32 ones stored in float32 again.
pub(super) fn filtered(data: &Data, axis: usize, sections: &Sections) -> Result<Data> {
    let (dense, float) = data.floats()?;
    if dense.size() == 0 {
        return Data::made(dense, float);
    }
    let out = by_float!(float, T => {
        let x = lanes::view::<T>(&dense).expect(PLACED);
        sections.filtered_any(&x, axis).map(lanes::dense_of)
    });
    Data::made(out.expect("lanes the sections run on"), float)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attrs::{Attrs, Value};
    use crate::coords::{exact_time, manager, range};
    use dasrust_core::lazy::recipe::Recipe;
    use dasrust_core::lazy::source::{Constant, Source};
    use dasrust_core::values::{CoordDType, DType, Num as Label};
    use num_rational::Ratio;

    /// A patch of `data` over 2 channels 5 m apart and 100 times 10 ms
    /// apart.
    fn patch(data: Data, attrs: Attrs) -> Patch {
        let time = exact_time(0, Ratio::from(10_000_000), 100).unwrap();
        let coords = vec![
            ("channel", None, range(0.0, 5.0, 2, Some("m")).unwrap()),
            ("time", None, time),
        ];
        Patch::new(data, manager(&["channel", "time"], coords).unwrap(), attrs).unwrap()
    }

    fn constant(dtype: DType) -> Data {
        let constant = Source::Constant(Constant {
            value: Label::PyFloat(2.0),
            dtype: CoordDType::native(dtype),
        });
        let recipe = Recipe::of_source(constant, vec![2, 100], vec![0, 0], vec![2, 100]);
        Data::lazy(recipe).unwrap()
    }

    #[test]
    fn a_lazy_patch_is_read_once_and_keeps_its_samples() {
        let lazy = patch(constant(DType::named("float32").unwrap()), Attrs::new());
        let out = lazy
            .pass_filter("time", Band::below(10), &PassFilter::default())
            .unwrap();
        assert!(out.is_loaded() && lazy.is_loaded());
        // a low pass keeps a constant
        let samples = out.view::<f32>().unwrap();
        assert!(samples.iter().all(|v| (v - 2.0).abs() < 1e-6));
        assert!(lazy.view::<f32>().unwrap().iter().all(|v| *v == 2.0));
    }

    #[cfg(feature = "spool")]
    #[test]
    fn filtering_a_spool_leaves_its_members_lazy() {
        let members =
            (0..3).map(|_| patch(constant(DType::named("float32").unwrap()), Attrs::new()));
        let spool = crate::Spool::new(members.collect::<Vec<_>>()).unwrap();
        for member in spool.iter() {
            let options = PassFilter::default();
            let out = member
                .unwrap()
                .pass_filter("time", Band::below(10), &options);
            assert!(out.unwrap().is_loaded());
        }
        assert!(spool.iter().all(|member| !member.unwrap().is_loaded()));
        // and one loaded is held by who loaded it, not by the spool
        let member = spool.get(0).unwrap().load().unwrap();
        let out = member.notch_filter(&[("time", 10.0)], 30.0).unwrap();
        // laid out in order, as numpy is handed them
        assert!(out.view::<f32>().unwrap().as_slice().is_some());
        assert!(member.is_loaded() && !spool.get(0).unwrap().is_loaded());
    }

    #[test]
    fn a_call_is_recorded_and_attrs_of_no_data_id_gain_none() {
        let data = || Data::from_vec(vec![1.0; 200], vec![2, 100]).unwrap();
        let once = PassFilter::default().zerophase(false);
        let run = |attrs| {
            let out = patch(data(), attrs).pass_filter("time", Band::above((0.5, "s")), &once);
            out.unwrap().attrs().clone()
        };
        let line = "pass_filter(corners='4',time='(0.5 s,None)',zerophase='False')";
        let made = run(Attrs::new());
        let history = Value::List(vec![line.into()]);
        assert_eq!(made, [("history", history.clone())].into_iter().collect());
        let made = run([("data_id", "a"), ("origin_id", "o")].into_iter().collect());
        assert_eq!(made.get("origin_id"), Some(&"o".into()));
        assert_eq!(made.get("history"), Some(&history));
        assert_ne!(made.get("data_id"), Some(&"a".into()));
    }

    #[test]
    fn what_is_not_filtered_is_refused() {
        let options = PassFilter::default();
        let refused = |dtype: &str, dim, band: Band| {
            let patch = patch(constant(DType::named(dtype).unwrap()), Attrs::new());
            patch.pass_filter(dim, band, &options).unwrap_err()
        };
        let times = refused("datetime64[ns]", "time", Band::below(10));
        assert_eq!(times.kind(), Some(Kind::Type));
        let short = refused("float64", "channel", Band::below(0.05));
        assert_eq!(short.kind(), Some(Kind::Value));
        let pints = refused("float64", "time", Band::below((5.0, "degC")));
        assert!(matches!(pints, Error::NeedsDascore { .. }), "{pints}");
    }
}
