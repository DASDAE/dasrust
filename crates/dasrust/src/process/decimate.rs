//! `Patch.decimate`.

use std::sync::Arc;

use dasrust_core::error::Kind;
use dasrust_core::kernels::correlate::Correlation;
use dasrust_core::kernels::design;
use dasrust_core::kernels::edges::Mode;
use dasrust_core::kernels::filter::Sections;
use dasrust_core::kernels::lanes;
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::reshape;

use super::call::{Arg, Call};
use super::filter::{filtered, padded, unstable};
use super::rate::unsegmented;
use super::{PLACED, by_float, fits, refused, regridded};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::Data;
use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::select::Indexer;

/// The filter `Patch::decimate` runs first, so what lies above the new
/// Nyquist frequency is not folded below it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Antialias {
    /// A Chebyshev low pass of order 8, run forward and back.
    #[default]
    Iir,
    /// A low pass of 20 times the factor and one weights, centred on each
    /// sample.
    Fir,
}

impl Antialias {
    fn name(self) -> &'static str {
        match self {
            Antialias::Iir => "iir",
            Antialias::Fir => "fir",
        }
    }
}

/// The options of `Patch::decimate`, dascore's defaults by `Default`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Decimate {
    /// dascore's `filter_type`: the recursive filter by default, and none
    /// to keep the samples as they are, aliased.
    pub filter: Option<Antialias>,
}

impl Default for Decimate {
    fn default() -> Decimate {
        Decimate {
            filter: Some(Antialias::default()),
        }
    }
}

impl Decimate {
    pub fn filter(mut self, filter: impl Into<Option<Antialias>>) -> Decimate {
        self.filter = filter.into();
        self
    }
}

impl Patch {
    /// The patch with every `factor`-th sample along a dimension, from the
    /// first, after a filter against aliasing (`Patch.decimate`). What
    /// rides the dimension is taken with it. Filtered, float32 samples stay
    /// float32 and integers and bools become float64; unfiltered, data of any
    /// dtype keep it.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager};
    /// use dasrust::{Antialias, Decimate, Patch};
    /// # let time = exact_time(0, Ratio::from_integer(10_000_000), 500)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let patch = Patch::new(Data::from_vec(vec![1.0; 500], vec![500])?, coords, Attrs::new())?;
    ///
    /// let tenth = patch.decimate("time", 10, &Decimate::default())?;
    /// let fir = patch.decimate("time", 10, &Decimate::default().filter(Antialias::Fir))?;
    /// let aliased = patch.decimate("time", 10, &Decimate::default().filter(None))?;
    /// # for one in [tenth, fir, aliased] { assert_eq!(one.shape(), [50]) }
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn decimate(&self, dim: &str, factor: usize, options: &Decimate) -> Result<Patch> {
        let step = i64::try_from(factor).map_err(|_| {
            let message = "Python int too large to convert to C ssize_t";
            refused(Kind::Overflow, message)
        })?;
        let given = Arg::Int(step);
        let axis = self.one_axis(dim, &given)?;
        if factor == 0 {
            return Err(refused(Kind::Value, "slice step cannot be zero"));
        }
        let held = Arc::new(self.coords().clone());
        let coords = reshape::decimate(&held, &[(dim.into(), step)], MAX_INDEX_RUNS)?;
        let mut coords = CoordManager::clone(&coords);
        let every = |data: &Data| {
            let whole = self.shape().iter().map(|&n| Indexer::Span(0..n));
            let mut picks: Vec<Indexer> = whole.collect();
            picks[axis] = Indexer::Positions((0..self.shape()[axis]).step_by(factor).collect());
            data.taken(&picks)
        };
        let data = match options.filter {
            None => every(self.data())?,
            Some(filter) => {
                unsegmented(self.coords(), dim, "filtered decimate")?;
                coords = regridded(coords, dim)?;
                match filter {
                    Antialias::Iir => every(&smoothed(self.data(), axis, factor)?)?,
                    Antialias::Fir => weighed(self.data(), axis, factor)?,
                }
            }
        };
        let filter = |of: &Decimate| of.filter.map_or(Arg::Null, |f| f.name().into());
        let call = Call::new("decimate", "1.0")
            .given(dim, given)
            .option("filter_type", filter(options), filter(&Decimate::default()))
            .option("copy", Arg::Bool(true), Arg::Bool(true));
        self.processed(self.attrs(), coords, data, &call)
    }
}

/// The samples filtered as scipy's `decimate` filters them by default, but
/// float32 ones in float64, as `pass_filter` filters them.
fn smoothed(data: &Data, axis: usize, factor: usize) -> Result<Data> {
    let designed = design::chebyshev(8, 0.05, 0.8 / factor as f64)?;
    let sections = Sections::new(designed, true).ok_or_else(|| failed(&unstable()))?;
    padded(data.shape()[axis], sections.edge).map_err(|e| failed(&e))?;
    filtered(data, axis, &sections)
}

/// Every `factor`-th sample of those scipy's weights make of the samples
/// and zeros past the ends.
fn weighed(data: &Data, axis: usize, factor: usize) -> Result<Data> {
    if factor == 1 {
        let why = "Invalid cutoff frequency: frequencies must be greater than 0 and less than \
                   fs/2.";
        return Err(failed(&refused(Kind::Value, why)));
    }
    let what = format!("The weights of a factor of {factor}");
    fits(factor.checked_mul(20), &what)?;
    let pass = Correlation {
        axis,
        weights: design::windowed_sinc(10 * factor, 1.0 / factor as f64),
        mode: Mode::Constant,
        cval: 0.0,
        ends: None,
    };
    let (dense, float) = data.floats()?;
    let out = by_float!(float, T => {
        let x = lanes::view::<T>(&dense).expect(PLACED);
        lanes::dense_of(pass.thinned(&x, factor))
    });
    Data::made(out, float)
}

/// `_apply_scipy_decimation`'s refusal, for what scipy refuses.
fn failed(why: &Error) -> Error {
    let why = match why {
        Error::Core(e) => e.message(),
        other => other.to_string(),
    };
    let message = format!(
        "Scipy decimation failed. This can happen for dimensions with few elements. Consider \
         setting filter_type to False. The raised exception was {why}"
    );
    refused(Kind::FilterValue, message)
}
