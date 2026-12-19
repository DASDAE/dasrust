//! `Patch.decimate`.

use std::sync::Arc;

use dasrust_core::error::Kind;
use dasrust_core::kernels::correlate::Correlation;
use dasrust_core::kernels::design;
use dasrust_core::kernels::edges::Mode;
use dasrust_core::kernels::filter::Sections;
use dasrust_core::kernels::lanes;
use dasrust_core::kernels::ops::Float;
use dasrust_core::kernels::samples;
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::reshape;

use super::call::{Arg, Call};
use super::filter::{padded, unstable};
use super::rate::unsegmented;
use super::{PLACED, by_float, refused, regridded};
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
        let data = match options.filter {
            None => {
                let every = (0..self.shape()[axis]).step_by(factor).collect();
                let whole = self.shape().iter().map(|&n| Indexer::Span(0..n));
                let mut picks: Vec<Indexer> = whole.collect();
                picks[axis] = Indexer::Positions(every);
                self.data().taken(&picks)?
            }
            Some(filter) => {
                unsegmented(self.coords(), dim, "filtered decimate")?;
                coords = regridded(coords, dim)?;
                thinned(self.data(), axis, factor, filter)?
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

/// Every `factor`-th of the filtered samples, as scipy's `decimate` filters
/// them: by the sections in the data's float, or by the weights over the
/// samples and zeros past the ends.
fn thinned(data: &Data, axis: usize, factor: usize, filter: Antialias) -> Result<Data> {
    let (dense, float) = data.floats()?;
    let corner = 1.0 / factor as f64;
    let out = match filter {
        Antialias::Iir => {
            let designed = design::chebyshev(8, 0.05, 0.8 * corner)?;
            let sections = match float {
                Float::F32 => Sections::single(&designed),
                _ => Sections::new(designed, true),
            };
            let sections = sections.ok_or_else(|| failed(&unstable()))?;
            padded(dense.shape()[axis], sections.edge).map_err(|e| failed(&e))?;
            by_float!(float, T => {
                let x = lanes::view::<T>(&dense).expect(PLACED);
                // an array of no lane has none to filter
                let filtered = match x.is_empty() {
                    true => x.to_owned(),
                    false => sections.filtered_any(&x, axis).expect("lanes past the extension"),
                };
                lanes::dense_of(samples::taken(&filtered.view(), axis, factor))
            })
        }
        Antialias::Fir => {
            if factor == 1 {
                let why = "Invalid cutoff frequency: frequencies must be greater than 0 and \
                    less than fs/2.";
                return Err(failed(&refused(Kind::Value, why)));
            }
            let room = factor
                .checked_mul(20)
                .map(|n| Vec::<f64>::new().try_reserve_exact(n));
            if !matches!(room, Some(Ok(()))) {
                let message = format!("The weights of a factor of {factor} do not fit in memory.");
                return Err(refused(Kind::Memory, message));
            }
            let pass = Correlation {
                axis,
                weights: design::windowed_sinc(10 * factor, corner),
                mode: Mode::Constant,
                cval: 0.0,
                ends: None,
            };
            by_float!(float, T => {
                let x = lanes::view::<T>(&dense).expect(PLACED);
                lanes::dense_of(pass.thinned(&x, factor))
            })
        }
    };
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
