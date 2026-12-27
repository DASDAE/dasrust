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
use super::filter::filtered;
use super::rate::unsegmented;
use super::{PLACED, by_float, fits, refused, regridded};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::{Data, dtype_of};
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
            let message = format!("decimate: a factor of {factor} is too large.");
            refused(Kind::Overflow, message)
        })?;
        let axis = self.one_axis(dim)?;
        if factor == 0 {
            let message = "decimate: the factor must be 1 or more, not 0.";
            return Err(refused(Kind::Value, message));
        }
        let held = Arc::new(self.coords().clone());
        let coords = reshape::decimate(&held, &[(dim.into(), step)], MAX_INDEX_RUNS)?;
        let mut coords = CoordManager::clone(&coords);
        let every = move |data: Data| {
            let whole = data.shape().iter().map(|&n| Indexer::Span(0..n));
            let mut every: Vec<Indexer> = whole.collect();
            every[axis] = Indexer::Positions((0..data.shape()[axis]).step_by(factor).collect());
            data.taken(&every)
        };
        if options.filter.is_some() {
            unsegmented(self.coords(), dim, "filtered decimate")?;
            coords = regridded(coords, dim)?;
        }
        let filter = |of: &Decimate| of.filter.map_or(Arg::Null, |f| f.name().into());
        let call = Call::new("decimate", "1.1")
            .given(dim, Arg::Int(step))
            .option("filter_type", filter(options), filter(&Decimate::default()))
            .option("copy", true, true);
        let (attrs, length) = (self.attrs(), self.shape()[axis]);
        match options.filter {
            None => {
                let made = self.dtype().clone();
                self.processed(attrs, coords, &call, made, move |data| every(data.clone()))
            }
            Some(Antialias::Iir) => {
                let sections = smoothing(dim, length, factor)?;
                let made = dtype_of(self.data().float()?);
                self.processed(attrs, coords, &call, made, move |data| {
                    every(filtered(data, axis, &sections)?)
                })
            }
            Some(Antialias::Fir) => {
                let pass = weighing(axis, factor)?;
                let made = dtype_of(self.data().float()?);
                self.processed(attrs, coords, &call, made, move |data| {
                    weighed(data, &pass, factor)
                })
            }
        }
    }
}

/// The filter scipy's `decimate` runs by default, over lanes of `length`
/// samples; float32 ones are run in float64, as `pass_filter` runs them.
fn smoothing(dim: &str, length: usize, factor: usize) -> Result<Sections> {
    let designed = design::chebyshev(8, 0.05, 0.8 / factor as f64)?;
    let sections = Sections::new(designed, true).ok_or_else(|| {
        failed(&format!(
            "no filter is stable for a factor of {factor}; decimate in several steps"
        ))
    })?;
    if length <= sections.edge {
        let edge = sections.edge;
        return Err(failed(&format!(
            "{dim} has {length} samples and the filter needs more than {edge}; use a longer \
             record, or no filter"
        )));
    }
    Ok(sections)
}

/// scipy's weights of a factor, run over the samples and zeros past the
/// ends.
fn weighing(axis: usize, factor: usize) -> Result<Correlation> {
    if factor == 1 {
        return Err(failed("a factor of 1 keeps every sample; use no filter"));
    }
    let what = format!("The weights of a factor of {factor}");
    fits(factor.checked_mul(20), &what)?;
    Ok(Correlation {
        axis,
        weights: design::windowed_sinc(10 * factor, 1.0 / factor as f64),
        mode: Mode::Constant,
        cval: 0.0,
        ends: None,
    })
}

/// Every `factor`-th sample of those the weights make.
fn weighed(data: &Data, pass: &Correlation, factor: usize) -> Result<Data> {
    let (dense, float) = data.floats()?;
    let out = by_float!(float, T => {
        let x = lanes::view::<T>(&dense).expect(PLACED);
        lanes::dense_of(pass.thinned(&x, factor))
    });
    Data::made(out, float)
}

/// The refusal of a filter that cannot run (`Kind::FilterValue`).
fn failed(why: &str) -> Error {
    refused(Kind::FilterValue, format!("decimate: {why}."))
}
