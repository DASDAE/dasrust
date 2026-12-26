//! Methods that level each trace along a dimension: `Patch.detrend`,
//! `Patch.demean`, `Patch.standardize` and `Patch.normalize`.

use dasrust_core::error::Kind;
use dasrust_core::kernels::ops::Along;
pub use dasrust_core::kernels::ops::Norm;
use dasrust_core::kernels::{agc, lanes, missing};

use super::amount::Amount;
use super::call::Call;
use super::window::window;
use super::{PLACED, by_float, refused};
use crate::attrs::{Attrs, Value};
use crate::data::{Data, dtype_of};
use crate::error::Result;
use crate::patch::Patch;

/// The trend `Patch::detrend` takes out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Trend {
    /// The least-squares line.
    #[default]
    Linear,
    /// The mean.
    Constant,
}

/// The options of `Patch::detrend`, dascore's defaults by `Default`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Detrend {
    /// dascore's `type`; a line by default.
    pub trend: Trend,
}

impl Detrend {
    pub fn trend(mut self, trend: Trend) -> Detrend {
        self.trend = trend;
        self
    }
}

/// The options of `Patch::normalize`, dascore's defaults by `Default`:
///
/// ```
/// use dasrust::{Norm, Normalize};
///
/// let whole = Normalize::default().norm(Norm::Max);
/// // automatic gain control over windows of two seconds
/// let gain = Normalize::default().window(2.0);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Normalize {
    pub norm: Norm,
    /// The length of a window centred on each sample, whose norm divides
    /// it; the whole trace's by default.
    pub window: Option<Amount>,
    /// Whether `window` counts samples.
    pub samples: bool,
}

impl Normalize {
    pub fn norm(mut self, norm: Norm) -> Normalize {
        self.norm = norm;
        self
    }

    pub fn window(mut self, window: impl Into<Amount>) -> Normalize {
        self.window = Some(window.into());
        self
    }

    pub fn samples(mut self, samples: bool) -> Normalize {
        self.samples = samples;
        self
    }
}

impl Patch {
    /// The patch with the mean or the least-squares line of each trace
    /// along a dimension taken out (`Patch.detrend`). A NaN is left out of
    /// the fit and stays NaN; a trace of fewer than two samples beside one
    /// comes out NaN.
    pub fn detrend(&self, dim: &str, options: &Detrend) -> Result<Patch> {
        let axis = self.one_axis(dim)?;
        let (op, name) = match options.trend {
            Trend::Linear => (Along::Detrend, "linear"),
            Trend::Constant => (Along::Demean, "constant"),
        };
        let call = Call::new("detrend", "1.1")
            .given("dim", dim)
            .option("type", name, "linear");
        let (coords, made) = (self.coords().clone(), dtype_of(self.data().float()?));
        self.processed(self.attrs(), coords, &call, made, move |data| {
            trended(data, axis, &op)
        })
    }

    /// The patch with the mean of each trace along a dimension taken out
    /// (`Patch.demean`), NaN left out of it.
    pub fn demean(&self, dim: &str) -> Result<Patch> {
        let axis = self.coords().axis(dim)?;
        let call = Call::new("demean", "1.0").option("dim", dim, "time");
        self.along(self.attrs(), &call, axis, Along::Demean)
    }

    /// The patch with each trace along a dimension less its mean, over its
    /// standard deviation (`Patch.standardize`), NaN left out of both. The
    /// attrs no longer name a `data_type`, and units that they state for the
    /// data become `dimensionless`.
    pub fn standardize(&self, dim: &str) -> Result<Patch> {
        let axis = self.coords().axis(dim)?;
        let call = Call::new("standardize", "1.1").given("dim", dim);
        self.along(&self.ratio(), &call, axis, Along::Standardize)
    }

    /// The patch with each trace along a dimension over its norm, or each
    /// sample over the norm of a window centred on it, NaN left out of
    /// either (`Patch.normalize`); what has a norm of zero is left as it is.
    /// The attrs no longer name a `data_type`, and units that they state for
    /// the data become `dimensionless`.
    pub fn normalize(&self, dim: &str, options: &Normalize) -> Result<Patch> {
        let axis = self.coords().axis(dim)?;
        let norm = options.norm;
        let count = match &options.window {
            None if options.norm == Norm::Max && self.shape()[axis] == 0 => {
                let message = format!("{dim} has no samples, so none is the largest.");
                return Err(refused(Kind::Value, message));
            }
            None => None,
            Some(held) => {
                if options.norm == Norm::Bit {
                    let message = "The norm 'bit' scales each sample by its own magnitude, so \
                        a window means nothing. Drop the window, or pick another norm.";
                    return Err(refused(Kind::Parameter, message));
                }
                let count = window(self.coords(), dim, held, options.samples, true, 1)?;
                let length = self.shape()[axis];
                if options.norm == Norm::Max && count > length {
                    let message = format!(
                        "The window holds {count} samples, more than the {length} of {dim}."
                    );
                    return Err(refused(Kind::Parameter, message));
                }
                Some(count)
            }
        };
        let call = Call::new("normalize", "1.1")
            .given("dim", dim)
            .option("norm", options.norm.name(), "l2")
            .option("window", options.window.as_ref(), None)
            .option("samples", options.samples, false);
        let attrs = self.ratio();
        let Some(count) = count else {
            return self.along(&attrs, &call, axis, Along::Normalize(norm));
        };
        let (coords, made) = (self.coords().clone(), dtype_of(self.data().float()?));
        self.processed(&attrs, coords, &call, made, move |data| {
            gained(data, axis, norm, count)
        })
    }

    /// The attrs of samples over others of their kind: units cancel, where
    /// any are stated (`_ratio_metadata`).
    fn ratio(&self) -> Attrs {
        let attrs = self.attrs().restated("data_type", "".into());
        match attrs.get("data_units") {
            Some(Value::Str(held)) if !held.is_empty() => {
                attrs.restated("data_units", "dimensionless".into())
            }
            _ => attrs,
        }
    }
}

/// The trend of each lane taken out, its least-squares line or its mean
/// (`op`). An infinity has no line: scipy refuses one, unless a NaN has
/// dascore fit the lanes itself.
fn trended(data: &Data, axis: usize, op: &Along) -> Result<Data> {
    let (dense, float) = data.floats()?;
    let linear = *op == Along::Detrend;
    let out = by_float!(float, T => {
        let x = lanes::view::<T>(&dense).expect(PLACED);
        if missing::any_nan(&x) {
            lanes::dense_of(missing::detrended(&x, axis, linear))
        } else if linear && x.iter().any(|v| v.is_infinite()) {
            let message = "detrend fits no line to an infinite sample. Make it NaN, which is \
                left out.";
            return Err(refused(Kind::Value, message));
        } else {
            missing::along(op, axis, &dense, float).expect(PLACED)
        }
    });
    Data::made(out, float)
}

/// Each sample over the norm of the window centred on it.
fn gained(data: &Data, axis: usize, norm: Norm, window: usize) -> Result<Data> {
    let (dense, float) = data.floats()?;
    if dense.size() == 0 {
        return Data::made(dense, float);
    }
    let out = by_float!(float, T => {
        let x = lanes::view::<T>(&dense).expect(PLACED);
        agc::scaled(&x, axis, norm, window).map(lanes::dense_of)
    });
    Data::made(out.expect("a window the lanes hold"), float)
}
