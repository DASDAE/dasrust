//! Methods that level each trace along a dimension: `Patch.detrend`,
//! `Patch.demean`, `Patch.standardize` and `Patch.normalize`.

use dasrust_core::error::Kind;
use dasrust_core::kernels::ops::{Along, Norm as Kernel};
use dasrust_core::kernels::{agc, lanes, missing};
use dasrust_core::values::text::{py_repr, py_tuple};

use super::along::{along, samples, whole};
use super::amount::Amount;
use super::call::{Arg, Call};
use super::{PLACED, by_float, refused};
use crate::data::Data;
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

/// What `Patch::normalize` divides by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Norm {
    /// The sum of the magnitudes, or over windows their mean.
    L1,
    /// The root of the sum of the squares, or over windows their root mean.
    #[default]
    L2,
    /// The largest magnitude.
    Max,
    /// Each sample's own magnitude, which leaves its sign.
    Bit,
}

impl Norm {
    fn name(self) -> &'static str {
        match self {
            Norm::L1 => "l1",
            Norm::L2 => "l2",
            Norm::Max => "max",
            Norm::Bit => "bit",
        }
    }

    fn kernel(self) -> Kernel {
        match self {
            Norm::L1 => Kernel::L1,
            Norm::L2 => Kernel::L2,
            Norm::Max => Kernel::Max,
            Norm::Bit => Kernel::Bit,
        }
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
        let dims = self.dims();
        let Some(axis) = dims.iter().position(|d| d == dim) else {
            let dims = py_tuple(dims);
            let message = format!("dim '{dim}' is not in patch dimensions {dims}");
            return Err(refused(Kind::Parameter, message));
        };
        let (op, name) = match options.trend {
            Trend::Linear => (Along::Detrend, "linear"),
            Trend::Constant => (Along::Demean, "constant"),
        };
        let call = Call::new("detrend", "1.1").given("dim", dim.into()).option(
            "type",
            name.into(),
            "linear".into(),
        );
        let data = trended(self.data(), axis, &op)?;
        Ok(self.processed(self.attrs(), self.coords().clone(), data, &call))
    }

    /// The patch with the mean of each trace along a dimension taken out
    /// (`Patch.demean`), NaN left out of it.
    pub fn demean(&self, dim: &str) -> Result<Patch> {
        let axis = self.coords().axis(dim)?;
        let data = along(self.data(), axis, &Along::Demean)?;
        let call = Call::new("demean", "1.0").option("dim", dim.into(), "time".into());
        Ok(self.processed(self.attrs(), self.coords().clone(), data, &call))
    }

    /// The patch with each trace along a dimension less its mean, over its
    /// standard deviation (`Patch.standardize`), NaN left out of both. The
    /// attrs no longer name a `data_type`.
    pub fn standardize(&self, dim: &str) -> Result<Patch> {
        let axis = self.coords().axis(dim)?;
        let data = along(self.data(), axis, &Along::Standardize)?;
        let call = Call::new("standardize", "1.0").given("dim", dim.into());
        let attrs = self.attrs().restated("data_type", "".into());
        Ok(self.processed(&attrs, self.coords().clone(), data, &call))
    }

    /// The patch with each trace along a dimension over its norm, or each
    /// sample over the norm of a window centred on it, NaN left out of
    /// either (`Patch.normalize`); what has a norm of zero is left as it is.
    /// The attrs no longer name a `data_type`.
    pub fn normalize(&self, dim: &str, options: &Normalize) -> Result<Patch> {
        let axis = self.coords().axis(dim)?;
        let data = match &options.window {
            None if options.norm == Norm::Max && self.shape()[axis] == 0 => {
                let message = "zero-size array to reduction operation fmax which has no identity";
                return Err(refused(Kind::Value, message));
            }
            None => along(self.data(), axis, &Along::Normalize(options.norm.kernel()))?,
            Some(window) => {
                let window = self.window(dim, window, options)?;
                gained(self.data(), axis, options.norm, window)?
            }
        };
        let window = Arg::from(options.window.as_ref());
        let call = Call::new("normalize", "1.0")
            .given("dim", dim.into())
            .option("norm", options.norm.name().into(), "l2".into())
            .option("window", window, Arg::Null)
            .option("samples", Arg::Bool(options.samples), Arg::Bool(false));
        let attrs = self.attrs().restated("data_type", "".into());
        Ok(self.processed(&attrs, self.coords().clone(), data, &call))
    }

    /// The window of a normalization, an odd number of samples so it is
    /// centred on one (`resolve_window`).
    fn window(&self, dim: &str, amount: &Amount, options: &Normalize) -> Result<usize> {
        if options.norm == Norm::Bit {
            let message = "normalize(norm='bit') scales each sample by its own magnitude, \
                so a window means nothing. Drop the window, or pick another norm.";
            return Err(refused(Kind::Parameter, message));
        }
        let (number, units) = amount.parts();
        let counted = options.samples && units.is_none();
        let coord = self.coords().coord(dim)?;
        let numeric = || {
            let message = format!("Coordinate {} holds text, not numbers.", py_repr(dim));
            let numeric = coord.numeric();
            numeric.ok_or_else(|| refused(Kind::Coord, message))
        };
        let count = match counted {
            true => whole(number.float())?,
            false => samples(numeric()?, dim, amount)?,
        };
        let length = coord.length()? as i128;
        let shown = amount.shown();
        if !counted && count > length {
            let message = format!(
                "value of {shown} with samples={count} results in a window larger than \
                 coordinate length of {length}."
            );
            return Err(refused(Kind::Parameter, message));
        }
        if count < 1 {
            let hint = match counted {
                true => "Try increasing its value.".to_string(),
                false => format!(
                    "The value is in the units of {dim}, which is sampled every {}; increase \
                     it, or use samples=True to give the window in samples.",
                    super::rate::step_shown(coord)?
                ),
            };
            let message = format!(
                "Window must have at least 1 samples along each dimension. {dim} has {count} \
                 samples. {hint}"
            );
            return Err(refused(Kind::Parameter, message));
        }
        if options.norm == Norm::Max && count > length {
            let axis = self.coords().axis(dim)?;
            let message =
                format!("Window size ({count}) larger than data size ({length}) along axis {axis}");
            return Err(refused(Kind::Parameter, message));
        }
        // scipy makes a weight for each sample of a window
        let fits = usize::try_from(count).map(|n| Vec::<f64>::new().try_reserve_exact(n));
        if !matches!(fits, Ok(Ok(()))) {
            let message = format!("A window of {count} samples does not fit in memory.");
            return Err(refused(Kind::Memory, message));
        }
        match (count % 2 == 1, counted) {
            (true, _) => Ok(count as usize),
            (false, true) => {
                let message = format!(
                    "Windows must hold an odd number of samples, so that one can be centered \
                     on the sample it belongs to, but {dim} has a value of {count} samples."
                );
                Err(refused(Kind::Parameter, message))
            }
            (false, false) if count + 1 > length => {
                let message = format!(
                    "A window of {shown} along {dim} rounds up to {} samples to be centered, \
                     which is longer than the {length} samples {dim} has.",
                    count + 1
                );
                Err(refused(Kind::Parameter, message))
            }
            (false, false) => Ok(count as usize + 1),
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
            let message = "array must not contain infs or NaNs";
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
        agc::scaled(&x, axis, norm.kernel(), window).map(lanes::dense_of)
    });
    Data::made(out.expect("a window the lanes hold"), float)
}
