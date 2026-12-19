//! `Patch.resample`.

use std::sync::Arc;

use dasrust_core::coords::build::{Snap, from_data};
use dasrust_core::coords::{Coord, numeric::NumericCoord, query::is_close, select::seconds};
use dasrust_core::error::Kind;
use dasrust_core::kernels::{lanes, spectral};
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::reshape::nested;
use dasrust_core::manager::update::{Update, drop_associated, update};
use dasrust_core::plan::intervals;
use dasrust_core::units::{bounds, registry::Reads};
use dasrust_core::values::{Column, DType, Num, Store, TimeTy};

use super::along::whole;
use super::amount::Amount;
use super::call::{Arg, Call};
use super::interpolate::{numbers, placed};
use super::rate::even;
use super::{PLACED, by_float, refused};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::Data;
use crate::error::{Error, Result};
use crate::patch::Patch;

/// The options of `Patch::resample`, dascore's defaults by `Default`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Resample {
    /// Whether the amount is the number of samples to make, and no period.
    pub samples: bool,
}

impl Resample {
    pub fn samples(mut self, samples: bool) -> Resample {
        self.samples = samples;
        self
    }
}

impl Patch {
    /// The patch at another sampling period along a dimension, from the
    /// first label (`Patch.resample`): its spectrum cut or extended to the
    /// nearest whole number of samples, which are then interpolated where
    /// the period asked lies between two such numbers. A plain number is a
    /// period in seconds along times, and in the coordinate's units along
    /// any other; one with units is that, or a frequency or wavenumber. The
    /// labels must be evenly spaced. What rides the dimension is left out,
    /// and as with dascore the dimension loses its units. float32 samples
    /// stay float32, and integers and bools become float64. dascore's
    /// `window` and other kinds of `interp_kind` are not offered.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager};
    /// use dasrust::{Patch, Resample};
    /// # let time = exact_time(0, Ratio::from_integer(10_000_000), 500)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let patch = Patch::new(Data::from_vec(vec![1.0; 500], vec![500])?, coords, Attrs::new())?;
    ///
    /// let slower = patch.resample("time", 0.02, &Resample::default())?;
    /// let same = patch.resample("time", (50.0, "Hz"), &Resample::default())?;
    /// let longer = patch.resample("time", 800, &Resample::default().samples(true))?;
    /// # assert_eq!((slower.shape()[0], same.shape()[0], longer.shape()[0]), (250, 250, 800));
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn resample(&self, dim: &str, to: impl Into<Amount>, options: &Resample) -> Result<Patch> {
        let to = to.into();
        let axis = self.one_axis(dim, &to.clone().into())?;
        even(self.coords(), dim, "resample")?;
        let coord = numbers(self.coords().coord(dim)?, dim)?;
        let length = self.shape()[axis];
        let (period, made) = match options.samples {
            true => (None, count(&to)?),
            false => {
                let period = period(coord, dim, &to)?;
                let step = coord.step.expect("evenly spaced labels have a step");
                let made = Num::PyInt(length as i128) * (step / period)?;
                (Some(period), made?)
            }
        };
        let num = rounded(made)?;
        let lanes = self.data().shape().iter().product::<usize>() / length.max(1);
        fits(num, lanes)?;
        let even = spread(coord, length, num)?;
        let mut coords = replaced(self.coords(), dim, even.clone())?;
        let mut then = None;
        if let Some(period) = period
            && !is_close(made, Num::PyInt(num as i128))
        {
            let (first, last) = (even.min()?, even.max()?);
            let positions = match coord.is_time() {
                true => {
                    let ticks = |t: Num| Num::i64(t.ns_ticks().unwrap_or(0));
                    let [first, last, period] = [first, last, period].map(ticks);
                    let ns = intervals::between(first, last, period, true)?;
                    let ns = ns
                        .iter()
                        .map(|t| t.int_value().unwrap_or(0) as i64)
                        .collect();
                    Column::times(ns, time_of(coord))
                }
                false => {
                    let made = intervals::between(first, last, period, false)?;
                    Column::f64s(made.iter().map(|x| x.as_f64()).collect())
                }
            };
            let (at, linear) = placed(&coords, dim, axis, &positions)?;
            (coords, then) = (at, Some(linear));
        }
        let (dense, float) = self.data().floats()?;
        let out = by_float!(float, T => {
            let x = lanes::view::<T>(&dense).expect(PLACED);
            spectral::resampled_any(&x, axis, num, then.as_ref())
        });
        let data = Data::made(out, float)?;
        let call = Call::new("resample", "1.1")
            .given(dim, to.into())
            .option("interp_kind", "linear".into(), "linear".into())
            .option("samples", Arg::Bool(options.samples), Arg::Bool(false));
        self.processed(self.attrs(), coords, data, &call)
    }
}

/// The samples asked for.
fn count(to: &Amount) -> Result<Num> {
    match to.parts() {
        (number, None) => Ok(number.into()),
        _ => {
            let message = format!("A number of samples has no units; got {}.", to.shown());
            Err(refused(Kind::Parameter, message))
        }
    }
}

/// The period asked for, a duration along times.
fn period(coord: &NumericCoord, dim: &str, to: &Amount) -> Result<Num> {
    let number = match to.parts() {
        (number, None) => number,
        (number, Some(text)) => {
            let given = Some((number, text));
            // a period is one over a frequency in one over its units
            let inverse = coord.units.as_ref().map(|units| format!("1/({units})"));
            let read =
                bounds::inverted([given, None], inverse.as_deref(), "", &mut Reads::default());
            let read = read.ok_or_else(|| Error::NeedsDascore {
                why: format!("the units of a period along {dim} are pint's to read"),
            })?;
            let [low, high] = read?;
            low.or(high).expect("a bound is given")
        }
    };
    Ok(match coord.is_time() {
        true => seconds(number.into())?,
        false => number.into(),
    })
}

/// A number of samples, rounded, refused as dascore refuses it.
fn rounded(made: Num) -> Result<usize> {
    let num = made.as_f64().round_ties_even();
    whole(num)?;
    if num == 0.0 {
        return Err(refused(Kind::ZeroDivision, "division by zero"));
    }
    if num < 0.0 {
        let bins = (num / 2.0).floor() + 1.0;
        let message = format!("invalid number of data points ({bins}) specified");
        return Err(refused(Kind::Value, message));
    }
    Ok(num as usize)
}

/// Refuse more samples than there is memory for.
fn fits(num: usize, lanes: usize) -> Result<()> {
    let total = num.checked_mul(lanes.max(1));
    let room = total.map(|n| Vec::<f64>::new().try_reserve_exact(n));
    match room {
        Some(Ok(())) => Ok(()),
        _ => {
            let message = format!("{num} samples along a dimension do not fit in memory.");
            Err(refused(Kind::Memory, message))
        }
    }
}

/// `num` labels from the coordinate's first, over the span of its `length`.
fn spread(coord: &NumericCoord, length: usize, num: usize) -> Result<Arc<NumericCoord>> {
    if length < 2 {
        let message = format!("index {length} is out of bounds for axis 0 with size {length}");
        return Err(refused(Kind::Index, message));
    }
    let labels = coord.labels()?;
    let (first, second) = (labels.get(0), labels.get(1));
    let step = ((second - first)? * Num::PyFloat(length as f64 / num as f64))?;
    let label = |k: usize| Ok((first + (step * Num::i64(k as i64))?)?);
    let labels = (0..num).map(label).collect::<Result<Vec<Num>>>()?;
    let labels = Column::from_nums(&labels[0].dtype(), labels.iter().copied());
    let labels = labels.expect("labels of one dtype");
    let store = Arc::new(Store::from_column(&labels, vec![num]));
    Ok(from_data(
        store,
        None,
        Snap::Exact,
        None,
        None,
        MAX_INDEX_RUNS,
    )?)
}

/// Nanoseconds since the epoch, or of a duration, as the coordinate's are.
fn time_of(coord: &NumericCoord) -> TimeTy {
    let delta = matches!(coord.num_dtype(), DType::Time(ty) if ty.delta);
    TimeTy::ns(delta)
}

/// The coordinates with `dim` replaced, and what rides it left out.
fn replaced(coords: &CoordManager, dim: &str, with: Arc<NumericCoord>) -> Result<CoordManager> {
    let kept = drop_associated(&Arc::new(coords.clone()), dim, None)?;
    let change = Update {
        adds: vec![nested(dim, vec![dim.into()], Coord::Numeric(with))],
        grid: vec![dim.into()],
        ..Update::default()
    };
    let out = update(&kept, change, MAX_INDEX_RUNS)?;
    Ok(Arc::unwrap_or_clone(out))
}
