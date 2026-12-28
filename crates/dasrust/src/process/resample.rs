//! `Patch.resample`.

use std::sync::Arc;

use dasrust_core::coords::build::{Range, Snap, Step, grid_coord, range_coord};
use dasrust_core::coords::exact_grid::{ExactGrid, to_tick};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::run::Run;
use dasrust_core::coords::stored::simplest_fraction;
use dasrust_core::coords::{Coord, intervals, select::seconds};
use dasrust_core::error::Kind;
use dasrust_core::kernels::interpolate::{Knots, Linear};
use dasrust_core::kernels::{lanes, spectral};
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::reshape::nested;
use dasrust_core::manager::update::{Update, cut, drop_associated, update};
use dasrust_core::units::bounds;
use dasrust_core::values::tolerance::NS_PER_S;
use dasrust_core::values::{Column, DType, Frac, Num};

use super::amount::Amount;
use super::call::Call;
use super::interpolate::{Placing, numbers, of_labels, placed};
use super::rate::{even, spacing};
use super::units::pints_along;
use super::{PLACED, by_float, fits, refused};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::{Backend, Data, dtype_of};
use crate::error::Result;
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
    /// any other; one with units is that, or a frequency or wavenumber. A
    /// period is a size: along falling labels, the new ones fall by it. The
    /// labels must be evenly spaced, and times keep the fractions of a
    /// nanosecond of their step and of the period, so that none drifts off
    /// its sample. The dimension keeps its units, and what rides it is left
    /// out. float32 samples stay float32, and integers and bools become
    /// float64. dascore's `window` and other kinds of `interp_kind` are not
    /// offered.
    ///
    /// The interpolation is linear, and takes up to 5% off a sinusoid of a
    /// tenth of the new rate, 19% off one of a fifth. Dimensions that hold a
    /// whole number of periods (an hour without its last sample, to 50 Hz)
    /// have none of it, and `decimate` is the choice for a whole factor.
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
        let axis = self.one_axis(dim)?;
        even(self.coords(), dim, "resample")?;
        let coord = numbers(self.coords().coord(dim)?, dim)?;
        let length = self.shape()[axis];
        let asked = match options.samples {
            true => Asked::Samples(count(&to)?),
            false => Asked::Period(period(coord, dim, &to)?),
        };
        let lanes = self.data().shape().iter().product::<usize>() / length.max(1);
        let sampled = match coord.is_time() {
            true => along_times(coord, length, asked, lanes)?,
            false => along_numbers((coord, dim), length, asked, lanes)?,
        };
        let Sampled { num, coord, then } = sampled;
        let mut coords = replaced(self.coords(), dim, coord)?;
        let then = match then {
            Then::Nothing => None,
            Then::Every(steps, count) => Some(Between::Every(steps, count)),
            Then::At(at) => {
                let (new, placing) = placed(&coords, dim, axis, at)?;
                if self.backend() == Backend::Lazy {
                    placing.checked()?;
                }
                coords = new;
                Some(Between::Labels(placing))
            }
        };
        let made = dtype_of(self.data().float()?);
        let call = Call::new("resample", "1.2")
            .given(dim, to)
            .option("interp_kind", "linear", "linear")
            .option("samples", options.samples, false);
        self.processed(self.attrs(), coords, &call, made, move |data| {
            let then = then.as_ref().map(|x| x.linear(axis, num)).transpose()?;
            let (dense, float) = data.floats()?;
            let out = by_float!(float, T => {
                let x = lanes::view::<T>(&dense).expect(PLACED);
                spectral::resampled_any(&x, axis, num, then.as_ref())
            });
            Data::made(out, float)
        })
    }
}

/// What a dimension is sampled to: so many samples over its span, or one
/// every so many seconds, or units of its coordinate.
enum Asked {
    Samples(Num),
    Period(Num),
}

/// A dimension sampled anew: the samples its spectrum makes, the labels of
/// those or of the ones then made of them, and where these lie.
struct Sampled {
    num: usize,
    coord: Arc<NumericCoord>,
    then: Then,
}

/// The samples interpolated between those a spectrum makes.
enum Then {
    /// None: those are the ones asked for.
    Nothing,
    /// So many, so many of the spectrum's samples apart, from the first.
    Every(f64, usize),
    /// Those at these labels, of a coordinate at the spectrum's own.
    At(Arc<NumericCoord>),
}

/// `Then`, as the samples are made.
enum Between {
    Every(f64, usize),
    Labels(Placing),
}

impl Between {
    /// The interpolation between the `num` samples a spectrum makes.
    fn linear(&self, axis: usize, num: usize) -> Result<Linear> {
        match self {
            Between::Labels(placing) => placing.linear(),
            Between::Every(steps, count) => {
                let held: Vec<i64> = (0..num as i64).collect();
                let at: Vec<f64> = (0..*count).map(|k| k as f64 * steps).collect();
                let linear = Linear::new(axis, Knots::Int(&held), &at);
                Ok(linear.expect("two or more samples, each a step from the next"))
            }
        }
    }
}

/// Times sampled anew, their step and the period exact.
fn along_times(coord: &NumericCoord, length: usize, asked: Asked, lanes: usize) -> Result<Sampled> {
    let grid = nanoseconds(coord)?;
    let step = grid.step_ticks();
    let (made, period) = match asked {
        Asked::Samples(number) => (whole(number)?, None),
        Asked::Period(number) => {
            // the new labels run the way the old ones do
            let size = number.abs();
            let number = if step.num < 0 { -size } else { size };
            let period = exact_period(number, (coord, step))?;
            let steps = period.filter(|p| p.num != 0).map_or(0.0, |period| {
                let exact = step.checked_div(period).map(Frac::to_f64);
                exact.unwrap_or(step.to_f64() / period.to_f64())
            });
            (length as f64 * steps, period)
        }
    };
    let (num, met) = nearest(made, lanes)?;
    let period = period.filter(|_| !met);
    let far = || refused(Kind::Overflow, "The new step is past the steps held.");
    let even = || step.checked_mul(Frac::new(length as i128, num as i128));
    let step = period.or_else(even).ok_or_else(far)?;
    let (count, then) = between(made, num, period.is_some());
    let coord = labelled(coord, restepped(&grid, step, count)?)?;
    Ok(Sampled { num, coord, then })
}

/// How many samples a period gives, and where they lie between the `num` a
/// spectrum makes, nearest to the `made` asked for: as many as end before its
/// last, where they lie `apart` from those.
fn between(made: f64, num: usize, apart: bool) -> (usize, Then) {
    if !apart || num == 1 {
        // the one sample lies at the first label
        return (num, Then::Nothing);
    }
    let count = if made > num as f64 { num } else { num - 1 };
    (count, Then::Every(num as f64 / made, count))
}

/// The times of a grid of nanoseconds: in the unit of `coord` where that
/// holds each of them, else in nanoseconds.
fn labelled(coord: &NumericCoord, grid: ExactGrid) -> Result<Arc<NumericCoord>> {
    let DType::Time(ty) = coord.num_dtype() else {
        unreachable!("times have a unit");
    };
    let shape = Some(vec![grid.count as usize]);
    let scale = ty.tick_scale().map(i128::from);
    let coarse = scale.filter(|unit| {
        grid.den == 1
            && [grid.num, grid.origin]
                .iter()
                .all(|ticks| ticks % unit == 0)
    });
    if let Some(unit) = coarse {
        let start = Num::Time((grid.origin / unit) as i64, *ty);
        let step = Num::Time((grid.num / unit) as i64, ty.with_delta(true));
        let range = Range::new(Some(start), None, Some(Step::Num(step)), shape);
        return Ok(Arc::new(range_coord(&range, None, None)?));
    }
    let range = Range {
        start: Some(Num::ns(grid.origin as i64, ty.delta)),
        shape,
        terms: Some((grid.num, grid.den, grid.phase)),
        ..Range::default()
    };
    Ok(Arc::new(grid_coord(range, None, None)?))
}

/// The grid of evenly spaced times, in nanoseconds whatever their unit.
fn nanoseconds(coord: &NumericCoord) -> Result<ExactGrid> {
    if let Some(Run::Exact(grid)) = coord.grid() {
        return Ok(*grid);
    }
    // whole steps of a coarser unit
    let labels = coord.labels()?;
    let step = coord.step.expect("evenly spaced labels have a step");
    let (first, step) = (to_tick(labels.get(0))?, to_tick(step)?);
    Ok(ExactGrid::new(first, step, 1, labels.len() as i64, 0, 0)?)
}

/// `count` labels of a grid's first, `step` nanoseconds apart.
fn restepped(grid: &ExactGrid, step: Frac, count: usize) -> Result<ExactGrid> {
    // a grid counts its labels in fractions of 1/den in an int64
    let most = (1 << 62) / count.max(1) as i128;
    let step = step.limit_denominator(most).unwrap_or(step);
    let phase = grid.phase * step.den / grid.den;
    Ok(ExactGrid::new(
        grid.origin,
        step.num,
        step.den,
        count as i64,
        0,
        phase,
    )?)
}

/// A period in seconds as the fraction of nanoseconds it stands for, refused
/// as dascore refuses it: the exact `step` of the coordinate where it is the
/// one that shows. None where it is not finite.
fn exact_period(period: Num, (coord, step): (&NumericCoord, Frac)) -> Result<Option<Frac>> {
    let rounded = seconds(period)?;
    if rounded.is_null() {
        return Ok(None);
    }
    let whole = Frac::int(to_tick(rounded)?);
    let shown = coord.step.map(to_tick).transpose()?;
    if shown.map(Frac::int) == Some(whole) {
        return Ok(Some(step));
    }
    if period.as_f64() == whole.to_f64() / 1e9 {
        return Ok(Some(whole));
    }
    let exact = simplest_fraction(period.as_f64());
    let exact = exact.and_then(|seconds| seconds.checked_mul(Frac::int(NS_PER_S)));
    // a time counts no less than a nanosecond
    Ok(Some(
        exact.filter(|ns| ns.abs() >= Frac::int(1)).unwrap_or(whole),
    ))
}

/// Numbers sampled anew, reckoned as dascore reckons them.
fn along_numbers(
    (coord, dim): (&NumericCoord, &str),
    length: usize,
    asked: Asked,
    lanes: usize,
) -> Result<Sampled> {
    let step = coord.step.expect("evenly spaced labels have a step");
    let (made, period) = match asked {
        Asked::Samples(number) => (whole(number)?, None),
        Asked::Period(period) if period.as_f64() == 0.0 => (0.0, None),
        Asked::Period(period) => {
            let size = period.abs();
            let period = if step.lt(step.zero()) { -size } else { size };
            let step = match coord.grid() {
                Some(Run::Exact(_)) => Num::f64(spacing(coord, step)?),
                _ => step,
            };
            let made = Num::PyInt(length as i128) * (step / period)?;
            (made?.as_f64(), Some(period))
        }
    };
    let (num, met) = nearest(made, lanes)?;
    let labels = coord.labels()?;
    if let Some(Run::Exact(grid)) = coord.grid() {
        // whole numbers, their step exact
        let period = period.filter(|_| !met).map(|period| period.as_f64());
        let even = || Frac::new(length as i128 * grid.num, num as i128 * grid.den).to_f64();
        let (count, then) = between(made, num, period.is_some());
        let (start, step) = (labels.get(0).as_f64(), period.unwrap_or_else(even));
        let step = Step::Num(Num::f64(step));
        let range = Range::new(Some(Num::f64(start)), None, Some(step), Some(vec![count]));
        let coord = Arc::new(range_coord(&range, coord.units.clone(), None)?);
        return Ok(Sampled { num, coord, then });
    }
    if length < 2 {
        let message =
            format!("resample needs two or more samples along {dim}, which has {length}.");
        return Err(refused(Kind::Index, message));
    }
    let (first, second) = (labels.get(0), labels.get(1));
    let step = ((second - first)? * Num::PyFloat(length as f64 / num as f64))?;
    let label = |k: usize| first.as_f64() + step.as_f64() * k as f64;
    let made = |labels: Vec<f64>, snap| of_labels(Column::f64s(labels), snap, coord.units.clone());
    let then = match period.filter(|_| !met && num > 1) {
        None => Then::Nothing,
        Some(period) => {
            let ends = [0, num - 1].map(|k| Num::f64(label(k)));
            let at = intervals::between(ends[0], ends[1], period)?;
            let at = at.iter().map(|x| x.as_f64()).collect();
            Then::At(made(at, Snap::Released)?)
        }
    };
    let coord = made((0..num).map(label).collect(), Snap::Exact)?;
    Ok(Sampled { num, coord, then })
}

/// A number of samples as it is rounded, refused where it is not finite.
fn whole(number: Num) -> Result<f64> {
    cut(number.as_f64().round_ties_even())?;
    Ok(number.as_f64())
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

/// The period asked for, in seconds along times.
fn period(coord: &NumericCoord, dim: &str, to: &Amount) -> Result<Num> {
    let number = match to.parts() {
        (number, None) => number,
        (number, Some(text)) => {
            let given = Some((number, text));
            // a period is one over a frequency in one over its units
            let inverse = coord.units.as_ref().map(|units| format!("1/({units})"));
            let read = bounds::inverted([given, None], inverse.as_deref(), dim);
            let [low, high] = read.ok_or_else(|| pints_along("a period", dim))??;
            low.or(high).expect("a bound is given")
        }
    };
    Ok(number.into())
}

/// The whole number of samples nearest to what a period makes, refused where
/// it is no number of them and where `lanes` of them do not fit in memory; and
/// whether the two are one, to a small part of a sample however long the
/// record is.
fn nearest(made: f64, lanes: usize) -> Result<(usize, bool)> {
    let num = made.round_ties_even();
    if num < 1.0 {
        let message = "resample would leave no sample. Ask for one or more, or for a period \
            above 0 and shorter than twice the record.";
        return Err(refused(Kind::Parameter, message));
    }
    cut(num)?;
    let met = (made - num).abs() <= 1e-6;
    let num = num as usize;
    // the samples of the transform and of the interpolation, whose labels
    // and weights are fewer than twelve numbers each
    let numbers = lanes.saturating_mul(2).saturating_add(12);
    let what = format!("{num} samples along a dimension");
    fits(num.checked_mul(numbers), &what)?;
    Ok((num, met))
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
