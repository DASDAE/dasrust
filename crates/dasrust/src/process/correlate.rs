//! `Patch.correlate` of the traces of a patch with some of its own.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::build::{Step, labelled};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query::{Next, next_index, next_samples, promoted_dtype};
use dasrust_core::coords::select::{Bound, compatible, seconds};
use dasrust_core::error::{Arg as CoreArg, Kind};
use dasrust_core::kernels::lags::Lags;
use dasrust_core::kernels::lanes;
use dasrust_core::kernels::spectral::{fast_length, transform_length};
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::build::Input;
use dasrust_core::manager::reshape::nested;
use dasrust_core::units::{self};
use dasrust_core::values::text::{py_list, py_repr};
use dasrust_core::values::{Column, DType, FloatTy, Num};
use ndarray::{ArrayD, IxDyn};

use super::along::{converted, percent};
use super::amount::Amount;
use super::built::{built, put};
use super::call::{Arg, Call};
use super::grown::about_zero;
use super::interpolate::numbers;
use super::rate::{even, fractional, spacing, turned};
use super::spectrum::{real_again, steps, unheld};
use super::units::{pints, with_units};
use super::{PLACED, by_float, refused, roomy, working};
use crate::attrs::{Attrs, Value};
use crate::coords::{Labels, MAX_INDEX_RUNS, column};
use crate::data::{Data, dtype_of};
use crate::error::{Error, Result};
use crate::patch::Patch;

/// The traces `Patch::correlate` correlates all others with, by their
/// labels along the source dimension, or by their positions where
/// `Correlate::samples` is set, as it has to be along text (`seed_id`) for
/// any but all of them.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Sources {
    /// Every trace.
    All,
    One(Amount),
    Each(Labels),
}

impl<A: Into<Amount>> From<A> for Sources {
    fn from(source: A) -> Sources {
        Sources::One(source.into())
    }
}

impl From<Labels> for Sources {
    fn from(sources: Labels) -> Sources {
        Sources::Each(sources)
    }
}

/// The options of `Patch::correlate`, dascore's defaults by `Default`. Its
/// `other`, a second patch to correlate with, is not offered.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Correlate {
    samples: bool,
    lag_dim: Option<String>,
    normalize: bool,
    max_lag: Option<Amount>,
}

impl Correlate {
    /// Whether the sources are positions along their dimension, not labels
    /// of it.
    pub fn samples(mut self, samples: bool) -> Correlate {
        self.samples = samples;
        self
    }

    /// The dimension to correlate along, which a patch of more than two
    /// has to be told: each of the others is correlated apart.
    pub fn lag_dim(mut self, dim: &str) -> Correlate {
        self.lag_dim = Some(dim.into());
        self
    }

    /// Whether each lag is divided by the root of the product of the two
    /// traces' energies, so that none is past one.
    pub fn normalize(mut self, normalize: bool) -> Correlate {
        self.normalize = normalize;
        self
    }

    /// The largest lag, on either side of zero, that is computed and kept:
    /// in seconds along times, else in the units of the dimension. dascore
    /// keeps every lag. The transforms are shorter by the lags left out, so
    /// those kept differ from the same lags among all by rounding, which goes
    /// with the energies of the two traces.
    pub fn max_lag(mut self, lag: impl Into<Amount>) -> Correlate {
        self.max_lag = Some(lag.into());
        self
    }
}

impl Patch {
    /// The correlation of every trace with each of the sources, traces of
    /// this patch chosen along `dim` (`Patch.correlate`): the other
    /// dimension becomes `lag_{it}`, zero lag in the middle, and the
    /// sources a new last one, `source_{dim}`. A positive lag is a later
    /// arrival than at the source. What rode the dimension correlated along
    /// is left out.
    ///
    /// A value is, but for `normalize`, the sum of the products of the samples
    /// that the two traces share at that lag: float32 of float32 samples, else float64.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Patch, Ratio, exact_time, manager};
    /// use dasrust::Correlate;
    /// # let time = exact_time(0, Ratio::from_integer(500_000_000), 4)?;
    /// # let shot = exact_time(0, Ratio::from_integer(1), 2)?;
    /// # let coords = manager(&["shot", "time"], vec![("shot", None, shot), ("time", None, time)])?;
    /// # let data = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    /// # let patch = Patch::new(Data::from_vec(data, vec![2, 4])?, coords, Attrs::new())?;
    ///
    /// let first = Correlate::default().samples(true);
    /// let lags = patch.correlate("shot", 0, &first)?;
    /// # assert_eq!(lags.dims(), ["shot", "lag_time", "source_shot"]);
    /// # assert_eq!(lags.shape(), [2, 7, 1]);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn correlate(
        &self,
        dim: &str,
        sources: impl Into<Sources>,
        options: &Correlate,
    ) -> Result<Patch> {
        let (sources, held) = (sources.into(), self.coords());
        let stated = stated(&sources).map_err(|e| match held.coord(dim) {
            Ok(Coord::Text(_)) => unnumbered(dim),
            _ => e,
        })?;
        let given = match (&sources, &stated) {
            (Sources::One(amount), _) => amount.clone().into(),
            (_, Some((labels, _))) => Arg::Labels(labels.clone()),
            (_, None) => Arg::Null,
        };
        if held.dims.len() < 2 {
            let message = "correlate takes a patch of two dimensions or more.";
            return Err(refused(Kind::Parameter, message));
        }
        let source_axis = self.one_axis(dim)?;
        let others: Vec<&String> = held.dims.iter().filter(|held| *held != dim).collect();
        let lag = match &options.lag_dim {
            None if others.len() == 1 => others[0],
            Some(lag) if others.contains(&lag) => lag,
            asked => {
                let asked = asked.as_ref().map_or("None".into(), |lag| py_repr(lag));
                let message = format!("lag_dim must be one of {}, not {asked}.", py_list(&others));
                return Err(refused(Kind::Parameter, message));
            }
        };
        if lag.starts_with("ft_") {
            return Err(Error::NeedsDascore {
                why: "a spectrum is correlated with its own sources by dascore alone".into(),
            });
        }
        even(held, lag, "correlate")?;
        let axis = held.axis(lag)?;
        let samples = held.coord(lag)?.length()?;
        let length = fast_length((2 * samples).saturating_sub(1));
        let step = steps(held, std::slice::from_ref(lag))?[0].as_f64();
        let most = match &options.max_lag {
            Some(most) => {
                let given = converted(numbers(held.coord(lag)?, lag)?, lag, most)?.float();
                Some(whole_steps(given, step).ok_or_else(|| {
                    let message = format!("max_lag must be zero or more, not {}.", most.shown());
                    refused(Kind::Parameter, message)
                })?)
            }
            None => None,
        };
        let (index, labels) = chosen(held, dim, &sources, stated, options.samples)?;
        let kept = most.map_or(length, |most| length.min(2 * most + 1));
        let coords = lagged(held, dim, lag, kept, labels)?;
        let attrs = real_again(self.lagged_attrs(lag, options.normalize)?, self);
        let op = Lags {
            axis,
            source_axis,
            pad: (0, length - samples),
            length,
            most,
            sources: index,
            normalize: options.normalize,
            step,
            scale: 1.0,
        };
        let made = dtype_of(self.data().float()?);
        let traces = self.shape().iter().product::<usize>() / samples.max(1);
        // the spectra, at the length the kernel transforms at
        let reach = samples.saturating_sub(1);
        let reach = most.map_or(reach, |most| most.min(reach));
        let size = transform_length(samples + reach);
        let spectra = traces * (size + 2);
        roomy(
            &op.shape(self.shape()),
            1,
            spectra + working(traces, samples, size),
        )?;
        let lag_dim = options.lag_dim.as_deref().map_or(Arg::Null, Arg::from);
        let max_lag = Arg::from(options.max_lag.as_ref());
        let call = Call::new("correlate", "1.6")
            .given(dim, given)
            .option("samples", options.samples, false)
            .option("lag_dim", lag_dim, Arg::Null)
            .option("normalize", options.normalize, false)
            .option("max_lag", max_lag, Arg::Null);
        self.processed(&attrs, coords, &call, made, move |data| {
            let (dense, float) = data.floats()?;
            let out = by_float!(float, T => {
                let x = lanes::view::<T>(&dense).expect(PLACED);
                let shape = op.shape(x.shape());
                lanes::dense_of::<T>(match shape.contains(&0) {
                    true => ArrayD::default(IxDyn(&shape)),
                    false => op.correlated_any(&x).expect("sources among the traces"),
                })
            });
            Data::made(out, float)
        })
    }

    /// The attrs of a correlation: the units of the product of two spectra,
    /// or of none where they are divided out, transformed back and over the
    /// step's, as dascore's steps leave them.
    fn lagged_attrs(&self, lag: &str, normalize: bool) -> Result<Attrs> {
        let attrs = self.attrs().restated("data_type", "correlation".into());
        let Some(Value::Str(held)) = self.attrs().get("data_units").filter(|u| **u != "".into())
        else {
            return Ok(attrs);
        };
        let Some(along) = self.coords().coord(lag)?.units() else {
            let others: &[&str] = &[held];
            return with_units(&attrs, normalize, others);
        };
        let frequency = units::frequency(along);
        let frequency = frequency.ok_or_else(|| pints(along))?;
        let product = match normalize {
            true => with_units(&attrs, true, &[held, &frequency, &frequency])?,
            false => with_units(&attrs, false, &[held, along, along])?,
        };
        with_units(&with_units(&product, false, &[&frequency])?, true, &[along])
    }
}

/// The numbers given for sources, with their units; None where every trace
/// is one.
type Stated = Option<(Column, Option<Arc<str>>)>;

/// The positions of the sources along their dimension, and the coordinate
/// of them.
fn chosen(
    coords: &CoordManager,
    dim: &str,
    sources: &Sources,
    stated: Stated,
    counted: bool,
) -> Result<(Vec<usize>, Coord)> {
    let coord = coords.coord(dim)?;
    let Some((given, units)) = stated else {
        let n = coord.length()?;
        let labels = match (counted, coord) {
            (true, _) => (Column::i64s((0..n as i64).collect()), None),
            (false, Coord::Text(_)) => return Ok(((0..n).collect(), coord.clone())),
            (false, _) => {
                let coord = numbers(coord, dim)?;
                let values = alike(coord, coord.labels()?)?;
                let labels = Column::from_nums(&promoted_dtype(&values), values);
                (labels.expect("labels of one dtype"), coord.units.clone())
            }
        };
        let labels = labelled(&labels.0, labels.1, MAX_INDEX_RUNS)?;
        return Ok(((0..n).collect(), labels));
    };
    let falls = coord.reverse_sorted()?;
    if !falls && !coord.sorted()? {
        let message = format!(
            "correlate finds its sources along sorted labels, and those of {dim} are not. Put \
             the samples in order first."
        );
        return Err(refused(Kind::Coord, message));
    }
    let (index, labels, units) = match counted {
        true => {
            // as numpy casts it, what is no integer out of any bounds
            let cast = |at: f64| if at.is_nan() { i64::MIN } else { at as i64 };
            let at: Vec<i64> = given.nums().map(|at| cast(at.as_f64())).collect();
            let n = coord.length()? as i64;
            let index = next_samples(true, n, at.clone(), false).map_err(|e| {
                let mut each = at.iter().zip(given.nums());
                match each.find(|(at, _)| !(-n..n).contains(at)) {
                    Some((_, asked)) => sourceless(dim, asked, format!("has {n} samples")),
                    None => e.into(),
                }
            })?;
            (index, given, units)
        }
        false => {
            let coord = coord.numeric().ok_or_else(|| unnumbered(dim))?;
            let (mut index, labels) = match falls {
                true => labelled_so(&*turned(coord)?, dim, sources, given)?,
                false => labelled_so(coord, dim, sources, given)?,
            };
            if falls {
                let last = coord.len()? as i64 - 1;
                index.iter_mut().for_each(|at| *at = last - *at);
            }
            (index, labels, coord.units.clone())
        }
    };
    let labels = labelled(&labels, units, MAX_INDEX_RUNS)?;
    Ok((index.into_iter().map(|at| at as usize).collect(), labels))
}

/// The refusal of sources by their labels along text.
fn unnumbered(dim: &str) -> Error {
    let message = format!(
        "The labels of {dim} are text, along which correlate takes its sources by their \
         positions: a number or `Labels::Int`, with `samples(true)`."
    );
    refused(Kind::Type, message)
}

fn stated(sources: &Sources) -> Result<Stated> {
    Ok(match sources {
        Sources::All => None,
        Sources::One(amount) => {
            let (number, units) = amount.parts();
            let number = Num::from(number);
            let given = Column::from_nums(&number.dtype(), [number]);
            Some((given.expect("a number"), units.map(Into::into)))
        }
        Sources::Each(labels) => Some((column(labels)?, None)),
    })
}

/// The positions of sources given by their labels, and those labels.
fn labelled_so(
    coord: &NumericCoord,
    dim: &str,
    sources: &Sources,
    given: Column,
) -> Result<(Vec<i64>, Column)> {
    let given = match sources {
        Sources::One(amount) => {
            let number = match percent(amount) {
                Some(percent) => {
                    // in float64, as dascore has it of an array of sources
                    let span = (coord.max()? - coord.min()?)?;
                    let share = (Num::f64(percent / 100.0) * span)?;
                    let at = compatible(coord, Bound::Value(share), true)?;
                    at.expect("a percent of the labels' span")
                }
                None => Num::from(converted(coord, dim, amount)?),
            };
            Column::from_nums(&number.dtype(), [number]).expect("a number")
        }
        _ => given,
    };
    if given.is_empty() {
        return Ok((vec![], given));
    }
    let values = alike(coord, &given)?;
    let labels = Column::from_nums(&promoted_dtype(&values), values.iter().copied());
    let (low, high) = (coord.min()?, coord.max()?);
    let index = next_index(coord, Next::Values(values.clone()), false, false);
    let index = index.map_err(|e| match e.kind {
        Kind::Type => {
            let message = format!("{dim} holds numbers, and a time finds no source in it.");
            refused(Kind::Type, message)
        }
        _ => match values.iter().find(|x| !(x.ge(low) && x.le(high))) {
            Some(asked) => {
                let ends = [low, high].map(|end| CoreArg::Num(end).text(false));
                sourceless(dim, *asked, format!("runs from {} to {}", ends[0], ends[1]))
            }
            None => e.into(),
        },
    })?;
    Ok((index, labels.expect("labels of one dtype")))
}

/// Labels of sources as those a coordinate is searched for: times in
/// nanoseconds.
fn alike(coord: &NumericCoord, given: &Column) -> Result<Vec<Num>> {
    let alike = |value| {
        let value = timed(coord, value)?;
        Ok(compatible(coord, Bound::Value(value), false)?.unwrap_or(value))
    };
    given.nums().map(alike).collect()
}

/// The refusal of a source that is not along its dimension.
fn sourceless(dim: &str, asked: Num, reach: String) -> Error {
    let asked = CoreArg::Num(asked).text(false);
    let message = format!("correlate finds no source at {asked}: {dim} {reach}.");
    refused(Kind::Value, message)
}

/// A number given along times as a time of their kind, a plain number in seconds,
/// of an instant since 1970 (`get_compatible_values`).
pub(super) fn timed(coord: &NumericCoord, value: Num) -> Result<Num> {
    let delta = |dtype: &DType| match dtype {
        DType::Time(ty) => Some(ty.delta),
        _ => None,
    };
    Ok(match delta(coord.num_dtype()) {
        Some(held) if delta(&value.dtype()) != Some(held) => {
            let time = match value.is_time() {
                true => value,
                false => seconds(value)?,
            };
            Num::ns(time.ns_ticks().expect("a time in nanoseconds"), held)
        }
        _ => value,
    })
}

/// The whole steps within a length, one a rounding short of a whole number
/// of them as that number; None of a negative length or of NaN.
fn whole_steps(length: f64, step: f64) -> Option<usize> {
    let steps = length / step.abs();
    let near = steps.round();
    let whole = (steps - near).abs() <= 1e-9 * near.max(1.0);
    let steps = if whole { near } else { steps.floor() };
    // (no more than twice of them can be counted)
    (length >= 0.0).then_some(steps.min(1e15) as usize)
}

/// The coordinates of `length` lags along `lag` and of the sources along
/// `dim`.
fn lagged(
    coords: &CoordManager,
    dim: &str,
    lag: &str,
    length: usize,
    sources: Coord,
) -> Result<CoordManager> {
    let mut inputs: Vec<Input> = (coords.entries.iter())
        .filter(|entry| !entry.dims.iter().any(|held| held == lag))
        .map(Input::of)
        .collect();
    let (source, name) = (format!("source_{dim}"), format!("lag_{lag}"));
    unheld(coords, &source, Kind::CoordData)?;
    unheld(coords, &name, Kind::CoordData)?;
    put(&mut inputs, nested(&source, vec![source.clone()], sources));
    let lags = lags(numbers(coords.coord(lag)?, lag)?, length)?;
    put(&mut inputs, nested(&name, vec![name.clone()], lags));
    let mut dims = coords.dims.clone();
    dims[coords.axis(lag)?] = name;
    dims.push(source);
    built(&inputs, dims)
}

/// `length` lags a step of the coordinate apart, zero at the middle one
/// (`CorrelateShift`): along times whose step is no whole number of ticks,
/// on the grid of that step.
fn lags(coord: &NumericCoord, length: usize) -> Result<Coord> {
    let step = match coord.step.expect("the step of an even dimension") {
        step if coord.is_time() => step,
        // the lags are in float64, as dascore's are, along whole numbers too
        step => Num::Float(spacing(coord, step)?, FloatTy::F64),
    };
    let zero = (Num::Float(0.0, FloatTy::F64) * step)?;
    let step = match fractional(coord) {
        None => Step::Num(step),
        Some(grid) => Step::Frac(grid.step_exact(coord.num_dtype())),
    };
    about_zero(zero, step, length / 2, length, coord.units.clone())
}
