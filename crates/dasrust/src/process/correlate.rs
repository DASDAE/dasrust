//! `Patch.correlate` of the traces of a patch with some of its own.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::build::{Range, Step, grid_coord, labelled, range_coord};
use dasrust_core::coords::change::change_length;
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query::{Next, next_index, promoted_dtype};
use dasrust_core::coords::run::Run;
use dasrust_core::coords::select::{Bound, compatible, seconds};
use dasrust_core::error::Kind;
use dasrust_core::kernels::lags::Lags;
use dasrust_core::kernels::lanes;
use dasrust_core::kernels::spectral::fast_length;
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::build::Input;
use dasrust_core::manager::reshape::nested;
use dasrust_core::units::{self, registry::Reads};
use dasrust_core::values::text::{py_list, py_repr};
use dasrust_core::values::{Column, DType, FloatTy, Frac, Num};
use ndarray::{ArrayD, IxDyn};

use super::along::{converted, percent, whole};
use super::amount::Amount;
use super::built::{built, put};
use super::call::{Arg, Call};
use super::interpolate::{column, numbers};
use super::rate::even;
use super::spectrum::steps;
use super::units::{pints, with_units};
use super::{PLACED, by_float, refused};
use crate::attrs::{Attrs, Value};
use crate::coords::{Labels, MAX_INDEX_RUNS};
use crate::data::Data;
use crate::error::{Error, Result};
use crate::patch::Patch;

/// The traces `Patch::correlate` correlates all others with, by their
/// labels along the source dimension or by their positions.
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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Correlate {
    samples: bool,
    lag_dim: Option<String>,
    normalize: bool,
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
}

impl Patch {
    /// The correlation of every trace with each of the sources, traces of
    /// this patch chosen along `dim` (`Patch.correlate`): the other
    /// dimension becomes `lag_{it}`, zero lag in the middle, and the
    /// sources a new last one, `source_{dim}`. A positive lag is a later
    /// arrival than at the source. What rode the dimension correlated along
    /// is left out.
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
        let given = match &sources {
            Sources::All => Arg::Null,
            Sources::One(amount) => amount.clone().into(),
            Sources::Each(labels) => Arg::Labels(column(labels)?),
        };
        if held.dims.len() < 2 {
            return Err(refused(Kind::Parameter, "must be at least a 2D patch."));
        }
        let source_axis = self.one_axis(dim, &given)?;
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
        even(held, lag, "pad")?;
        let axis = held.axis(lag)?;
        let samples = held.coord(lag)?.length()?;
        let length = fast_length((2 * samples).saturating_sub(1));
        let (index, labels) = chosen(held, dim, &sources, options.samples)?;
        let coords = lagged(held, dim, lag, length, labels)?;
        let attrs = self.lagged_attrs(lag, options.normalize)?;
        let op = Lags {
            axis,
            source_axis,
            pad: (0, length - samples),
            length,
            sources: index,
            normalize: options.normalize,
            step: steps(held, std::slice::from_ref(lag))?[0].as_f64(),
            scale: 1.0,
        };
        let (dense, float) = self.data().floats()?;
        let out = by_float!(float, T => {
            let x = lanes::view::<T>(&dense).expect(PLACED);
            let shape = op.shape(x.shape());
            lanes::dense_of::<T>(match shape.contains(&0) {
                true => ArrayD::default(IxDyn(&shape)),
                false => op.correlated_any(&x).expect("sources among the traces"),
            })
        });
        let data = Data::made(out, float)?;
        let lag_dim = options.lag_dim.as_deref().map_or(Arg::Null, Arg::from);
        let call = Call::new("correlate", "1.3")
            .given(dim, given)
            .option("samples", Arg::Bool(options.samples), Arg::Bool(false))
            .option("lag_dim", lag_dim, Arg::Null)
            .option("normalize", Arg::Bool(options.normalize), Arg::Bool(false));
        self.processed(&attrs, coords, data, &call)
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
        let frequency = units::frequency(along, &mut Reads::default());
        let frequency = frequency.ok_or_else(|| pints(along))?;
        let product = match normalize {
            true => with_units(&attrs, true, &[held, &frequency, &frequency])?,
            false => with_units(&attrs, false, &[held, along, along])?,
        };
        with_units(&with_units(&product, false, &[&frequency])?, true, &[along])
    }
}

/// The positions of the sources along their dimension, and the coordinate
/// of them.
fn chosen(
    coords: &CoordManager,
    dim: &str,
    sources: &Sources,
    counted: bool,
) -> Result<(Vec<usize>, Coord)> {
    let coord = numbers(coords.coord(dim)?, dim)?;
    // labels in no order are refused before the sources are read
    next_index(coord, Next::Samples(vec![]), false, false)?;
    // every source is one by its label, which dascore reads as a position
    let counted = counted && !matches!(sources, Sources::All);
    let given = match sources {
        Sources::All => coord.labels()?.clone(),
        Sources::One(amount) => {
            let number = match percent(amount) {
                // a position, whatever its units
                _ if counted => amount.parts().0.into(),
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
        Sources::Each(labels) => column(labels)?,
    };
    let (query, labels, units) = match counted {
        true => {
            let (first, last) = (i64::MIN as i128, i64::MAX as i128);
            let at = given
                .nums()
                .map(|at| Ok(whole(at.as_f64())?.clamp(first, last) as i64));
            let units = match sources {
                Sources::One(amount) => amount.parts().1.map(Into::into),
                _ => None,
            };
            (Next::Samples(at.collect::<Result<_>>()?), given, units)
        }
        false => {
            let mut values = vec![];
            for value in given.nums() {
                let value = timed(coord, value)?;
                values.push(compatible(coord, Bound::Value(value), false)?.unwrap_or(value));
            }
            let dtype = match values.is_empty() {
                true => given.dtype(),
                false => promoted_dtype(&values),
            };
            let labels = Column::from_nums(&dtype, values.iter().copied());
            let labels = labels.expect("labels of one dtype");
            (Next::Values(values), labels, coord.units.clone())
        }
    };
    let index = match labels.is_empty() {
        true => vec![],
        false => next_index(coord, query, false, false)?,
    };
    let labels = labelled(&labels, units, MAX_INDEX_RUNS)?;
    Ok((index.into_iter().map(|at| at as usize).collect(), labels))
}

/// A source along times given as a plain number: seconds, of an instant
/// since 1970 (`get_compatible_values`).
fn timed(coord: &NumericCoord, value: Num) -> Result<Num> {
    Ok(match coord.num_dtype() {
        DType::Time(held) if !value.is_time() => {
            let ns = seconds(value)?.ns_ticks().expect("a time in nanoseconds");
            Num::ns(ns, held.delta)
        }
        _ => value,
    })
}

/// The coordinates of the lags along `lag`, as many as the padded traces
/// have samples, and of the sources along `dim`.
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
    let source = format!("source_{dim}");
    put(&mut inputs, nested(&source, vec![source.clone()], sources));
    let name = format!("lag_{lag}");
    let lags = lags(numbers(coords.coord(lag)?, lag)?, length)?;
    let lags = nested(&name, vec![name.clone()], Coord::Numeric(lags));
    put(&mut inputs, lags);
    let mut dims = coords.dims.clone();
    dims[coords.axis(lag)?] = name;
    dims.push(source);
    built(&inputs, dims)
}

/// `length` lags a step of the coordinate apart, zero at the middle one
/// (`CorrelateShift`): along times whose step is no whole number of ticks,
/// on the grid of that step.
fn lags(coord: &NumericCoord, length: usize) -> Result<Arc<NumericCoord>> {
    let step = coord.step.expect("the step of an even dimension");
    if let Some(Run::Exact(grid)) = coord.grid()
        && coord.is_time()
        && step.ns_ticks().map(|ns| Frac::int(ns.into())) != Some(grid.step_ticks())
        && let Some(first) = grid.num.checked_mul(-((length / 2) as i128))
        && let Ok(origin) = i64::try_from(first.div_euclid(grid.den))
    {
        let range = Range {
            start: Some(Num::ns(origin, true)),
            shape: Some(vec![length]),
            terms: Some((grid.num, grid.den, first.rem_euclid(grid.den))),
            ..Range::default()
        };
        return Ok(Arc::new(grid_coord(range, coord.units.clone(), None)?));
    }
    let half = Num::Float((length / 2) as f64, FloatTy::F64);
    let range = Range::new(
        Some((-half * step)?),
        Some((half * step)?),
        Some(Step::Num(step)),
        None,
    );
    let made = Arc::new(range_coord(&range, coord.units.clone(), None)?);
    Ok(change_length(&made, length as i128)?)
}
