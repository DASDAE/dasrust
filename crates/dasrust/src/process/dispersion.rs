//! `Patch.dispersion_phase_shift`: which frequencies an image holds, where
//! its traces lie, and its coordinates and attrs.

use std::f64::consts::TAU;
use std::ops::Range;

use dasrust_core::coords::build::labelled;
use dasrust_core::error::Kind;
use dasrust_core::kernels::lanes;
use dasrust_core::kernels::phase_shift as kernel;
use dasrust_core::manager::build::Input;
use dasrust_core::manager::reshape::nested;
use dasrust_core::manager::{CoordManager, Entry};
use dasrust_core::units::{self, bounds, num::Num as Number};
use dasrust_core::values::text::py_list;
use dasrust_core::values::{Column, DType};

use super::amount::Amount;
use super::built::{built, put};
use super::call::{Arg, Call};
use super::interpolate::numbers;
use super::rate::even;
use super::spectrum::{known, steps};
use super::units::pints_along;
use super::{PLACED, by_float, fits, refused, roomy};
use crate::attrs::Attrs;
use crate::coords::{Labels, MAX_INDEX_RUNS, column};
use crate::data::{Data, dtype_of};
use crate::error::Result;
use crate::patch::Patch;

pub use dasrust_core::kernels::phase_shift::Direction;

/// The options of `Patch::dispersion_phase_shift`, dascore's defaults by
/// `Default`, and a direction, which dascore has not.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PhaseShift {
    approx_resolution: Option<Amount>,
    approx_freq: Option<(Amount, Amount)>,
    time_dim: Option<String>,
    distance_dim: String,
    source_distance: Option<Amount>,
    normalize: bool,
    direction: Direction,
}

impl Default for PhaseShift {
    fn default() -> PhaseShift {
        PhaseShift {
            approx_resolution: None,
            approx_freq: None,
            time_dim: None,
            distance_dim: "distance".into(),
            source_distance: None,
            normalize: true,
            direction: Direction::Increasing,
        }
    }
}

impl PhaseShift {
    /// About how far apart the frequencies lie, in Hz; by default one over
    /// the length of the traces.
    pub fn approx_resolution(mut self, hertz: impl Into<Amount>) -> PhaseShift {
        self.approx_resolution = Some(hertz.into());
        self
    }

    /// The frequencies to image, in Hz: from the first about `low` up to
    /// the last below `high`. All below half the rate of the samples by
    /// default.
    pub fn approx_freq(mut self, low: impl Into<Amount>, high: impl Into<Amount>) -> PhaseShift {
        self.approx_freq = Some((low.into(), high.into()));
        self
    }

    /// The dimension of times; by default `time`, or `lag_time` where there
    /// is none.
    pub fn time_dim(mut self, dim: &str) -> PhaseShift {
        self.time_dim = Some(dim.into());
        self
    }

    /// The dimension along the line, `distance` by default.
    pub fn distance_dim(mut self, dim: &str) -> PhaseShift {
        self.distance_dim = dim.into();
        self
    }

    /// Where on the line the source lies: the distances from it then count,
    /// for traces on both sides of it.
    pub fn source_distance(mut self, distance: impl Into<Amount>) -> PhaseShift {
        self.source_distance = Some(distance.into());
        self
    }

    /// Whether each spectrum is divided by its size (dascore's "phase"), as
    /// it is by default, or stacked as it is.
    pub fn normalize(mut self, normalize: bool) -> PhaseShift {
        self.normalize = normalize;
        self
    }

    /// Which way the waves travel: towards larger distances by default.
    pub fn direction(mut self, direction: Direction) -> PhaseShift {
        self.direction = direction;
        self
    }
}

impl Patch {
    /// The images of the dispersion of the waves along a line
    /// (`Patch.dispersion_phase_shift`; Park, Miller and Xia 1998): how well
    /// the traces agree, one where they all do, once each is shifted by the
    /// time a wave of each phase velocity (m/s, increasing) takes to its
    /// place, at each frequency. The dimensions `velocity` and `frequency`
    /// come last, after those of the patch other than the time and the
    /// distance, each of whose lines has an image of its own. The attrs
    /// `line_length` and `line_spacing`, the median step from place to
    /// place, both in metres, tell which wavelengths the line can hold, and
    /// `coherence` whether the values are how well the traces agree
    /// (`PhaseShift::normalize`).
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager, range};
    /// use dasrust::{Labels, Patch, PhaseShift};
    /// # let time = exact_time(0, Ratio::from_integer(10_000_000), 100)?;
    /// # let distance = range(0.0, 1.0, 24, Some("m"))?;
    /// # let coords = manager(&["distance", "time"], vec![("distance", None, distance), ("time", None, time)])?;
    /// # let wave = |n: usize| (6.28 * 20.0 * ((n % 100) as f64 / 100.0 - (n / 100) as f64 / 200.0)).cos();
    /// # let data = Data::from_vec((0..2400).map(wave).collect(), vec![24, 100])?;
    /// # let patch = Patch::new(data, coords, Attrs::new())?;
    ///
    /// let velocities = Labels::Float(vec![100.0, 200.0, 300.0]);
    /// let options = PhaseShift::default().approx_freq(10, 30);
    /// let image = patch.dispersion_phase_shift(&velocities, &options)?;
    /// # assert_eq!(image.dims(), ["velocity", "frequency"]);
    /// # assert_eq!(image.shape(), [3, 20]);
    /// # assert!(image.view::<f64>()?[[1, 10]] > 0.99);
    /// # // (stated of a patch without a unit too)
    /// # assert_eq!(image.attrs().get("data_units"), Some(&"dimensionless".into()));
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn dispersion_phase_shift(
        &self,
        phase_velocities: &Labels,
        options: &PhaseShift,
    ) -> Result<Patch> {
        let held = self.coords();
        let (time, distance) = (self.times(options)?, options.distance_dim.as_str());
        known(&[time.into(), distance.into()], &held.dims)?;
        if time == distance {
            let message = format!("The times and the distances are one dimension, {time}.");
            return Err(refused(Kind::Parameter, message));
        }
        let others: Vec<String> = (held.dims.iter())
            .filter(|dim| *dim != time && *dim != distance)
            .cloned()
            .collect();
        let clash: Vec<&str> = (["frequency", "velocity"].into_iter())
            .filter(|made| others.iter().any(|dim| dim == made))
            .collect();
        if !clash.is_empty() {
            let message = format!(
                "dispersion_phase_shift creates {}, which the patch already has as dimensions; \
                 give them other names first.",
                py_list(&clash)
            );
            return Err(refused(Kind::Parameter, message));
        }
        let samples = held.coord(time)?.length()?;
        let step = step(held, time, samples)?;
        // a wave played backwards travels the other way
        let direction = match options.direction {
            Direction::Increasing if step < 0.0 => Direction::Decreasing,
            Direction::Decreasing if step < 0.0 => Direction::Increasing,
            direction => direction,
        };
        let (places, spacing) = places(held, distance, options.source_distance.as_ref())?;
        let labels = column(phase_velocities)?;
        let velocities = checked(&labels)?;
        let grid = Grid::of(samples, step.abs(), options)?;
        if places.is_empty() {
            let message = format!("dispersion_phase_shift needs a trace along {distance}.");
            return Err(refused(Kind::Value, message));
        }
        let coords = imaged(held, &others, &labels, grid.labels())?;
        let attrs = self.imaged_attrs(options.normalize, &places, spacing);
        let op = kernel::PhaseShift {
            axis: held.axis(time)?,
            line: held.axis(distance)?,
            places,
            velocities,
            apart: grid.rate / grid.length as f64,
            bins: grid.bins,
            length: grid.length,
            phase_only: options.normalize,
            direction,
        };
        // integers are held as float64 beside what is made of them
        let copied = match &self.data().dtype().dtype {
            DType::Float(_) => 0,
            _ => self.shape().iter().product(),
        };
        let held = op.held(self.shape()).saturating_add(copied);
        roomy(&op.shape(self.shape()), 1, held)?;
        let made = dtype_of(self.data().float()?);
        let mut call = Call::new("dispersion_phase_shift", "1.4")
            .given("phase_velocities", Arg::Labels(labels))
            .option(
                "approx_resolution",
                options.approx_resolution.as_ref(),
                None,
            )
            .option("approx_freq", options.freq_arg(), Arg::Null)
            .option("time_dim", options.time_arg(), Arg::Null)
            .option("distance_dim", distance, "distance")
            .option("source_distance", options.source_distance.as_ref(), None)
            .option("normalize", options.normal_arg(), "phase".into());
        // an image dascore makes too keeps its history and id
        match options.direction {
            Direction::Decreasing => call = call.given("direction", "decreasing"),
            Direction::Both => call = call.given("direction", "both"),
            _ => {}
        }
        self.processed(&attrs, coords, &call, made, move |data| {
            let (dense, float) = data.floats()?;
            let out = by_float!(float, T => {
                lanes::narrowed::<T>(op.of(&lanes::view::<T>(&dense).expect(PLACED)))
            });
            Data::made(out, float)
        })
    }

    /// The dimension of times.
    fn times<'a>(&self, options: &'a PhaseShift) -> Result<&'a str> {
        let known = ["time", "lag_time"].into_iter();
        let held = |name: &&str| self.dims().iter().any(|dim| dim == name);
        let named = options.time_dim.as_deref();
        named.or_else(|| known.clone().find(held)).ok_or_else(|| {
            let message = "patch is missing required coordinates: ('time' or 'lag_time')";
            refused(Kind::PatchCoordinate, message)
        })
    }

    fn imaged_attrs(&self, normalize: bool, places: &[f64], spacing: Option<f64>) -> Attrs {
        let mut attrs = (self.attrs())
            .restated("data_type", "dispersion".into())
            .noted("category", "dispersion".into())
            .noted("coherence", normalize.into());
        if normalize {
            attrs = attrs.noted("data_units", "dimensionless".into());
        }
        let (first, last) = (places.iter()).fold((f64::MAX, f64::MIN), |(first, last), place| {
            (first.min(*place), last.max(*place))
        });
        attrs = attrs.noted("line_length", (last - first).into());
        match spacing {
            Some(spacing) => attrs.noted("line_spacing", spacing.into()),
            // nor one the patch had of its own
            None => attrs.without(&["line_spacing"]),
        }
    }
}

impl PhaseShift {
    fn freq_arg(&self) -> Arg {
        let pair = |(low, high): &(Amount, Amount)| {
            Arg::Tuple(vec![low.clone().into(), high.clone().into()])
        };
        self.approx_freq.as_ref().map_or(Arg::Null, pair)
    }

    fn time_arg(&self) -> Arg {
        self.time_dim.as_deref().map_or(Arg::Null, Arg::from)
    }

    fn normal_arg(&self) -> Arg {
        match self.normalize {
            true => "phase".into(),
            false => Arg::Null,
        }
    }
}

/// The frequencies of an image: some of those of a transform of `length`
/// samples at `rate`.
struct Grid {
    rate: f64,
    length: usize,
    bins: Range<usize>,
}

impl Grid {
    /// Those a call asks for of traces of `samples`, `step` seconds apart
    /// (`_frequency_range`).
    fn of(samples: usize, step: f64, options: &PhaseShift) -> Result<Grid> {
        let parameter = |message: &str| Err(refused(Kind::Parameter, message));
        let rate = 1.0 / step;
        let resolution = options.approx_resolution.as_ref().map(hertz).transpose()?;
        if resolution.is_some_and(|apart| apart.is_nan() || apart <= 0.0) {
            return parameter("Frequency resolution has to be positive");
        }
        let (low, high) = match &options.approx_freq {
            None => (0.0, 0.5 / step),
            Some((low, high)) => {
                let (low, high) = (hertz(low)?, hertz(high)?);
                if low <= 0.0 || high <= 0.0 {
                    return parameter("Minimal and maximal frequencies have to be positive");
                }
                if low >= high {
                    return parameter(
                        "Maximal frequency needs to be larger than minimal frequency",
                    );
                }
                if low >= 0.5 / step || high >= 0.5 / step {
                    return parameter("Frequency range cannot exceed Nyquist");
                }
                (low, high)
            }
        };
        let length = resolution.map_or(samples, |apart| (rate / apart) as usize);
        let what = format!("The {length} samples of a transform");
        fits(length.checked_mul(4), &what)?;
        let mut grid = Grid {
            rate,
            length,
            bins: 0..0,
        };
        let from = |frequency: f64| {
            let reached = |bin: &usize| grid.radians(*bin) >= TAU * frequency;
            (0..length).find(reached).unwrap_or(0)
        };
        let bins = from(low)..from(high);
        if bins.is_empty() {
            return parameter(
                "No frequency lies in the range asked for. Ask for a wider approx_freq, or a \
                 smaller approx_resolution.",
            );
        }
        grid.bins = bins;
        Ok(grid)
    }

    /// The angular frequency of a bin, in dascore's order of operations, as
    /// its labels are.
    fn radians(&self, bin: usize) -> f64 {
        TAU * (bin as f64 * self.rate / self.length as f64)
    }

    fn labels(&self) -> Vec<f64> {
        let bins = self.bins.clone();
        bins.map(|bin| self.radians(bin) / TAU).collect()
    }
}

/// A frequency given as a plain number, in Hz.
fn hertz(amount: &Amount) -> Result<f64> {
    match amount.parts() {
        (number, None) => Ok(number.float()),
        _ => {
            let message = "approx_resolution and approx_freq are plain numbers, in Hz.";
            Err(refused(Kind::Type, message))
        }
    }
}

/// The step of a dimension of times, in seconds, which numbers without units
/// are.
fn step(coords: &CoordManager, time: &str, samples: usize) -> Result<f64> {
    let held = coords.coord(time)?;
    if held.numeric().is_none() {
        even(coords, time, "dispersion_phase_shift")?;
    }
    let held = numbers(held, time)?;
    if samples < 2 {
        let message = format!("dispersion_phase_shift needs two or more samples along {time}.");
        return Err(refused(Kind::Parameter, message));
    }
    even(coords, time, "dispersion_phase_shift")?;
    let units = held.units.as_deref().filter(|_| !held.is_time());
    let unit = measured(units, ("s", "second' ([time])"), ("the times", time))?;
    Ok(steps(coords, &[time.to_string()])?[0].as_f64() * unit)
}

/// The velocities as numbers, refused unless they are positive and increase.
fn checked(velocities: &Column) -> Result<Vec<f64>> {
    if !matches!(velocities.dtype(), DType::Int(_) | DType::Float(_)) {
        return Err(refused(Kind::Type, "Velocities are numbers, in m/s."));
    }
    let velocities = velocities.f64_values().into_owned();
    if velocities.is_empty() {
        return Err(refused(Kind::Value, "No velocities to image."));
    }
    if !velocities.is_sorted_by(|a, b| a < b) {
        let message = "Velocities for dispersion must be monotonically increasing";
        return Err(refused(Kind::Parameter, message));
    }
    if velocities[0].is_nan() || velocities[0] <= 0.0 {
        return Err(refused(Kind::Parameter, "Velocities must be positive."));
    }
    Ok(velocities)
}

/// How much of `to` the units of labels are, one where they have none; `shown`
/// is the end of dascore's refusal of a number of no unit.
fn measured(
    units: Option<&str>,
    (to, shown): (&str, &str),
    (what, dim): (&str, &str),
) -> Result<f64> {
    let Some(units) = units else {
        return Ok(1.0);
    };
    let unread = || pints_along(what, dim);
    let (_, read) = units::times(Number::Int(1), units).ok_or_else(unread)?;
    if read.is_empty() {
        let message = format!("Cannot convert from 'dimensionless' (dimensionless) to '{shown}");
        return Err(refused(Kind::Unit, message));
    }
    let read = bounds::converted((Number::Float(1.0), units), Some(to));
    Ok(read.ok_or_else(unread)??.float())
}

/// Where the traces lie along the line, in metres, or how far from the
/// source, and the median step along the line from each to the next.
fn places(
    coords: &CoordManager,
    dim: &str,
    source: Option<&Amount>,
) -> Result<(Vec<f64>, Option<f64>)> {
    let coord = numbers(coords.coord(dim)?, dim)?;
    let metres = |number: Number, units: Option<&str>| -> Result<f64> {
        let Some(units) = units else {
            return Ok(number.float());
        };
        let read = bounds::converted((number, units), Some("m"));
        Ok(read.ok_or_else(|| pints_along("a place", dim))??.float())
    };
    let units = coord.units.as_deref();
    let unit = measured(units, ("m", "meter' ([length])"), ("the places", dim))?;
    let source = source.map(|source| match source.parts() {
        (number, None) => metres(number, units),
        (number, stated) => metres(number, stated),
    });
    let source = source.transpose()?;
    let labels = coord.labels()?;
    let mut places: Vec<f64> = labels.f64_values().iter().map(|l| l * unit).collect();
    let spacing = spacing(&places);
    if let Some(source) = source {
        (places.iter_mut()).for_each(|place| *place = (*place - source).abs());
    }
    if !places.iter().all(|place| place.is_finite()) {
        let message = format!(
            "dispersion_phase_shift needs the place of every trace along {dim}, and some are \
             missing or not finite."
        );
        return Err(refused(Kind::Coord, message));
    }
    Ok((places, spacing))
}

/// The median step from each place to the next, of two or more that differ.
fn spacing(places: &[f64]) -> Option<f64> {
    let mut places = places.to_vec();
    places.sort_by(f64::total_cmp);
    let steps = places.windows(2).map(|pair| pair[1] - pair[0]);
    let mut steps: Vec<f64> = steps.filter(|step| *step > 0.0).collect();
    steps.sort_by(f64::total_cmp);
    let n = steps.len();
    (n > 0).then(|| (steps[(n - 1) / 2] + steps[n / 2]) / 2.0)
}

/// The coordinates of an image: what lies along the `others` alone, the
/// velocities and the frequencies.
fn imaged(
    coords: &CoordManager,
    others: &[String],
    velocities: &Column,
    frequencies: Vec<f64>,
) -> Result<CoordManager> {
    let stays = |entry: &&Entry| {
        !entry.dims.is_empty() && entry.dims.iter().all(|dim| others.contains(dim))
    };
    let kept = coords.entries.iter().filter(stays);
    let mut inputs: Vec<Input> = kept.map(Input::of).collect();
    let mut dims = others.to_vec();
    let made = [
        ("velocity", velocities, "m / s"),
        ("frequency", &Column::f64s(frequencies), "Hz"),
    ];
    for (name, labels, units) in made {
        let coord = labelled(labels, Some(units.into()), MAX_INDEX_RUNS)?;
        put(&mut inputs, nested(name, vec![name.into()], coord));
        dims.push(name.into());
    }
    built(&inputs, dims)
}
