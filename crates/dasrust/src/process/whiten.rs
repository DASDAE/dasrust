//! `Patch.whiten`.

use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query::{Next, next_index, sample_count};
use dasrust_core::coords::select::Bound;
use dasrust_core::error::Kind;
use dasrust_core::kernels::lanes;
use dasrust_core::kernels::spectral::fast_length;
use dasrust_core::kernels::tapers::Window;
use dasrust_core::kernels::whiten::Whitening;
use dasrust_core::values::Num;
use dasrust_core::values::text::py_float;
use ndarray::{ArrayD, IxDyn};

use super::call::{Arg, Call};
use super::grown::extended;
use super::interpolate::numbers;
use super::rate::even;
use super::spectrum::{forward, frequencies, real_again, restored, spectral, steps, unused};
use super::units::with_units;
use super::{PLACED, by_float, refused, roomy, working};
use crate::data::{Data, dtype_of};
use crate::error::{Error, Result};
use crate::patch::Patch;

/// The options of `Patch::whiten`, dascore's defaults by `Default`:
/// amplitudes of one at every frequency.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Whiten {
    smooth_size: Option<f64>,
    water_level: Option<f64>,
    band: Option<Vec<f64>>,
}

impl Whiten {
    /// Divide each amplitude by the mean of those in a window of this length
    /// about it, in hertz along times (one over the units of any other
    /// dimension), so that peaks narrower than it stay; without one every
    /// amplitude becomes one.
    pub fn smooth_size(mut self, size: f64) -> Whiten {
        self.smooth_size = Some(size);
        self
    }

    /// The least mean amplitude divided by, as a fraction (0 to 1) of the
    /// trace's largest, so that frequencies at which it holds next to
    /// nothing are not raised to the level of the others. It does nothing
    /// without a `smooth_size`.
    pub fn water_level(mut self, level: f64) -> Whiten {
        self.water_level = Some(level);
        self
    }

    /// Keep these frequencies alone: four corners, between the first two of
    /// which the amplitudes rise and between the last two fall, as the edges
    /// of a Hann window; or two, from which they fall towards zero and
    /// towards the highest frequency.
    pub fn band<const N: usize>(mut self, corners: [f64; N]) -> Whiten {
        self.band = Some(corners.into());
        self
    }
}

impl Patch {
    /// The patch with the amplitudes of its spectrum along a dimension made
    /// even, their phases kept, and transformed back (`Patch.whiten`). The
    /// samples are divided by the dimension's step, as dascore leaves them.
    /// A trace with a sample that is not finite, whose transform overflows, or
    /// of zeros alone where no water level lifts it, is NaN and changes no
    /// other. A spectrum is not taken.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager};
    /// use dasrust::{Patch, Whiten};
    /// # let time = exact_time(0, Ratio::from_integer(10_000_000), 500)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let data = (0..500).map(|k| f64::from(k * k % 37)).collect();
    /// # let patch = Patch::new(Data::from_vec(data, vec![500])?, coords, Attrs::new())?;
    ///
    /// let options = Whiten::default().smooth_size(2.0).band([1.0, 2.0, 20.0, 25.0]);
    /// let white = patch.whiten("time", &options)?;
    /// # assert_eq!(white.shape(), [500]);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn whiten(&self, dim: &str, options: &Whiten) -> Result<Patch> {
        let (held, made) = (self.coords(), forward(dim));
        let has = |name: &str| held.dims.iter().any(|held| held == name);
        let spectrum = has(&made) || self.data().number()?.is_complex();
        if spectrum || (dim.starts_with("ft_") && has(dim)) {
            return Err(Error::NeedsDascore {
                why: "a spectrum is whitened by dascore alone".into(),
            });
        }
        let (axis, n) = (self.one_axis(dim)?, held.coord(dim)?.length()?);
        if n == 0 {
            let message = format!("whiten cannot transform {dim}; the dimension is empty.");
            return Err(refused(Kind::Coord, message));
        }
        unused(held, dim, &made)?;
        even(held, dim, "whiten")?;
        // the coordinates and units dascore's transform and its inverse leave
        let (size, dims) = (fast_length(n), [dim.to_string()]);
        let (labels, step) = (extended(held, dim, size - n)?, steps(held, &dims)?);
        // from zero up, also along falling labels
        let hertz = frequencies(&labels, step[0].abs(), true)?;
        let hertz = numbers(&hertz, &made)?;
        let spectrum = spectral(held, &dims, &[labels], &step, Some(&dims[0]), true)?;
        let coords = restored(&spectrum, std::slice::from_ref(&made), Some(&made))?.0;
        let mut attrs = self.attrs_along(dims.iter(), false)?;
        attrs = real_again(attrs, self);
        if let Some(units) = &hertz.units {
            attrs = with_units(&attrs, false, &[units])?;
        }
        let smoothed = options.smooth_size.is_some();
        let op = Whitening {
            pad: (0, size - n),
            size,
            keep: (0, n),
            window: smoothed.then(|| smoothing(hertz, options)).transpose()?,
            water: options.water_level.filter(|_| smoothed),
            env: (options.band.as_deref())
                .map(|band| gains(hertz, band))
                .transpose()?,
            step: step[0].as_f64().abs(),
        };
        let traces = self.shape().iter().product::<usize>() / n;
        roomy(self.shape(), 1, working(traces, n, size))?;
        let shown = |x: Option<f64>| x.map_or(Arg::Null, |x| Arg::Amount(x.into()));
        let corners = |band: &Vec<f64>| Arg::Tuple(band.iter().map(|&x| shown(Some(x))).collect());
        let call = Call::new("whiten", "1.4")
            .given(dim, options.band.as_ref().map_or(Arg::Null, corners))
            .option("smooth_size", shown(options.smooth_size), Arg::Null)
            .option("water_level", shown(options.water_level), Arg::Null);
        let made = dtype_of(self.data().float()?);
        self.processed(&attrs, coords, &call, made, move |data| {
            let (dense, float) = data.floats()?;
            let out = by_float!(float, T => {
                let x = lanes::view::<T>(&dense).expect(PLACED);
                lanes::dense_of::<T>(match x.is_empty() {
                    true => ArrayD::default(IxDyn(x.shape())),
                    false => op.whitened_any(&x, axis).expect("a plan for its samples"),
                })
            });
            Data::made(out, float)
        })
    }
}

/// The frequencies the amplitudes are averaged over (`_check_smooth`).
fn smoothing(hertz: &NumericCoord, options: &Whiten) -> Result<usize> {
    if options
        .water_level
        .is_some_and(|w| !(0.0..=1.0).contains(&w))
    {
        let message = "water_level must be a float between 0 and 1.";
        return Err(refused(Kind::Parameter, message));
    }
    let size = options.smooth_size.expect("a size to smooth over");
    if size.is_nan() || size <= 0.0 {
        let message = "Frequency smoothing size must be positive";
        return Err(refused(Kind::Parameter, message));
    }
    if size >= hertz.max()?.as_f64() {
        let message = "Frequency smoothing size is larger than Nyquist";
        return Err(refused(Kind::Parameter, message));
    }
    let count = sample_count(hertz, Bound::Value(Num::PyFloat(size)), true)?;
    if count < 1 {
        let message = "Frequency smoothing size spans no frequency";
        return Err(refused(Kind::Parameter, message));
    }
    Ok(count as usize)
}

/// What each frequency is multiplied by for a band of two or four corners
/// (`taper_range`).
fn gains(hertz: &NumericCoord, band: &[f64]) -> Result<Vec<f64>> {
    let least = 2.0 * hertz.step.expect("the step of frequencies").as_f64();
    // two steps may fall short by the rounding of floats
    let least = least * (1.0 - 1e-5);
    if band.windows(2).any(|pair| pair[1] - pair[0] < least) {
        return Err(refused(Kind::Parameter, "Frequency range is too narrow"));
    }
    if !matches!(band.len(), 2 | 4) {
        let message = format!("A band has two or four frequencies, not {}.", band.len());
        return Err(refused(Kind::Parameter, message));
    }
    let (low, high) = (hertz.min()?.as_f64(), hertz.max()?.as_f64());
    let mut at = vec![];
    for &corner in band {
        let index = next_index(
            hertz,
            Next::Values(vec![Num::PyFloat(corner)]),
            false,
            false,
        );
        let index = index.map_err(|e| {
            let [low, high, corner] = [low, high, corner].map(py_float);
            let message =
                format!("The band of whiten must lie between {low} and {high}; {corner} does not.");
            refused(e.kind, message)
        })?;
        at.push(index[0] as usize);
    }
    let count = hertz.len()?;
    if let [low, high] = at[..] {
        at = vec![0, low, high, count];
    }
    let rising = |length: usize| Window::Hann.ramp(length).into_iter();
    let mut gains = vec![0.0; at[0]];
    gains.extend(rising(at[1] - at[0]));
    gains.resize(at[2], 1.0);
    gains.extend(rising(at[3] - at[2]).rev());
    gains.resize(count, 0.0);
    Ok(gains)
}
