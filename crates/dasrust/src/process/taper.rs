//! `Patch.taper`.

use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query::coord_range;
use dasrust_core::coords::select::{Bound, Indexer, select_range};
use dasrust_core::error::Kind;
use dasrust_core::kernels::ops::Along;
use dasrust_core::kernels::samples::Ramps;
use dasrust_core::kernels::tapers::Window;
use dasrust_core::values::Num;

use super::along::{along, bound};
use super::amount::Amount;
use super::call::{Arg, Call};
use super::interpolate::numbers;
use super::rate::{turned, unsegmented};
use super::refused;
use crate::data::dtype_of;
use crate::error::Result;
use crate::patch::Patch;

/// How much of each end of a dimension a taper takes: a plain number is a
/// fraction of the dimension's span, and a number of units is a length. The
/// first end is that of the lowest label.
///
/// ```
/// use dasrust::Edges;
///
/// let twentieth: Edges = 0.05.into();
/// let seconds: Edges = (2.0, "s").into();
/// let first = Edges::start((10, "percent"));
/// let each = Edges::each(0.1, (5.0, "s"));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Edges {
    start: Option<Amount>,
    stop: Option<Amount>,
    /// Whether one amount was given for both.
    one: bool,
}

impl Edges {
    /// As much at both ends.
    pub fn both(amount: impl Into<Amount>) -> Edges {
        let amount = amount.into();
        Edges {
            start: Some(amount.clone()),
            stop: Some(amount),
            one: true,
        }
    }

    /// The first end alone.
    pub fn start(amount: impl Into<Amount>) -> Edges {
        Edges {
            start: Some(amount.into()),
            stop: None,
            one: false,
        }
    }

    /// The last end alone.
    pub fn stop(amount: impl Into<Amount>) -> Edges {
        Edges {
            start: None,
            stop: Some(amount.into()),
            one: false,
        }
    }

    pub fn each(start: impl Into<Amount>, stop: impl Into<Amount>) -> Edges {
        Edges {
            start: Some(start.into()),
            stop: Some(stop.into()),
            one: false,
        }
    }

    fn arg(&self) -> Arg {
        match self.one {
            true => self.start.as_ref().into(),
            false => Arg::Tuple(vec![self.start.as_ref().into(), self.stop.as_ref().into()]),
        }
    }
}

impl From<f64> for Edges {
    fn from(amount: f64) -> Edges {
        Edges::both(amount)
    }
}

impl From<(f64, &str)> for Edges {
    fn from(amount: (f64, &str)) -> Edges {
        Edges::both(amount)
    }
}

impl From<(i64, &str)> for Edges {
    fn from(amount: (i64, &str)) -> Edges {
        Edges::both(amount)
    }
}

/// The options of `Patch::taper`, dascore's defaults by `Default`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Taper {
    /// The window whose rising edge tapers each end (dascore's
    /// `window_type`); a Hann window's by default.
    pub window: Window,
}

impl Taper {
    pub fn window(mut self, window: Window) -> Taper {
        self.window = window;
        self
    }
}

impl Patch {
    /// The patch with the ends of a dimension scaled by the edges of a
    /// window, which for most windows fall to zero (`Patch.taper`). An end
    /// given a length of 0 stays as it is. Integers and bools become
    /// float64.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager};
    /// use dasrust::{Edges, Patch, Taper, Window};
    /// # let time = exact_time(0, Ratio::from_integer(10_000_000), 500)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let patch = Patch::new(Data::from_vec(vec![1.0; 500], vec![500])?, coords, Attrs::new())?;
    ///
    /// let ends = patch.taper("time", 0.05, &Taper::default())?;
    /// let options = Taper::default().window(Window::Triang);
    /// let start = patch.taper("time", Edges::start((0.5, "s")), &options)?;
    /// # assert_eq!((ends.shape(), start.shape()), (&[500][..], &[500][..]));
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn taper(&self, dim: &str, edges: impl Into<Edges>, options: &Taper) -> Result<Patch> {
        let edges = edges.into();
        let axis = self.one_axis(dim)?;
        unsegmented(self.coords(), dim, "taper")?;
        let length = self.shape()[axis];
        let coord = numbers(self.coords().coord(dim)?, dim)?;
        let falls = coord.reverse_sorted()?;
        let rising = if falls { turned(coord)? } else { coord.clone() };
        let cut = |amount: &Option<Amount>, last| match amount {
            Some(amount) => sample_at(&rising, dim, amount, last),
            None => Ok(None),
        };
        let (start, stop) = (cut(&edges.start, false)?, cut(&edges.stop, true)?);
        let within = |given: &Option<Amount>, cut: Option<i64>| match given {
            // an end of no length tapers nothing
            Some(amount) if amount.parts().0.float() != 0.0 => match cut {
                Some(at) if (0..=length as i64).contains(&at) => Ok(cut),
                _ => {
                    let message = "Total taper lengths exceed total dim length";
                    Err(refused(Kind::Parameter, message))
                }
            },
            _ => Ok(None),
        };
        let (start, stop) = (within(&edges.start, start)?, within(&edges.stop, stop)?);
        if let (Some(start), Some(stop)) = (start, stop)
            && start > stop
        {
            return Err(refused(Kind::Parameter, "Taper windows cannot overlap"));
        }
        // the lowest labels come last
        let mirrored = |cut: Option<i64>| cut.map(|at| length as i64 - at);
        let (start, stop) = match falls {
            true => (mirrored(stop), mirrored(start)),
            false => (start, stop),
        };
        let (window, length) = (options.window, length as i64);
        let ramps = move || {
            let ramp = |samples: i64| window.ramp(samples as usize);
            let head = start.map_or(vec![], ramp);
            let mut tail = stop.map_or(vec![], |at| ramp(length - at));
            tail.reverse();
            Ramps { head, tail }
        };
        let call = Call::new("taper", "1.0").given(dim, edges.arg()).option(
            "window_type",
            options.window.name(),
            Window::default().name(),
        );
        let (coords, made) = (self.coords().clone(), dtype_of(self.data().float()?));
        self.processed(self.attrs(), coords, &call, made, move |data| {
            along(data, axis, &Along::Taper(ramps()))
        })
    }
}

/// The sample an amount from an end of a coordinate reaches: the first
/// past it from the start, or the first within it of the stop; None where
/// it reaches past the other end.
fn sample_at(
    coord: &std::sync::Arc<NumericCoord>,
    dim: &str,
    amount: &Amount,
    last: bool,
) -> Result<Option<i64>> {
    let back = |value: Num| if last { -value } else { value };
    let reach = match amount.parts() {
        (number, None) => {
            let span = coord_range(coord, false)?;
            Bound::Value(back((Num::from(number) * span)?))
        }
        _ => match bound(coord, dim, amount)? {
            Bound::Value(value) => Bound::Value(back(value)),
            Bound::Percent(percent) if last => Bound::Percent(-percent),
            other => other,
        },
    };
    let range = match last {
        true => (reach, Bound::Open),
        false => (Bound::Open, reach),
    };
    let (_, picked) = select_range(coord, range, true, None)?;
    match picked {
        Indexer::Slice(slice) if last => Ok(slice.start),
        Indexer::Slice(slice) => Ok(slice.stop),
        _ => {
            let message = format!("Coordinate {dim} is not sorted as required by taper");
            Err(refused(Kind::Coord, message))
        }
    }
}
