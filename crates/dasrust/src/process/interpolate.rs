//! `Patch.interpolate`, and the coordinates and weights of an
//! interpolation, which `resample` ends with too.

use std::sync::Arc;

use dasrust_core::coords::build::{Snap, from_data};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::{Coord, change};
use dasrust_core::error::Kind;
use dasrust_core::kernels::interpolate::{Knots, Linear};
use dasrust_core::kernels::lanes;
use dasrust_core::manager::reshape::nested;
use dasrust_core::manager::update::{Update, update};
use dasrust_core::manager::{CoordManager, Entry};
use dasrust_core::values::text::py_repr;
use dasrust_core::values::{Column, DType, Num, Store, TimeTy};
use ndarray::{ArrayD, IxDyn};

use super::call::{Arg, Call};
use super::correlate::timed;
use super::{PLACED, by_float, refused};
use crate::coords::{Labels, MAX_INDEX_RUNS, column};
use crate::data::{Backend, Data, dtype_of};
use crate::error::Result;
use crate::patch::Patch;

impl Patch {
    /// The patch sampled at other positions along a dimension
    /// (`Patch.interpolate`), each sample on the line between the two
    /// beside it, and past either end on the line through the last two. No
    /// positions put the samples on an even grid of as many, from the first
    /// label to the last. A coordinate of numbers riding the dimension is
    /// interpolated with the data; one of times or text is left out.
    /// float32 samples stay float32, and integers and bools become float64.
    /// The dimension keeps its units, which the positions are in; numbers
    /// given for times are seconds, of an instant since 1970. Only dascore's
    /// `kind="linear"` is offered.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager};
    /// use dasrust::{Labels, Patch};
    /// # let time = exact_time(0, Ratio::from_integer(10), 3)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let data = Data::from_vec(vec![0.0, 1.0, 4.0], vec![3])?;
    /// # let patch = Patch::new(data, coords, Attrs::new())?;
    ///
    /// let between = Labels::Time(vec![5, 15]);
    /// let out = patch.interpolate("time", Some(&between))?;
    /// # assert_eq!(out.view::<f64>()?.as_slice(), Some(&[0.5, 2.5][..]));
    /// let even = patch.interpolate("time", None)?;
    /// # assert_eq!(even.shape(), [3]);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn interpolate(&self, dim: &str, positions: Option<&Labels>) -> Result<Patch> {
        let positions = positions.map(column).transpose()?;
        let given = positions.clone().map_or(Arg::Null, Arg::Labels);
        let axis = self.one_axis(dim)?;
        let held = numbers(self.coords().coord(dim)?, dim)?;
        let positions = match positions {
            Some(positions) => timed_all(held, dim, positions)?,
            None => {
                let even = change::snap(&apart(held)?, None, None, false, MAX_INDEX_RUNS)?;
                even.labels()?.clone()
            }
        };
        // times given along numbers are not in their unit
        let of_times = |dtype: &DType| matches!(dtype, DType::Time(_));
        let alike = of_times(held.num_dtype()) == of_times(&positions.dtype());
        let units = held.units.clone().filter(|_| alike);
        let new = of_labels(positions, Snap::Released, units)?;
        let (coords, placing) = placed(self.coords(), dim, axis, new)?;
        if self.backend() == Backend::Lazy {
            placing.checked()?;
        }
        let made = dtype_of(self.data().float()?);
        let call = Call::new("interpolate", "1.2")
            .given(dim, given)
            .option("kind", "linear", "linear");
        self.processed(self.attrs(), coords, &call, made, move |data| {
            let linear = placing.linear()?;
            let (dense, float) = data.floats()?;
            let out = by_float!(float, T => {
                let x = lanes::view::<T>(&dense).expect(PLACED);
                lanes::narrowed::<T>(linear.interpolated_any(&x))
            });
            Data::made(out, float)
        })
    }
}

/// The positions given along a dimension: numbers along times are seconds.
fn timed_all(held: &NumericCoord, dim: &str, positions: Column) -> Result<Column> {
    if !held.is_time() || !matches!(positions.dtype(), DType::Int(_) | DType::Float(_)) {
        return Ok(positions);
    }
    let times: Vec<Num> = (positions.nums().map(|at| timed(held, at))).collect::<Result<_>>()?;
    if times.iter().any(|time| time.is_null()) {
        let message = format!("Cannot interpolate {} at NaN or infinity.", py_repr(dim));
        return Err(refused(Kind::Parameter, message));
    }
    let DType::Time(held) = held.num_dtype() else {
        unreachable!("labels of times");
    };
    let dtype = DType::Time(TimeTy::ns(held.delta));
    Ok(Column::from_nums(&dtype, times).expect("times of one kind"))
}

/// An interpolation along an axis, from the labels of a dimension onto
/// others. Its weights take more memory than the samples, so a step holds
/// the two coordinates, and makes the weights when it runs.
pub(super) struct Placing {
    dim: String,
    axis: usize,
    held: Arc<NumericCoord>,
    new: Arc<NumericCoord>,
}

impl Placing {
    /// The weights, refused where the labels give none.
    pub(super) fn linear(&self) -> Result<Linear> {
        self.weights()?.ok_or_else(|| {
            let message = format!(
                "Interpolation along {} needs two or more labels, no two of them one, and \
                 finite positions.",
                py_repr(&self.dim)
            );
            refused(Kind::Parameter, message)
        })
    }

    fn weights(&self) -> Result<Option<Linear>> {
        let (held, new) = (apart(&self.held)?, apart(&self.new)?);
        let held = held.labels()?;
        // a time as its nanoseconds from the first label, which float64
        // holds where it does not hold those since 1970
        let ns = |label: Num| label.ns_ticks().filter(|_| label.is_time());
        let first = i128::from(held.nums().next().and_then(ns).unwrap_or(0));
        let place = |label: Num| ns(label).map(|ns| i128::from(ns) - first);
        // whole numbers are no less exact
        let given = |label: Num| place(label).or_else(|| Some(label.int_value()? - first));
        let at: Vec<f64> = match new.is_blank() {
            true => vec![f64::NAN; new.len()?],
            false => (new.labels()?.nums())
                .map(|label| given(label).map_or(label.as_f64() - first as f64, |ns| ns as f64))
                .collect(),
        };
        let knots: Vec<i64>;
        let floats;
        let knots = match held.dtype() {
            DType::Float(_) => {
                floats = held.f64_values();
                Knots::Float(&floats)
            }
            _ => {
                let ints = held.nums().map(|label| {
                    let at = place(label).or(label.int_value());
                    at.and_then(|n| i64::try_from(n).ok())
                });
                let Some(ints) = ints.collect::<Option<Vec<i64>>>() else {
                    return Ok(None);
                };
                knots = ints;
                Knots::Int(&knots)
            }
        };
        Ok(Linear::new(self.axis, knots, &at))
    }

    /// Refused as `linear` refuses the labels.
    pub(super) fn checked(&self) -> Result<()> {
        // from one grid of times to another there always are weights
        let even = |coord: &NumericCoord| coord.is_time() && coord.grid().is_some();
        if even(&self.held) && even(&self.new) && self.held.len()? > 1 {
            return Ok(());
        }
        self.linear().map(drop)
    }
}

/// A coordinate apart from that of a patch, which would keep the labels
/// made of its grid.
fn apart(coord: &NumericCoord) -> Result<Arc<NumericCoord>> {
    Ok(Arc::new(coord.with_runs(coord.runs().to_vec(), None)?))
}

/// The coordinates with `dim` at these labels and what rides it
/// interpolated onto them, and the interpolation of data of them.
pub(super) fn placed(
    coords: &CoordManager,
    dim: &str,
    axis: usize,
    new: Arc<NumericCoord>,
) -> Result<(CoordManager, Placing)> {
    let placing = |axis| -> Result<Placing> {
        let held = numbers(coords.coord(dim)?, dim)?.clone();
        let (dim, new) = (dim.to_string(), new.clone());
        Ok(Placing {
            dim,
            axis,
            held,
            new,
        })
    };
    let mut change = Update {
        adds: vec![nested(dim, vec![dim.into()], Coord::Numeric(new.clone()))],
        grid: vec![dim.into()],
        ..Update::default()
    };
    for entry in &coords.entries {
        let Some(axis) = entry.dims.iter().position(|d| d == dim) else {
            continue;
        };
        if entry.name == dim {
            continue;
        }
        match rider(entry, || placing(axis)?.linear())? {
            Some(coord) => change
                .adds
                .push(nested(&entry.name, entry.dims.clone(), coord)),
            None => change.drops.push(entry.name.clone()),
        }
    }
    let out = update(&Arc::new(coords.clone()), change, MAX_INDEX_RUNS)?;
    Ok((Arc::unwrap_or_clone(out), placing(axis)?))
}

/// A coordinate riding the dimension interpolated with it; None for one of
/// times, bools or text, between whose labels there is nothing
/// (`_interpolate_associated`).
fn rider(entry: &Entry, linear: impl Fn() -> Result<Linear>) -> Result<Option<Coord>> {
    let Some(coord) = entry.coord.numeric() else {
        return Ok(None);
    };
    if !matches!(coord.num_dtype(), DType::Int(_) | DType::Float(_)) {
        return Ok(None);
    }
    let values = coord.labels()?.f64_values().into_owned();
    let values = ArrayD::from_shape_vec(IxDyn(&coord.shape), values).expect("a label a place");
    let out = linear()?.interpolated_any(&values.view());
    let labels = Column::f64s(out.iter().copied().collect());
    let store = Arc::new(Store::from_column(&labels, out.shape().to_vec()));
    let units = coord.units.clone();
    let out = from_data(store, None, Snap::Exact, units, None, MAX_INDEX_RUNS)?;
    Ok(Some(Coord::Numeric(out)))
}

/// The coordinate of these labels, in these units.
pub(super) fn of_labels(
    labels: Column,
    snap: Snap,
    units: Option<Arc<str>>,
) -> Result<Arc<NumericCoord>> {
    let store = Arc::new(Store::from_column(&labels, vec![labels.len()]));
    Ok(from_data(store, None, snap, units, None, MAX_INDEX_RUNS)?)
}

/// The numbers of a dimension's coordinate.
pub(super) fn numbers<'a>(coord: &'a Coord, dim: &str) -> Result<&'a Arc<NumericCoord>> {
    coord.numeric().ok_or_else(|| {
        let message = format!("Coordinate {} holds no numbers.", py_repr(dim));
        refused(Kind::Type, message)
    })
}
