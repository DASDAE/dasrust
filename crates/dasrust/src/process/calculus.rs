//! `Patch.differentiate` and `Patch.integrate`.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::build::{self, Snap};
use dasrust_core::coords::index::stored;
use dasrust_core::error::Kind;
use dasrust_core::kernels::calculus::{self, Gaps, Spacing};
use dasrust_core::kernels::lanes::{self, Sample};
use dasrust_core::kernels::missing;
use dasrust_core::kernels::ops::{Along, Float};
use dasrust_core::kernels::sum;
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::reshape::nested;
use dasrust_core::manager::update::{Update, drop_associated, update};
use dasrust_core::values::reduce;
use dasrust_core::values::{Column, CoordDType, DType, Frac, Num, TimeTy};
use ndarray::ArrayD;

use super::call::Call;
use super::dims::Dims;
use super::rate::{Spaced, spaced, unsegmented};
use super::{PLACED, by_float, refused};
use crate::attrs::{Attrs, Value};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::{Data, dtype_of};
use crate::error::Result;
use crate::patch::Patch;

/// The options of `Patch::differentiate`, dascore's defaults by `Default`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Differentiate {
    /// How many samples apart those of each difference lie; 1 by default.
    pub step: usize,
}

impl Default for Differentiate {
    fn default() -> Differentiate {
        Differentiate { step: 1 }
    }
}

impl Differentiate {
    pub fn step(mut self, step: usize) -> Differentiate {
        self.step = step;
        self
    }
}

/// The options of `Patch::integrate`, dascore's defaults by `Default`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Integrate {
    /// Whether to integrate from each trace's first sample to its last,
    /// leaving one; the integral up to each sample by default.
    pub definite: bool,
}

impl Integrate {
    pub fn definite(mut self, definite: bool) -> Integrate {
        self.definite = definite;
        self
    }
}

impl Patch {
    /// The first derivative along a dimension, or along several in turn
    /// (`Patch.differentiate`): central differences by the labels' spacing,
    /// even or not, and second-order one-sided ones at the ends. dascore's
    /// other orders of accuracy, which findiff makes, are not offered. The
    /// data units are divided by the dimensions', and `data_type` names the
    /// derivative where dascore has a name for it. Data units of an offset
    /// or a logarithm (`°C`, `dB`) are refused as `Error::NeedsDascore`.
    ///
    /// ```
    /// # use dasrust::{Attrs, Data, Ratio, exact_time, manager};
    /// use dasrust::{Differentiate, Patch};
    /// # let time = exact_time(0, Ratio::from_integer(500_000_000), 4)?;
    /// # let coords = manager(&["time"], vec![("time", None, time)])?;
    /// # let data = Data::from_vec(vec![0.0, 1.0, 2.0, 3.0], vec![4])?;
    /// # let patch = Patch::new(data, coords, Attrs::new())?;
    ///
    /// let rate = patch.differentiate("time", &Differentiate::default())?;
    /// # assert!(rate.view::<f64>()?.iter().all(|v| *v == 2.0));
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn differentiate(&self, dims: impl Into<Dims>, options: &Differentiate) -> Result<Patch> {
        let dims = dims.into();
        let axes = self.axes(&dims, "differentiate")?;
        if options.step > 1 && axes.len() > 1 {
            let message = "Step in patch.differentiate can only be used along one axis.";
            return Err(refused(Kind::Parameter, message));
        }
        let step = options.step.max(1);
        let attrs = self.calculated(&axes, true)?;
        let call = Call::new("differentiate", "1.3")
            .given("dim", dims.arg())
            .option("order", 2_usize, 2)
            .option("step", options.step, 1);
        let shape = self.shape();
        for along in &axes {
            let n = shape[along.axis];
            // numpy looks at the first of the labels' differences first
            if matches!(along.spaced, Spaced::Labels(_)) && n <= step {
                let message = "index 0 is out of bounds for axis 0 with size 0";
                return Err(refused(Kind::Index, message));
            }
            if step > n / 3 {
                let message = "Shape of array too small to calculate a numerical gradient, at \
                    least (edge_order + 1) elements are required.";
                return Err(refused(Kind::Value, message));
            }
        }
        let coords = self.coords().clone();
        if axes.is_empty() {
            return self.processed(&attrs, coords, &call, self.dtype().clone(), |data| {
                Ok(data.clone())
            });
        }
        let made = dtype_of(self.data().float()?);
        self.processed(&attrs, coords, &call, made, move |data| {
            differentiated(data, &axes, step)
        })
    }

    /// The integral along a dimension, or along several in turn, by the
    /// trapezoidal rule (`Patch.integrate`): up to each sample, or a
    /// definite one, which leaves the dimension one sample at the mean of
    /// its labels (a float where that of whole numbers is none, nanoseconds
    /// where that of times lies between two of their ticks), their
    /// extremes kept as `pre_integrate_{dim}_min` and `_max`. A NaN is a
    /// missing sample: what lies beside it adds nothing, and it stays NaN.
    /// The data units are multiplied by the dimensions', and `data_type`
    /// names the integral where dascore has a name for it. Data units of an
    /// offset or a logarithm (`°C`, `dB`) are refused as
    /// `Error::NeedsDascore`.
    pub fn integrate(&self, dims: impl Into<Dims>, options: &Integrate) -> Result<Patch> {
        let dims = dims.into();
        let axes = self.axes(&dims, "integrate")?;
        let coords = match options.definite {
            true => collapsed(self.coords(), &axes)?,
            false => self.coords().clone(),
        };
        let attrs = self.calculated(&axes, false)?;
        let definite = options.definite;
        let call = Call::new("integrate", "1.4")
            .given("dim", dims.arg())
            .option("definite", definite, false);
        if axes.is_empty() {
            return self.processed(&attrs, coords, &call, self.dtype().clone(), |data| {
                Ok(data.clone())
            });
        }
        let made = dtype_of(self.data().float()?);
        self.processed(&attrs, coords, &call, made, move |data| {
            integrated(data, &axes, definite)
        })
    }

    /// The dimensions a call names.
    fn axes(&self, dims: &Dims, caller: &str) -> Result<Vec<Along1>> {
        let dims = dims.names(self.dims());
        for dim in &dims {
            unsegmented(self.coords(), dim, caller)?;
        }
        let along = |dim: String| {
            let spaced = spaced(self.coords(), &dim)?;
            let axis = self.coords().axis(&dim)?;
            Ok(Along1 { dim, axis, spaced })
        };
        dims.into_iter().map(along).collect()
    }

    /// The attrs of a derivative or an integral over dimensions, its units
    /// (`_get_data_units_from_dims`) and what it is
    /// (`_get_data_type_from_dims`).
    fn calculated(&self, axes: &[Along1], derivative: bool) -> Result<Attrs> {
        let attrs = self.attrs_along(axes.iter().map(|along| &along.dim), derivative)?;
        let kind = match attrs.get("data_type") {
            Some(Value::Str(kind)) => axes.iter().try_fold(kind.to_string(), |kind, along| {
                calculated_type(&kind, &along.dim, derivative)
            }),
            _ => None,
        };
        Ok(attrs.restated("data_type", kind.unwrap_or_default().into()))
    }
}

/// A dimension calculated along.
struct Along1 {
    dim: String,
    axis: usize,
    spaced: Spaced,
}

/// What a derivative of data of `kind` along a dimension is, or an
/// integral, where dascore has a name for it.
fn calculated_type(kind: &str, dim: &str, derivative: bool) -> Option<String> {
    // each a quantity and its derivative
    const PAIRS: [(&str, &str, &str); 6] = [
        ("time", "displacement", "velocity"),
        ("time", "velocity", "acceleration"),
        ("time", "strain", "strain_rate"),
        ("time", "phase", "phase_rate"),
        ("distance", "displacement", "strain"),
        ("distance", "velocity", "strain_rate"),
    ];
    let found = PAIRS.iter().find_map(|&(along, of, made)| {
        let (from, to) = if derivative { (of, made) } else { (made, of) };
        (along == dim && from == kind).then_some(to)
    });
    found.map(str::to_string)
}

/// The data differentiated along each axis in turn.
fn differentiated(data: &Data, axes: &[Along1], step: usize) -> Result<Data> {
    let (mut dense, float) = data.floats()?;
    for Along1 { axis, spaced, .. } in axes {
        let out = match spaced {
            &Spaced::Step(dx, wide) => {
                let spacing = Spacing { dx, wide };
                let op = Along::Differentiate { spacing, step };
                missing::along(&op, *axis, &dense, float)
            }
            Spaced::Labels(labels) => by_float!(float, T => {
                lanes::view::<T>(&dense)
                    .map(|x| calculus::derivative_over(&x, *axis, labels, step))
                    .map(lanes::dense_of)
            }),
        };
        dense = out.expect(PLACED);
    }
    Data::made(dense, float)
}

/// The data integrated along each axis in turn, summed in float64 and
/// stored in the data's float once all are.
fn integrated(data: &Data, axes: &[Along1], definite: bool) -> Result<Data> {
    fn run<T: Sample>(x: ArrayD<T>, axes: &[Along1], definite: bool) -> ArrayD<T> {
        let skip = missing::any_nan(&x.view());
        axes.iter().fold(x, |x, along| {
            let each: Vec<f64>;
            let gaps = match &along.spaced {
                Spaced::Step(dx, _) => Gaps::Even(*dx),
                Spaced::Labels(labels) => {
                    each = labels.windows(2).map(|w| w[1] - w[0]).collect();
                    Gaps::Each(&each)
                }
            };
            match definite {
                true => calculus::definite(&x.view(), along.axis, gaps, skip),
                false => calculus::indefinite(&x.view(), along.axis, gaps, skip),
            }
        })
    }
    let (dense, float) = data.floats()?;
    let out = match float {
        Float::F32 => {
            let x = lanes::view::<f32>(&dense).expect(PLACED);
            lanes::narrowed::<f32>(run(x.mapv(f64::from), axes, definite))
        }
        _ => {
            let x = lanes::view::<f64>(&dense).expect(PLACED);
            lanes::dense_of(run(x.to_owned(), axes, definite))
        }
    };
    Data::made(out, float)
}

/// The mean of times in a unit coarser than nanoseconds: a tick of theirs,
/// or in nanoseconds, cut to a whole one, where it lies between two and
/// nanoseconds hold it.
fn mean_of_ticks(ticks: &[i64], ty: TimeTy) -> Option<Num> {
    let per = ty.tick_scale().filter(|per| *per > 1)?;
    if ticks.is_empty() || ticks.contains(&i64::MIN) {
        return None;
    }
    let (sum, n) = (
        ticks.iter().map(|t| i128::from(*t)).sum::<i128>(),
        ticks.len() as i128,
    );
    if sum % n == 0 {
        return Some(Num::Time((sum / n) as i64, ty));
    }
    let mean = sum.checked_mul(per.into())?.div_euclid(n);
    let ns = i64::try_from(mean).ok().filter(|ns| *ns != i64::MIN)?; // (no NaT)
    Some(Num::ns(ns, ty.delta))
}

/// The coordinates of a definite integral (`_get_definite_coords`).
fn collapsed(coords: &CoordManager, axes: &[Along1]) -> Result<CoordManager> {
    let mut held = Arc::new(coords.clone());
    let mut adds = vec![];
    for Along1 { dim, .. } in axes {
        let coord = coords.coord(dim)?;
        let numeric = coord.numeric().expect("a dimension of numbers");
        if coord.length()? > 1 {
            held = drop_associated(&held, dim, None)?;
        }
        let labels = numeric.labels()?;
        let mut dtype = numeric.dtype.clone();
        let middle = match labels {
            Column::Time(ticks, _) => {
                let Num::Time(_, ty) = labels.get_or_zero() else {
                    unreachable!("labels of times")
                };
                let ticks = ticks.to_vec();
                let mean = mean_of_ticks(&ticks, ty)
                    .unwrap_or_else(|| Num::Time(reduce::mean_of_ints(&ticks) as i64, ty));
                if let Num::Time(_, made) = mean
                    && made != ty
                {
                    dtype = CoordDType::native(DType::Time(made));
                }
                mean
            }
            // exact, and a float where it lies between two whole numbers
            labels if labels.dtype().is_int() && !labels.is_empty() => {
                let sum = labels.nums().filter_map(Num::int_value).sum();
                let mean = Frac::new(sum, labels.len() as i128);
                match mean.den {
                    1 => Num::PyInt(mean.num),
                    _ => {
                        dtype = CoordDType::native(DType::F64);
                        Num::f64(mean.to_f64())
                    }
                }
            }
            // numpy's mean of float32 labels is a float32 sum's
            Column::F32(values) => {
                let sum = sum::pairwise(&values.values());
                Num::f64((f64::from(sum) / values.len() as f64) as f32 as f64)
            }
            labels => {
                let cast = labels.f64_values();
                Num::f64(match labels.dtype() {
                    DType::Float(_) => reduce::mean(&cast),
                    _ => reduce::mean_of_cast(&cast),
                })
            }
        };
        let one = |value: Num, dtype: &CoordDType| -> Result<Coord> {
            let column = Column::from_nums(&dtype.dtype, [value]).expect("a label's number");
            let store = Arc::new(stored(&column, dtype));
            let units = numeric.units.clone();
            let made = build::from_data(store, None, Snap::Exact, units, None, MAX_INDEX_RUNS)?;
            Ok(Coord::Numeric(made))
        };
        adds.push(nested(dim, vec![dim.clone()], one(middle, &dtype)?));
        for (end, value) in [("min", numeric.min()?), ("max", numeric.max()?)] {
            let name = format!("pre_integrate_{dim}_{end}");
            adds.push(nested(
                &name,
                vec![dim.clone()],
                one(value, &numeric.dtype)?,
            ));
        }
    }
    let made = update(&held, Update::adding(adds), MAX_INDEX_RUNS)?;
    Ok(CoordManager::clone(&made))
}
