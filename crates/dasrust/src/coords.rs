//! Coordinates as a caller states them, and the manager holding a patch's:
//! an exact time grid, evenly spaced numbers, the labels of an array, text
//! labels.

use std::sync::Arc;

use arrow_buffer::{ArrowNativeType, ToByteSlice};
use dasrust_core::coords::Coord;
use dasrust_core::coords::build::{self, Step};
use dasrust_core::coords::request::{self, Held, Request};
use dasrust_core::coords::string::StringCoord;
use dasrust_core::err;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::build::of_coords;
use dasrust_core::manager::{CoordManager, Entry, reshape};
use dasrust_core::values::num::NAT;
use dasrust_core::values::tolerance::NS_PER_S;
use dasrust_core::values::{Column, DType, Frac, Num, Store, TimeTy};
use num_rational::Ratio;

use crate::data::{Element, holds};
use crate::error::{Error, Result};
use crate::patch::spelled;

/// The most runs a coordinate keeps as runs: dascore's default
/// `max_index_runs`.
pub const MAX_INDEX_RUNS: usize = 256;

mod sealed {
    pub trait Sealed {}
}

/// A plain number, an int kept apart from a float as dascore keeps them.
pub trait Number: Copy + sealed::Sealed {
    /// As dascore reads a Python number of this kind.
    fn num(self) -> Num;
}

impl sealed::Sealed for i64 {}
impl Number for i64 {
    fn num(self) -> Num {
        Num::PyInt(self.into())
    }
}

impl sealed::Sealed for f64 {}
impl Number for f64 {
    fn num(self) -> Num {
        Num::PyFloat(self)
    }
}

/// `count` times from `start_ns` after the epoch, `step_ns` apart, held as
/// an exact grid: label `k` is the floor of `start_ns + k * step_ns`, so a
/// step of a third of a second never drifts.
pub fn exact_time(start_ns: i64, step_ns: Ratio<i128>, count: usize) -> Result<Coord> {
    let (num, den) = (*step_ns.numer(), *step_ns.denom());
    let den = den
        .checked_mul(NS_PER_S)
        .ok_or_else(|| err!(Overflow, "A step of 1/{} ns is past the steps held.", den))?;
    let step = Step::Frac(Frac::new(num, den));
    Ok(build::sampled(Num::ns(start_ns, false), step, count, None)?)
}

/// `count` numbers from `start`, `step` apart, in `units` where given
/// (`get_coord(start=, step=, shape=(count,))`).
pub fn range<N: Number>(start: N, step: N, count: usize, units: Option<&str>) -> Result<Coord> {
    let units = units.and_then(spelled);
    Ok(build::sampled(
        start.num(),
        Step::Num(step.num()),
        count,
        units,
    )?)
}

/// The numbers of an array of `shape`, in C order, in `units` where given
/// (`get_coord(data=)`), copied. Labels of one dimension that are evenly
/// spaced are held as their grid, floats to dascore's tolerance, and any
/// others as given; an array with no label but NaN, or with none, has
/// dascore's blank coordinate, which keeps the shape alone.
///
/// ```
/// use dasrust::{array, coordinate, manager};
///
/// let channel = array(&[4i32, 6, 8], &[3], None)?;
/// let held = manager(&["channel"], vec![("channel", None, channel)])?;
/// assert!(coordinate(&held, "channel")?.step()?.is_some());
/// # Ok::<(), dasrust::Error>(())
/// ```
pub fn array<T: Element + ArrowNativeType>(
    values: &[T],
    shape: &[usize],
    units: Option<&str>,
) -> Result<Coord> {
    stored(T::dtype(), values, shape, units)
}

/// Times as `array` takes numbers, in nanoseconds since the epoch, NaT as
/// `i64::MIN`.
pub fn times(ns: &[i64], shape: &[usize]) -> Result<Coord> {
    stored(DType::ns(false), ns, shape, None)
}

/// Durations as `times` takes times, in nanoseconds, NaT as `i64::MIN`.
pub fn durations(ns: &[i64], shape: &[usize]) -> Result<Coord> {
    stored(DType::ns(true), ns, shape, None)
}

/// The coordinate `get_coord` makes of these values, read as `dtype`.
fn stored<T: Element + ArrowNativeType>(
    dtype: DType,
    values: &[T],
    shape: &[usize],
    units: Option<&str>,
) -> Result<Coord> {
    holds(values, shape)?;
    of_bytes(dtype, values.to_byte_slice().to_vec(), shape, units)
}

/// The coordinate `get_coord` makes of the values that these native bytes
/// hold as `dtype`.
pub(crate) fn of_bytes(
    dtype: DType,
    bytes: Vec<u8>,
    shape: &[usize],
    units: Option<&str>,
) -> Result<Coord> {
    let store = Arc::new(Store::new(dtype, false, shape.to_vec(), bytes));
    Ok(request::get_coord(&Request {
        data: Some(Some(request::Data {
            held: Held::Labels(store),
            units: None,
        })),
        units: Some(units.and_then(spelled)),
        limit: MAX_INDEX_RUNS,
        ..Request::default()
    })?)
}

/// Text labels, as numpy holds a tuple of them.
pub fn labels<S: AsRef<str>>(labels: &[S]) -> Result<Coord> {
    Ok(Coord::Text(Arc::new(StringCoord::of_labels(labels))))
}

/// The coordinates of data of `dims`: each `(name, on, coord)` along the
/// dimension `on` names, or a dimension itself where `on` is None, checked
/// as dascore checks a manager.
pub fn manager(dims: &[&str], coords: Vec<(&str, Option<&str>, Coord)>) -> Result<CoordManager> {
    let mut own = coords.iter().filter(|(_, on, _)| on.is_none());
    if let Some((name, ..)) = own.find(|(name, ..)| !dims.contains(name)) {
        return Err(undimensioned(name));
    }
    Ok(of_coords(coords, dims, MAX_INDEX_RUNS)?)
}

/// The refusal of labels given as a dimension's under a name that is none.
pub(crate) fn undimensioned(name: &str) -> Error {
    let msg = "{} is no dimension, so say along which one its labels lie.";
    err!(Coord, msg, name).into()
}

/// Whether two managers are equal, as dascore's `==` compares them: the
/// same dimensions, in any order, and public coordinates of the same names
/// (no leading underscore), each pair equal as dascore's `approx_equal` has
/// it, floats to rounding and all others exactly, and in the same units, or
/// both in none.
pub fn same_coords(a: &CoordManager, b: &CoordManager) -> Result<bool> {
    Ok(reshape::equals(a, b)?)
}

/// One coordinate of a manager as a caller reads it: its name, the
/// dimensions it labels and its labels in plain Rust types.
#[derive(Clone, Copy, Debug)]
pub struct Coordinate<'a> {
    entry: &'a Entry,
}

/// The kind of labels a coordinate holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LabelKind {
    Bool,
    /// Any integer type, signed or not.
    Int,
    /// float32 or float64.
    Float,
    /// datetime64, of any unit.
    Time,
    /// timedelta64, of any unit.
    Duration,
    Text,
    /// A dtype no plain type here holds.
    Other,
}

/// One label: times and durations in nanoseconds, NaT as `i64::MIN`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Label {
    Bool(bool),
    Int(i64),
    Float(f64),
    Time(i64),
    Duration(i64),
    Text(String),
}

/// A coordinate's labels, flattened in C order, as `Label` holds each.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Labels {
    Bool(Vec<bool>),
    Int(Vec<i64>),
    Float(Vec<f64>),
    Time(Vec<i64>),
    Duration(Vec<i64>),
    Text(Vec<String>),
}

impl Labels {
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Labels::Bool(values) => values.is_empty(),
            Labels::Int(values) | Labels::Time(values) | Labels::Duration(values) => {
                values.is_empty()
            }
            Labels::Float(values) => values.is_empty(),
            Labels::Text(values) => values.is_empty(),
        }
    }
}

/// Labels of numbers or times as the engine holds them.
pub(crate) fn column(labels: &Labels) -> Result<Column> {
    Ok(match labels {
        Labels::Int(values) => Column::i64s(values.clone()),
        Labels::Float(values) => Column::f64s(values.clone()),
        Labels::Time(ns) => Column::times(ns.clone(), TimeTy::ns(false)),
        Labels::Duration(ns) => Column::times(ns.clone(), TimeTy::ns(true)),
        Labels::Bool(_) | Labels::Text(_) => {
            let message = "Text or bools were asked of a coordinate of numbers or times.";
            return Err(CoreError::text(Kind::Type, message).into());
        }
    })
}

/// A manager's coordinates, in the order it holds them.
pub fn coordinates(manager: &CoordManager) -> impl ExactSizeIterator<Item = Coordinate<'_>> {
    manager.entries.iter().map(|entry| Coordinate { entry })
}

/// A manager's coordinate of this name.
pub fn coordinate<'a>(manager: &'a CoordManager, name: &str) -> Result<Coordinate<'a>> {
    match (manager.entry(name), manager.coord(name)) {
        (Some(entry), _) => Ok(Coordinate { entry }),
        // dascore's refusal of a name the manager does not hold
        (None, Err(e)) => Err(e.into()),
        (None, Ok(_)) => unreachable!("a coordinate is found by its entry"),
    }
}

impl<'a> Coordinate<'a> {
    pub fn name(&self) -> &'a str {
        &self.entry.name
    }

    /// The dimensions the labels lie along; a dimension's own coordinate
    /// lies along itself, a coordinate riding none along none.
    pub fn dims(&self) -> &'a [String] {
        &self.entry.dims
    }

    pub fn shape(&self) -> &'a [usize] {
        self.entry.coord.shape()
    }

    /// The number of labels, along every axis.
    pub fn len(&self) -> usize {
        self.entry.coord.size()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the labels are unknown, only their count stated (dascore's
    /// partial coordinate).
    pub fn is_blank(&self) -> bool {
        self.entry.coord.partial()
    }

    pub fn units(&self) -> Option<&'a str> {
        self.entry.coord.units().map(|u| &**u)
    }

    pub fn kind(&self) -> LabelKind {
        match &self.entry.coord {
            Coord::Text(_) => LabelKind::Text,
            Coord::Numeric(c) => match c.num_dtype() {
                DType::Bool => LabelKind::Bool,
                DType::Int(_) => LabelKind::Int,
                DType::Float(_) => LabelKind::Float,
                DType::Time(t) if t.delta => LabelKind::Duration,
                DType::Time(_) => LabelKind::Time,
                _ => LabelKind::Other,
            },
        }
    }

    /// The first label; None where there are none, or none known.
    pub fn start(&self) -> Result<Option<Label>> {
        if self.is_empty() || self.is_blank() {
            return Ok(None);
        }
        match &self.entry.coord {
            Coord::Text(t) => Ok(Some(Label::Text(t.text(0)))),
            Coord::Numeric(c) => label(c.labels()?.get(0)).map(Some),
        }
    }

    /// The spacing of evenly spaced labels, or of a blank that states one;
    /// None otherwise.
    pub fn step(&self) -> Result<Option<Label>> {
        match self.entry.coord.numeric().and_then(|c| c.step) {
            Some(step) if !step.is_null() => label(step).map(Some),
            _ => Ok(None),
        }
    }

    /// Every label; None for a blank, whose labels are unknown.
    pub fn labels(&self) -> Result<Option<Labels>> {
        let numeric = match &self.entry.coord {
            Coord::Text(t) => {
                let texts = (0..t.values().len()).map(|i| t.text(i)).collect();
                return Ok(Some(Labels::Text(texts)));
            }
            _ if self.is_blank() => return Ok(None),
            Coord::Numeric(c) => c,
        };
        let (nums, dtype) = (numeric.labels()?.nums(), numeric.num_dtype());
        Ok(Some(match self.kind() {
            LabelKind::Bool => Labels::Bool(each(nums, dtype, |l| match l {
                Label::Bool(b) => Some(b),
                _ => None,
            })?),
            LabelKind::Int => Labels::Int(each(nums, dtype, |l| match l {
                Label::Int(i) => Some(i),
                _ => None,
            })?),
            LabelKind::Float => Labels::Float(each(nums, dtype, |l| match l {
                Label::Float(x) => Some(x),
                _ => None,
            })?),
            LabelKind::Time => Labels::Time(each(nums, dtype, |l| match l {
                Label::Time(ns) => Some(ns),
                _ => None,
            })?),
            LabelKind::Duration => Labels::Duration(each(nums, dtype, |l| match l {
                Label::Duration(ns) => Some(ns),
                _ => None,
            })?),
            _ => return Err(unplain(dtype)),
        }))
    }

    /// The engine's coordinate, for what the plain accessors do not give.
    pub fn coord(&self) -> &'a Coord {
        &self.entry.coord
    }
}

/// A number as a plain label: an integer past i64, or a time past i64
/// nanoseconds, refused.
fn label(n: Num) -> Result<Label> {
    let past = || err!(Overflow, "A label of {} is past what an i64 holds.", n);
    Ok(match n {
        Num::Bool(b) => Label::Bool(b),
        Num::Int(v, _) | Num::PyInt(v) => Label::Int(i64::try_from(v).map_err(|_| past())?),
        Num::Float(x, _) | Num::PyFloat(x) => Label::Float(x),
        Num::Time(NAT, ty) if ty.delta => Label::Duration(NAT),
        Num::Time(NAT, _) => Label::Time(NAT),
        Num::Time(_, ty) => {
            let ns = n.ns_ticks().ok_or_else(past)?;
            match ty.delta {
                true => Label::Duration(ns),
                false => Label::Time(ns),
            }
        }
    })
}

/// Each number as the label `one` takes from it.
fn each<T>(
    nums: impl Iterator<Item = Num>,
    dtype: &DType,
    one: impl Fn(Label) -> Option<T>,
) -> Result<Vec<T>> {
    nums.map(|n| one(label(n)?).ok_or_else(|| unplain(dtype)))
        .collect()
}

fn unplain(dtype: &DType) -> Error {
    err!(Type, "Labels of {} have no plain type.", dtype.clone()).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exact_grid_floors_each_label() {
        let coord = exact_time(10, Ratio::new(1_000_000_000, 3), 4).unwrap();
        let labels: Vec<i64> = coord
            .labels()
            .unwrap()
            .nums()
            .map(|n| n.ns_ticks().unwrap())
            .collect();
        assert_eq!(labels, [10, 333_333_343, 666_666_676, 1_000_000_010]);
        assert!(coord.numeric().unwrap().evenly_sampled());
    }

    #[test]
    fn numbers_take_their_kind() {
        let ints = range(0i64, 2, 3, None).unwrap();
        let floats = range(0.5, 0.25, 3, Some("m")).unwrap();
        assert!(matches!(ints.labels().unwrap().dtype(), DType::Int(_)));
        assert!(matches!(floats.labels().unwrap().dtype(), DType::Float(_)));
        assert_eq!(floats.units().map(|u| &**u), Some("m"));
    }

    /// The one coordinate of a patch of these labels' shape, named `x`.
    fn alone(coord: Coord) -> CoordManager {
        manager(&["x"], vec![("x", None, coord)]).unwrap()
    }

    fn read(coord: &Coord) -> Labels {
        let held = alone(coord.clone());
        coordinate(&held, "x").unwrap().labels().unwrap().unwrap()
    }

    #[test]
    fn an_array_gives_its_labels() {
        fn check<T: Element + ArrowNativeType>(values: &[T; 3], even: bool, expected: Labels) {
            let coord = array(values, &[3], None).unwrap();
            assert_eq!(coord.labels().unwrap().dtype(), T::dtype());
            assert_eq!(coord.numeric().unwrap().evenly_sampled(), even);
            assert_eq!(read(&coord), expected);
        }
        let ints = || Labels::Int(vec![4, 6, 8]);
        check(&[4i8, 6, 8], true, ints());
        check(&[4i16, 6, 8], true, ints());
        check(&[4i32, 6, 8], true, ints());
        check(&[4i64, 6, 8], true, ints());
        check(&[4u8, 6, 8], true, ints());
        check(&[4u16, 6, 8], true, ints());
        check(&[4u32, 6, 8], true, ints());
        check(&[4u64, 6, 8], true, ints());
        check(&[4i64, 6, 9], false, Labels::Int(vec![4, 6, 9]));
        check(
            &[0.5f32, 1.0, 1.5],
            true,
            Labels::Float(vec![0.5, 1.0, 1.5]),
        );
        check(
            &[0.5f64, 1.0, 9.0],
            false,
            Labels::Float(vec![0.5, 1.0, 9.0]),
        );
    }

    #[test]
    fn times_and_durations_find_a_fraction_of_a_nanosecond() {
        let ns = [0, 333_333_333, 666_666_666, 1_000_000_000];
        let thirds = times(&ns, &[4]).unwrap();
        assert!(thirds.numeric().unwrap().evenly_sampled());
        assert_eq!(read(&thirds), Labels::Time(ns.to_vec()));
        let exact = exact_time(0, Ratio::new(1_000_000_000, 3), 4).unwrap();
        assert!(same_coords(&alone(thirds), &alone(exact)).unwrap());
        let lag = durations(&[-5, 0, i64::MIN], &[3]).unwrap();
        assert_eq!(read(&lag), Labels::Duration(vec![-5, 0, i64::MIN]));
    }

    #[test]
    fn an_array_keeps_its_shape() {
        for shape in [&[2usize, 3][..], &[0], &[2, 0]] {
            let count = shape.iter().product();
            let coord = array(&vec![1.0f64; count], shape, None).unwrap();
            assert_eq!(coord.shape(), shape);
        }
        assert!(array(&[1.0f64], &[], None).unwrap().shape().is_empty());
        for missing in [
            array(&[f64::NAN; 2], &[2], None),
            times(&[i64::MIN; 2], &[2]),
        ] {
            let coord = missing.unwrap();
            assert_eq!(coord.shape(), [2]);
            assert!(coord.numeric().unwrap().is_blank());
        }
    }

    #[test]
    fn an_arrays_units_are_spelled_as_dascore_spells_them() {
        for (given, held) in [
            (None, None),
            (Some(""), None),
            (Some("m"), Some("m")),
            (Some("meter"), Some("m")),
        ] {
            let coord = array(&[4i32, 6, 8], &[3], given).unwrap();
            assert_eq!(coord.units().map(|u| &**u), held);
        }
    }

    #[test]
    fn managers_of_one_moved_label_differ() {
        let of = |values: &[f64]| alone(array(values, &[3], None).unwrap());
        let held = of(&[0.0, 1.0, 5.0]);
        assert!(same_coords(&held, &of(&[0.0, 1.0, 5.0])).unwrap());
        assert!(same_coords(&held, &of(&[0.0, 1.0, 5.0 + 1e-12])).unwrap());
        assert!(!same_coords(&held, &of(&[0.0, 1.1, 5.0])).unwrap());
        let more = |name| {
            let x = array(&[0.0, 1.0, 5.0], &[3], None).unwrap();
            let tag = labels(&["A", "B", "C"]).unwrap();
            manager(&["x"], vec![("x", None, x), (name, Some("x"), tag)]).unwrap()
        };
        assert!(!same_coords(&held, &more("tag")).unwrap());
        assert!(same_coords(&held, &more("_tag")).unwrap());
    }

    #[test]
    fn an_array_of_another_shape_is_refused() {
        let out = array(&[0i64; 3], &[2, 2], None);
        assert!(matches!(out, Err(Error::Shape { .. })), "{out:?}");
        for shape in [[usize::MAX, 2, 0], [0, usize::MAX, 2]] {
            assert!(array::<i64>(&[], &shape, None).is_err(), "{shape:?}");
        }
    }

    #[test]
    fn labels_ride_a_dimension() {
        let cm = manager(
            &["channel", "time"],
            vec![
                ("channel", None, range(0i64, 1, 2, None).unwrap()),
                (
                    "time",
                    None,
                    exact_time(0, Ratio::from(10_000_000), 5).unwrap(),
                ),
                ("station", Some("channel"), labels(&["A", "BB"]).unwrap()),
            ],
        )
        .unwrap();
        assert_eq!(cm.shape().unwrap(), [2, 5]);
        assert_eq!(cm.riders("channel"), ["station"]);
    }

    #[test]
    fn coordinates_read_in_plain_types() {
        let cm = manager(
            &["channel", "time"],
            vec![
                ("channel", None, range(0.5, 0.25, 2, Some("m")).unwrap()),
                ("time", None, exact_time(7, Ratio::from(10), 3).unwrap()),
                ("station", Some("channel"), labels(&["A", "BB"]).unwrap()),
            ],
        )
        .unwrap();
        let all: Vec<_> = coordinates(&cm)
            .map(|c| (c.name(), c.dims(), c.kind()))
            .collect();
        assert_eq!(
            all,
            [
                ("channel", &["channel".to_string()][..], LabelKind::Float),
                ("time", &["time".to_string()][..], LabelKind::Time),
                ("station", &["channel".to_string()][..], LabelKind::Text),
            ]
        );
        let channel = coordinate(&cm, "channel").unwrap();
        assert_eq!((channel.units(), channel.len()), (Some("m"), 2));
        assert_eq!(channel.start().unwrap(), Some(Label::Float(0.5)));
        assert_eq!(channel.step().unwrap(), Some(Label::Float(0.25)));
        assert_eq!(
            channel.labels().unwrap(),
            Some(Labels::Float(vec![0.5, 0.75]))
        );
        let time = coordinate(&cm, "time").unwrap();
        assert_eq!(time.start().unwrap(), Some(Label::Time(7)));
        assert_eq!(time.step().unwrap(), Some(Label::Duration(10)));
        assert_eq!(time.labels().unwrap(), Some(Labels::Time(vec![7, 17, 27])));
        let station = coordinate(&cm, "station").unwrap();
        assert_eq!(station.start().unwrap(), Some(Label::Text("A".into())));
        assert_eq!(station.step().unwrap(), None);
        let texts = Labels::Text(vec!["A".into(), "BB".into()]);
        assert_eq!(station.labels().unwrap(), Some(texts));
        let unknown = coordinate(&cm, "depth").unwrap_err();
        assert_eq!(unknown.kind(), Some(Kind::Coord));
    }

    #[test]
    fn labels_of_another_length_are_refused() {
        let out = manager(
            &["channel"],
            vec![
                ("channel", None, range(0i64, 1, 2, None).unwrap()),
                ("station", Some("channel"), labels(&["A"]).unwrap()),
            ],
        );
        assert!(out.is_err());
    }
}
