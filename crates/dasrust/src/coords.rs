//! Coordinates as a caller states them, and the manager holding a patch's:
//! an exact time grid, evenly spaced numbers, text labels.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::build::{self, Step};
use dasrust_core::coords::string::StringCoord;
use dasrust_core::err;
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::build::of_coords;
use dasrust_core::values::tolerance::NS_PER_S;
use dasrust_core::values::{Frac, Num};
use num_rational::Ratio;

use crate::error::Result;

/// The most runs a coordinate keeps as runs: dascore's default
/// `max_index_runs`.
pub const MAX_INDEX_RUNS: usize = 256;

mod sealed {
    pub trait Sealed {}
}

/// A number evenly spaced labels are counted in.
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
    let units = units.map(Arc::from);
    Ok(build::sampled(
        start.num(),
        Step::Num(step.num()),
        count,
        units,
    )?)
}

/// Text labels, as numpy holds a tuple of them.
pub fn labels<S: AsRef<str>>(labels: &[S]) -> Result<Coord> {
    Ok(Coord::Text(Arc::new(StringCoord::of_labels(labels)?)))
}

/// The coordinates of data of `dims`: each `(name, on, coord)` along the
/// dimension `on` names, or a dimension itself where `on` is None, checked
/// as dascore checks a manager.
pub fn manager(dims: &[&str], coords: Vec<(&str, Option<&str>, Coord)>) -> Result<CoordManager> {
    Ok(of_coords(coords, dims, MAX_INDEX_RUNS)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dasrust_core::values::DType;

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
