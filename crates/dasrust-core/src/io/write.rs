//! What the formats' writers share: why a trace was not written, the codes
//! its file names it by, and its evenly spaced times.

use crate::coords::Coord;
use crate::coords::build::{Step, sampled};
use crate::coords::numeric::NumericCoord;
use crate::error::Error;
use crate::values::num::NAT;
use crate::values::text::{pd_time, py_float};
use crate::values::tolerance::NS_PER_S;
use crate::values::{Column, DType, Frac, Num, TimeTy};

/// Why a trace was not written.
#[derive(Debug)]
pub enum Unwritten {
    /// What it was written to failed.
    Io(std::io::Error),
    /// What the format does not hold, and what takes it.
    Refused(String),
}

pub type Result<T> = std::result::Result<T, Unwritten>;

/// A refusal, as a result.
pub fn refused<T>(why: impl Into<String>) -> Result<T> {
    Err(Unwritten::Refused(why.into()))
}

impl From<std::io::Error> for Unwritten {
    fn from(error: std::io::Error) -> Unwritten {
        Unwritten::Io(error)
    }
}

impl From<Error> for Unwritten {
    fn from(error: Error) -> Unwritten {
        Unwritten::Refused(error.message())
    }
}

/// The codes a patch names a trace by, each None where it states none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Codes {
    pub source_id: Option<String>,
    /// Those of `Codes::NAMES`, in that order.
    pub codes: [Option<String>; 4],
}

impl Codes {
    /// The codes a source id is made of, as reads name them.
    pub const NAMES: [&str; 4] = ["network", "station", "location", "channel"];

    /// Each code but the source id, by name.
    pub fn each(&self) -> impl Iterator<Item = (&'static str, Option<&str>)> {
        (Codes::NAMES.into_iter()).zip(self.codes.iter().map(Option::as_deref))
    }

    /// Each code but the source id, empty where none is stated.
    pub fn plain(&self) -> [&str; 4] {
        (self.codes.each_ref()).map(|code| code.as_deref().unwrap_or_default())
    }
}

/// A trace's times: evenly spaced, forward, nanoseconds since the epoch,
/// or from a reference unknown.
pub struct Times<'a> {
    coord: &'a NumericCoord,
    /// The exact spacing in seconds.
    pub step: Frac,
    pub count: usize,
    /// Whether the labels are durations, not times.
    pub relative: bool,
}

impl<'a> Times<'a> {
    pub fn of(coord: &'a Coord) -> Result<Times<'a>> {
        let Some(coord) = coord.numeric() else {
            return refused("its time holds text");
        };
        if !coord.is_time() {
            return refused(format!("its time holds {}, not times", coord.num_dtype()));
        }
        if coord.is_empty() {
            return refused("it holds no samples");
        }
        if coord.is_blank() {
            return refused("its times are not known");
        }
        let dtype = coord.num_dtype();
        // labels of a coarser unit are cut to it, off the grid they state
        let fine = matches!(dtype, DType::Time(ty) if *ty == TimeTy::ns(ty.delta));
        let even = fine && coord.evenly_sampled();
        let stated = even.then(|| coord.step_exact()).flatten();
        let step = match stated {
            Some(step) => step,
            None => spacing(&nanoseconds(coord.labels()?)?)?,
        };
        let times = Times {
            coord,
            step,
            count: coord.size(),
            relative: matches!(dtype, DType::Time(ty) if ty.delta),
        };
        if step.num <= 0 {
            return refused(match times.count {
                1 => "its one sample states no step forward in time",
                _ => "its time does not run forward",
            });
        }
        Ok(times)
    }

    /// The labels of the samples `from..to`.
    pub fn labels(&self, from: usize, to: usize) -> Result<Vec<i64>> {
        let at: Vec<i64> = (from as i64..to as i64).collect();
        nanoseconds(&self.coord.index_values(&at)?)
    }

    /// The label of one sample.
    pub fn at(&self, sample: usize) -> Result<i64> {
        Ok(self.labels(sample, sample + 1)?[0])
    }

    /// A label as a message shows it.
    pub fn shown(&self, ns: i64) -> String {
        pd_time(ns, self.relative)
    }

    /// How many samples `step` apart, from `off` nanoseconds beside where as
    /// many of these start, are each as near them as they must be.
    pub fn in_place(&self, step: Frac, off: u64, room: Room) -> usize {
        let left = room.of(self.step) - off as f64;
        let drift = (step.to_f64() - self.step.to_f64()).abs() * NS_PER_S as f64;
        if left < 0.0 {
            0
        } else if drift * (self.count - 1) as f64 <= left {
            self.count
        } else {
            1 + (left / drift) as usize
        }
    }
}

/// How far from its time a sample may be written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Room {
    /// A hundredth of a step, or a microsecond where that is more.
    Near,
    /// A fifth of a step, which the reader leaves a drifting clock, or a
    /// microsecond where that is more.
    Drift,
    /// Half a step, where times are rounded.
    Half,
}

impl Room {
    /// The one asked for: `Half` where times are rounded, else `Near`.
    pub fn asked(rounded: bool) -> Room {
        match rounded {
            true => Room::Half,
            false => Room::Near,
        }
    }

    /// It in nanoseconds, at a step in seconds.
    pub fn of(self, step: Frac) -> f64 {
        // the whole nanoseconds of half a step stay whole
        let step = step.num as f64 * NS_PER_S as f64 / step.den as f64;
        let part = match self {
            Room::Near => step / 100.0,
            Room::Drift => step / 5.0,
            Room::Half => step / 2.0,
        };
        part.max(1e3).min(step / 2.0)
    }
}

/// Refuse times a reader would not give: of `count` samples `step` seconds
/// apart from `start`, where the grid counting them has no room.
pub fn check_read(start: i64, step: Frac, count: usize, relative: bool) -> Result<()> {
    match sampled(Num::ns(start, relative), Step::Frac(step), count, None) {
        Ok(_) => Ok(()),
        Err(_) => refused(format!(
            "its {count} samples {} s apart from {} would not be read back: they run past the \
             times held, or the step has too many digits to count so many exactly; shorter \
             stretches, each in a file of its own, may",
            seconds(step),
            pd_time(start, relative)
        )),
    }
}

/// Labels as nanoseconds, refused where one is none an i64 holds.
fn nanoseconds(labels: &Column) -> Result<Vec<i64>> {
    let ns = |label: Num| label.ns_ticks().filter(|ns| *ns != NAT);
    match labels.nums().map(ns).collect() {
        Some(ns) => Ok(ns),
        None => refused("its time holds a label past the nanoseconds held, or none"),
    }
}

/// The spacing in seconds of labels on no grid, where they are as far
/// apart each.
fn spacing(labels: &[i64]) -> Result<Frac> {
    let step = |pair: &[i64]| i128::from(pair[1]) - i128::from(pair[0]);
    let Some(first) = labels.windows(2).next().map(step) else {
        return refused("its one sample states no step");
    };
    match labels.windows(2).position(|pair| step(pair) != first) {
        None => Ok(Frac::new(first, NS_PER_S)),
        Some(at) => refused(format!(
            "its time is not evenly sampled: sample {} comes {} s after sample {at}, where the \
             first two are {} s apart; write each even stretch on its own",
            at + 1,
            seconds(Frac::new(step(&labels[at..]), NS_PER_S)),
            seconds(Frac::new(first, NS_PER_S)),
        )),
    }
}

/// A fraction of seconds, or of Hz, as a message shows it.
pub fn seconds(value: Frac) -> String {
    py_float(value.to_f64())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::build::labelled;

    fn why<T>(out: Result<T>) -> String {
        match out {
            Err(Unwritten::Refused(why)) => why,
            Err(Unwritten::Io(e)) => panic!("{e}"),
            Ok(_) => panic!("written"),
        }
    }

    fn times(labels: Vec<i64>) -> Coord {
        labelled(&Column::times(labels, TimeTy::ns(false)), None, 256).unwrap()
    }

    #[test]
    fn labels_come_from_the_grid() {
        let third = Step::Frac(Frac::new(1, 3));
        let coord = sampled(Num::ns(10, false), third, 4, None).unwrap();
        let times = Times::of(&coord).unwrap();
        assert_eq!((times.step, times.count), (Frac::new(1, 3), 4));
        assert_eq!(times.labels(1, 3).unwrap(), [333_333_343, 666_666_676]);
        assert_eq!(times.at(3).unwrap(), 1_000_000_010);
        for (step, off, room, kept) in [
            (Frac::new(1, 3), 100_000_000, Room::Half, 4),
            (Frac::new(1, 3), 200_000_000, Room::Half, 0),
            (Frac::new(9, 20), 0, Room::Half, 2),
            (Frac::new(1, 3), 3_300_000, Room::Near, 4),
            (Frac::new(1, 3), 3_400_000, Room::Near, 0),
            (Frac::new(1001, 3000), 0, Room::Near, 4),
            (Frac::new(1002, 3000), 1_900_000, Room::Near, 3),
            (Frac::new(1002, 3000), 64_800_000, Room::Drift, 4),
            (Frac::new(1002, 3000), 65_500_000, Room::Drift, 2),
        ] {
            assert_eq!(times.in_place(step, off, room), kept, "{step:?} {off}");
        }
        let rooms =
            [(1, 10), (1, 20_000), (1, 1_000_000)].map(|(n, d)| Room::Near.of(Frac::new(n, d)));
        assert_eq!(rooms, [1e6, 1e3, 5e2]);
    }

    #[test]
    fn times_off_a_grid_say_where() {
        let uneven = times(vec![0, 1_000_000_000, 2_000_000_000, 5_000_000_000]);
        let shown = why(Times::of(&uneven));
        assert!(
            shown.contains("sample 3 comes 3.0 s after sample 2"),
            "{shown}"
        );
        let back = times(vec![2_000_000_000, 1_000_000_000]);
        assert_eq!(why(Times::of(&back)), "its time does not run forward");
        let floats = labelled(&Column::f64s(vec![0.0, 1.0]), None, 256).unwrap();
        assert_eq!(why(Times::of(&floats)), "its time holds float64, not times");
    }
}
