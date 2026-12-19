//! Selecting by value: each queried coordinate's own selection, applied to
//! the manager as dascore's `CoordManager.select_indexers` applies it, and
//! the positions the data takes on each axis. Marked to move into the core
//! with the rest of select (`manager::query`).

use dasrust_core::coords::Coord;
use dasrust_core::coords::index::{self, Span};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::select::{self as coord_select, Bound, Chosen, Indexer as Picked};
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::index::Key;
use dasrust_core::manager::select::{apply, groups};
use dasrust_core::values::{DType, Num};

use crate::coords::MAX_INDEX_RUNS;
use crate::error::{Error, Result};

/// One end of a range of values: open, or a value of the coordinate's kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    Open,
    /// Nanoseconds since the epoch, for times.
    Time(i64),
    /// Nanoseconds, for durations.
    Duration(i64),
    Int(i64),
    Float(f64),
}

/// The values from `start` to `stop`, both kept, as dascore's
/// `select(name=(start, stop))` reads them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub start: End,
    pub stop: End,
}

impl Range {
    pub fn new(start: End, stop: End) -> Range {
        Range { start, stop }
    }

    /// The times from `start_ns` to `stop_ns` after the epoch.
    pub fn times(start_ns: i64, stop_ns: i64) -> Range {
        Range::new(End::Time(start_ns), End::Time(stop_ns))
    }
}

/// The samples a selection keeps along one axis of the data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Indexer {
    /// Samples `start..stop`.
    Span(std::ops::Range<usize>),
    /// Samples at these positions, in this order.
    Positions(Vec<usize>),
}

impl Indexer {
    /// This indexer taken again by `then`, on the samples it kept.
    fn then(&self, then: &Indexer) -> Indexer {
        match (self, then) {
            (Indexer::Span(a), Indexer::Span(b)) => {
                Indexer::Span(a.start + b.start..a.start + b.end)
            }
            (Indexer::Span(a), Indexer::Positions(p)) => {
                Indexer::Positions(p.iter().map(|i| a.start + i).collect())
            }
            (Indexer::Positions(p), Indexer::Span(b)) => Indexer::Positions(p[b.clone()].to_vec()),
            (Indexer::Positions(p), Indexer::Positions(q)) => {
                Indexer::Positions(q.iter().map(|&i| p[i]).collect())
            }
        }
    }
}

/// The manager `queries` select, and on each of its dimensions the samples
/// they keep, counted on the manager given; a name no coordinate has is
/// ignored, as dascore ignores it, and a name given twice takes its last
/// range. Ranges select on numeric coordinates of one dimension.
pub fn select_indexers(
    cm: &CoordManager,
    queries: &[(&str, Range)],
) -> Result<(CoordManager, Vec<Indexer>)> {
    let names: Vec<String> = queries.iter().map(|(n, _)| n.to_string()).collect();
    let range_of = |name: &str| queries.iter().rev().find(|(n, _)| *n == name).map(|q| q.1);
    let mut out: Vec<Indexer> = (cm.shape()?.iter()).map(|&n| Indexer::Span(0..n)).collect();
    let mut cm = cm.clone();
    for group in groups(&cm, &names) {
        let (mut chosen, mut keys) = (vec![], vec![]);
        for name in &group {
            let entry = cm.require(name)?;
            let range = range_of(name).expect("a queried name");
            let (coord, picked) = selected(name, &entry.coord, range)?;
            chosen.push((name.clone(), coord));
            let Some(dim) = entry.dims.first() else {
                continue;
            };
            let axis = cm.axis(dim)?;
            let length = cm.coord(dim)?.length()?;
            let (key, kept) = key_of(picked, length)?;
            // ranges remove no axis, so the manager's axes stay the given's
            out[axis] = out[axis].then(&kept);
            keys.push((dim.clone(), key));
        }
        cm = apply(&cm, chosen, &keys, false, MAX_INDEX_RUNS)?;
    }
    Ok((cm, out))
}

/// A coordinate's own selection of a range: the coordinate it keeps, and
/// what the data takes along its dimension.
fn selected(name: &str, coord: &Coord, range: Range) -> Result<(Coord, Picked)> {
    let Coord::Numeric(c) = coord else {
        let msg = format!("{name} holds text, which a range does not select.");
        return Err(Error::Select(msg));
    };
    if c.ndim() != 1 {
        let msg = format!(
            "Only 1 dimensional coordinates can be used for selection; {name} has {} dimensions.",
            c.ndim()
        );
        return Err(Error::Select(msg));
    }
    let bounds = (bound(c, range.start)?, bound(c, range.stop)?);
    let (chosen, picked) = coord_select::select_range(c, bounds, false, None)?;
    let kept = match (chosen, &picked) {
        (Chosen::Same, _) => coord.clone(),
        (Chosen::Empty, _) => Coord::Numeric(index::empty(c, None)?),
        (Chosen::Index, Picked::Slice(s)) => Coord::Numeric(index::sliced(c, *s)?),
        (Chosen::Index, Picked::Positions(p)) => {
            let taken = index::take(c, p, MAX_INDEX_RUNS)?;
            Coord::Numeric(taken.expect("positions a selection gives lie in the coordinate"))
        }
        (Chosen::Index, Picked::Mask(_)) => unreachable!("a 1-D coordinate selects positions"),
    };
    Ok((kept, picked))
}

/// An end as the engine reads it, refused where its kind is not the
/// coordinate's: times select times, durations durations, numbers numbers.
fn bound(coord: &NumericCoord, end: End) -> Result<Bound> {
    let time = match coord.num_dtype() {
        DType::Time(t) => Some(t.delta),
        _ => None,
    };
    let value = match (end, time) {
        (End::Open, _) => return Ok(Bound::Open),
        (End::Time(ns), Some(false)) => Num::ns(ns, false),
        (End::Duration(ns), Some(true)) => Num::ns(ns, true),
        (End::Int(i), None) => Num::PyInt(i.into()),
        (End::Float(x), None) => Num::PyFloat(x),
        (end, _) => {
            let held = coord.dtype.name();
            let msg = format!("A range end of {end:?} does not select labels of {held}.");
            return Err(Error::Select(msg));
        }
    };
    Ok(Bound::Value(value))
}

/// The key the manager indexes a dimension of `length` by, and the samples
/// it keeps.
fn key_of(picked: Picked, length: usize) -> Result<(Key, Indexer)> {
    Ok(match picked {
        Picked::Slice(s) => {
            let span = Span::of_slice(length, s.start, s.stop, s.step)?;
            let (start, stop) = (span.start as usize, span.stop.max(span.start) as usize);
            (Key::Slice(s), Indexer::Span(start..stop))
        }
        Picked::Positions(p) => {
            let kept = p.iter().map(|&i| i as usize).collect();
            (Key::Positions(p), Indexer::Positions(kept))
        }
        Picked::Mask(_) => unreachable!("a 1-D coordinate selects positions"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::{exact_time, labels, manager, range};
    use num_rational::Ratio;

    const T0: i64 = 1_700_000_000_000_000_000;
    const MS: i64 = 1_000_000;

    /// Ten times 10 ms apart from `T0`, a sample count riding them.
    fn timed() -> CoordManager {
        let time = exact_time(T0, Ratio::from(10_000_000), 10).unwrap();
        let sample = range(0i64, 1, 10, None).unwrap();
        manager(
            &["time"],
            vec![("time", None, time), ("sample", Some("time"), sample)],
        )
        .unwrap()
    }

    fn span(cm: &CoordManager, queries: &[(&str, Range)]) -> std::ops::Range<usize> {
        let (_, indexers) = select_indexers(cm, queries).unwrap();
        let [Indexer::Span(span)] = &indexers[..] else {
            panic!("one span");
        };
        span.clone()
    }

    fn times(start_ms: i64, stop_ms: i64) -> Range {
        Range::times(T0 + start_ms * MS, T0 + stop_ms * MS)
    }

    #[test]
    fn open_ends_keep_the_coordinates_ends() {
        let cm = timed();
        let open = Range::new(End::Open, End::Open);
        assert_eq!(span(&cm, &[("time", open)]), 0..10);
        let after = Range::new(End::Time(T0 + 15 * MS), End::Open);
        assert_eq!(span(&cm, &[("time", after)]), 2..10);
        let before = Range::new(End::Open, End::Time(T0 + 35 * MS));
        assert_eq!(span(&cm, &[("time", before)]), 0..4);
    }

    #[test]
    fn labels_on_the_bounds_are_kept() {
        let cm = timed();
        let (out, _) = select_indexers(&cm, &[("time", times(20, 40))]).unwrap();
        assert_eq!(span(&cm, &[("time", times(20, 40))]), 2..5);
        let time = out.coord("time").unwrap();
        let ends = (time.min().unwrap(), time.numeric().unwrap().max().unwrap());
        assert_eq!(ends.0.and_then(|n| n.ns_ticks()), Some(T0 + 20 * MS));
        assert_eq!(ends.1.ns_ticks(), Some(T0 + 40 * MS));
        assert_eq!(out.coord("sample").unwrap().shape(), [3]);
    }

    #[test]
    fn bounds_given_in_reverse_are_put_in_order() {
        let cm = timed();
        assert_eq!(span(&cm, &[("time", times(40, 20))]), 2..5);
    }

    #[test]
    fn a_range_missing_every_label_keeps_none() {
        let cm = timed();
        for (start, stop) in [(100, 200), (-50, -10), (21, 29)] {
            let (out, indexers) = select_indexers(&cm, &[("time", times(start, stop))]).unwrap();
            let [Indexer::Span(span)] = &indexers[..] else {
                panic!("one span");
            };
            assert!(span.is_empty(), "{start}..{stop} keeps {span:?}");
            assert_eq!(out.shape().unwrap(), [0]);
        }
    }

    #[test]
    fn an_exact_grid_selects_by_its_floored_labels() {
        // labels 0, 333_333_333, 666_666_666 and 1_000_000_000
        let time = exact_time(0, Ratio::new(1_000_000_000, 3), 4).unwrap();
        let cm = manager(&["time"], vec![("time", None, time)]).unwrap();
        assert_eq!(
            span(&cm, &[("time", Range::times(333_333_333, 666_666_666))]),
            1..3
        );
        assert_eq!(
            span(&cm, &[("time", Range::times(333_333_334, 666_666_666))]),
            2..3
        );
        assert_eq!(span(&cm, &[("time", Range::times(0, 999_999_999))]), 0..3);
    }

    #[test]
    fn two_coordinates_of_one_dimension_select_in_turn() {
        let cm = timed();
        let sample = Range::new(End::Int(3), End::Int(8));
        let queries = [("sample", sample), ("time", times(50, 100))];
        assert_eq!(span(&cm, &queries), 5..9);
    }

    #[test]
    fn each_dimension_takes_its_own_span() {
        let cm = manager(
            &["channel", "time"],
            vec![
                ("channel", None, range(0.0, 2.5, 4, Some("m")).unwrap()),
                (
                    "time",
                    None,
                    exact_time(T0, Ratio::from(10_000_000), 10).unwrap(),
                ),
            ],
        )
        .unwrap();
        let channel = Range::new(End::Float(2.5), End::Int(5));
        let queries = [("time", times(30, 60)), ("channel", channel)];
        let (out, indexers) = select_indexers(&cm, &queries).unwrap();
        assert_eq!(indexers, [Indexer::Span(1..3), Indexer::Span(3..7)]);
        assert_eq!(out.shape().unwrap(), [2, 4]);
    }

    #[test]
    fn a_name_without_a_coordinate_is_ignored() {
        let cm = timed();
        assert_eq!(span(&cm, &[("depth", times(0, 10))]), 0..10);
    }

    #[test]
    fn a_range_of_another_kind_is_refused() {
        let cm = timed();
        let floats = Range::new(End::Float(0.0), End::Float(1.0));
        let out = select_indexers(&cm, &[("time", floats)]);
        assert!(matches!(out, Err(Error::Select(_))));
    }

    #[test]
    fn text_is_not_selected_by_a_range() {
        let cm = manager(
            &["channel"],
            vec![
                ("channel", None, range(0i64, 1, 2, None).unwrap()),
                ("station", Some("channel"), labels(&["A", "B"]).unwrap()),
            ],
        )
        .unwrap();
        let ints = Range::new(End::Int(0), End::Int(1));
        assert!(matches!(
            select_indexers(&cm, &[("station", ints)]),
            Err(Error::Select(_))
        ));
    }

    #[test]
    fn spans_and_positions_compose() {
        let span = Indexer::Span(2..8);
        assert_eq!(span.then(&Indexer::Span(1..3)), Indexer::Span(3..5));
        assert_eq!(
            span.then(&Indexer::Positions(vec![4, 0])),
            Indexer::Positions(vec![6, 2])
        );
        let taken = Indexer::Positions(vec![5, 1, 3]);
        assert_eq!(
            taken.then(&Indexer::Span(1..3)),
            Indexer::Positions(vec![1, 3])
        );
        assert_eq!(
            taken.then(&Indexer::Positions(vec![2, 0])),
            Indexer::Positions(vec![3, 5])
        );
    }
}
