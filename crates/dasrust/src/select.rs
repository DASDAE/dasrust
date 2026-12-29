//! Selecting by value or by sample: each queried coordinate's own
//! selection, applied to the manager as dascore's
//! `CoordManager.select_indexers` applies it, and the samples the data
//! takes on each axis. Marked to move into the core with the rest of select
//! (`manager::query`) once A2 merges; the glob is the core's SQLite matcher,
//! which A2 puts behind its `index` feature.

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::coords::index::{self, Slice, Span};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::select::{self as coord_select, Bound, Chosen, Indexer as Picked};
use dasrust_core::coords::string::StringCoord;
use dasrust_core::error::{Arg, Error as CoreError, Kind};
use dasrust_core::manager::CoordManager;
use dasrust_core::manager::index::{Item, Key, index_coord};
use dasrust_core::manager::select::{apply, check_relative, groups};
use dasrust_core::values::glob::Glob;
use dasrust_core::values::listed::listed;
use dasrust_core::values::text::py_repr;
use dasrust_core::values::{Column, DType, Num};

use crate::attrs::Value;
use crate::coords::{Labels, MAX_INDEX_RUNS, column};
use crate::error::{Error, Result};

/// One end of a range of values: open, or a value of the coordinate's kind.
///
/// This enum, as the API's others, may gain variants: a match on it takes a
/// `_` arm.
///
/// ```compile_fail
/// fn open(end: dasrust::End) -> bool {
///     use dasrust::End::*;
///     match end {
///         Open => true,
///         Time(_) | Duration(_) | Int(_) | Float(_) => false,
///     }
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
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
#[non_exhaustive]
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

/// What a selection asks of one coordinate's labels.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Query {
    /// Numbers or times within a range.
    Range(Range),
    /// Text labels equal to this one, `*`, `?` and `[` as themselves.
    Equal(String),
    /// Text labels that equal any of these, or that one matches as a pattern
    /// as `Glob` reads one, kept in the coordinate's order.
    In(Vec<String>),
    /// Text labels a Unix-style pattern matches: `*` any run, `?` any one
    /// character, `[...]` one of a set, and `[!...]` or `[^...]` one outside
    /// it, matched as SQLite's GLOB matches (`docs/deviations.md`, "Globs
    /// read labels as SQLite's GLOB does"). A pattern without `*`, `?` or
    /// `[` matches its own text.
    Glob(String),
    /// A spool's attrs equal to this value, of any kind, or to one of a
    /// list's, its text as `In` reads it; null selects every patch. A
    /// patch's coordinates refuse it.
    Value(Value),
    /// The labels equal to one of these, in the coordinate's order, text as
    /// `In` reads it; or of bools, the labels where one is true, which
    /// takes as many as the coordinate has: what dascore reads an array as.
    Labels(Labels),
}

impl From<Range> for Query {
    fn from(range: Range) -> Query {
        Query::Range(range)
    }
}

/// Samples along a coordinate's dimension, as `select(..., samples=True)`
/// reads them: a range from `start` up to `stop`, counted as a Python
/// slice counts them (an end of None open, a negative one counted back
/// from the end), as dascore reads a tuple; the one sample at an index, a
/// negative one counted from the end, as dascore reads an int; or the
/// samples at any of these positions, counted from the start and kept in
/// the coordinate's order, as dascore reads an array of ints.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Samples {
    Range(Option<i64>, Option<i64>),
    At(i64),
    Positions(Vec<i64>),
}

/// The samples a selection keeps along one axis of the data.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Indexer {
    /// Samples `start..stop`.
    Span(std::ops::Range<usize>),
    /// Samples at these positions, in this order.
    Positions(Vec<usize>),
}

impl Indexer {
    /// This indexer taken again by `then`, on the samples it kept; a span
    /// keeping none is `0..0`, as `compose_indexers` gives it.
    pub(crate) fn then(&self, then: &Indexer) -> Indexer {
        match (self, then) {
            (Indexer::Span(_), Indexer::Span(b)) if b.is_empty() => Indexer::Span(0..0),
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

    /// The samples as one run, where they are one, in order.
    pub(crate) fn run(&self) -> Option<std::ops::Range<usize>> {
        match self {
            Indexer::Span(span) => Some(span.clone()),
            Indexer::Positions(p) => {
                let first = p.first().copied().unwrap_or(0);
                let ordered = p.iter().enumerate().all(|(k, &i)| i == first + k);
                ordered.then(|| first..first + p.len())
            }
        }
    }
}

/// What one coordinate is asked: values, or samples.
#[derive(Clone, Copy, Debug)]
enum Asked<'a> {
    Value(&'a Query),
    Samples(&'a Samples),
}

/// The manager `queries` select, and on each of its dimensions the samples
/// they keep, counted on the manager given; a name no coordinate has is
/// ignored, as dascore's manager ignores it, and a name given twice takes
/// its last query.
pub fn select_indexers(
    cm: &CoordManager,
    queries: &[(&str, Query)],
) -> Result<(CoordManager, Vec<Indexer>)> {
    let asked: Vec<(&str, Asked<'_>)> = (queries.iter())
        .map(|(name, query)| (*name, Asked::Value(query)))
        .collect();
    selection(cm, &asked)
}

/// As `select_indexers`, by samples (`select_indexers(samples=True)`):
/// two coordinates of one dimension are refused, as dascore refuses them.
pub fn iselect_indexers(
    cm: &CoordManager,
    queries: &[(&str, Samples)],
) -> Result<(CoordManager, Vec<Indexer>)> {
    let asked: Vec<(&str, Asked<'_>)> = (queries.iter())
        .map(|(name, samples)| (*name, Asked::Samples(samples)))
        .collect();
    let names = distinct(&asked);
    if check_relative(cm, &names, |_| true).is_err() {
        let shown: Vec<String> = (names.iter())
            .map(|n| format!("{}: {}", py_repr(n), samples_repr(last(&asked, n))))
            .collect();
        let message = format!(
            "Cannot use {{{}}} for query; some coords share a dimension.",
            shown.join(", ")
        );
        return Err(Error::select(Kind::Coord, message));
    }
    selection(cm, &asked)
}

fn selection(
    cm: &CoordManager,
    asked: &[(&str, Asked<'_>)],
) -> Result<(CoordManager, Vec<Indexer>)> {
    let names = distinct(asked);
    let given = cm.shape()?;
    let mut out: Vec<Indexer> = given.iter().map(|&n| Indexer::Span(0..n)).collect();
    let mut cm = cm.clone();
    for group in groups(&cm, &names) {
        let (mut chosen, mut keys) = (vec![], vec![]);
        for name in &group {
            let entry = cm.require(name)?;
            one_dimensional(name, &entry.coord)?;
            let dim = entry.dims.first();
            let axis = dim.map(|dim| cm.axis(dim)).transpose()?;
            let left = axis.map(|axis| (given[axis], &out[axis]));
            let (coord, picked) = match last(asked, name) {
                Asked::Value(query) => by_value(name, &entry.coord, query, left)?,
                Asked::Samples(samples) => by_samples(&entry.coord, samples)?,
            };
            chosen.push((name.clone(), coord));
            let Some((dim, axis)) = dim.zip(axis) else {
                continue;
            };
            let length = cm.coord(dim)?.length()?;
            let (key, kept) = key_of(picked, length)?;
            // a selection removes no axis, so the manager's axes stay the given's
            out[axis] = out[axis].then(&kept);
            keys.push((dim.clone(), key));
        }
        cm = apply(&cm, chosen, &keys, false, MAX_INDEX_RUNS)?;
    }
    Ok((cm, out))
}

/// The names asked, each once, in the order first asked.
fn distinct(asked: &[(&str, Asked<'_>)]) -> Vec<String> {
    let mut names: Vec<String> = vec![];
    for (name, _) in asked {
        if !names.iter().any(|n| n == name) {
            names.push(name.to_string());
        }
    }
    names
}

/// The last query of a name asked.
fn last<'a>(asked: &[(&str, Asked<'a>)], name: &str) -> Asked<'a> {
    let found = asked.iter().rev().find(|(n, _)| *n == name);
    found.expect("a name asked").1
}

/// Samples as dascore's message shows the tuple or int naming them.
fn samples_repr(asked: Asked<'_>) -> String {
    let end = |e: Option<i64>| e.map_or("None".to_string(), |i| i.to_string());
    match asked {
        Asked::Samples(Samples::Range(start, stop)) => {
            format!("({}, {})", end(*start), end(*stop))
        }
        Asked::Samples(Samples::At(index)) => index.to_string(),
        Asked::Samples(Samples::Positions(at)) => listed(&Column::i64s(at.clone())),
        Asked::Value(_) => unreachable!("samples asked"),
    }
}

/// Refuse a coordinate of other than one dimension (`_ensure_1d_coord`).
fn one_dimensional(name: &str, coord: &Coord) -> Result<()> {
    let ndim = coord.ndim();
    if ndim == 1 {
        return Ok(());
    }
    let message = format!(
        "Only coordinates of one dimension select, and {name} has {ndim}. Make a mask of it along \
         one dimension, and select that dimension by the mask."
    );
    Err(Error::select(Kind::Coord, message))
}

/// The length a dimension was given with, and the samples of it that the
/// queries asked before left.
type Left<'a> = (usize, &'a Indexer);

/// A coordinate's own selection of a query: the coordinate it keeps, and
/// what the data takes along its dimension, of which earlier ones `left`
/// these samples.
fn by_value(
    name: &str,
    coord: &Coord,
    query: &Query,
    left: Option<Left<'_>>,
) -> Result<(Coord, Picked)> {
    match (coord, query) {
        (_, Query::Value(_)) => Err(Error::select(Kind::Parameter, VALUE)),
        (Coord::Numeric(c), Query::Labels(_)) if c.is_blank() => {
            Err(CoreError::coord(coord_select::BLANK_QUERY).into())
        }
        (_, Query::Labels(Labels::Bool(mask))) => masked(name, coord, mask, left),
        (_, Query::Labels(labels)) if labels.is_empty() => at(coord, vec![]),
        (Coord::Numeric(c), Query::Labels(labels)) => among(name, c, labels),
        (Coord::Numeric(c), Query::Range(range)) => in_range(c, *range),
        (Coord::Text(_), Query::Range(range)) => match (range.start, range.stop) {
            (End::Open, End::Open) => Ok((coord.clone(), Picked::Slice(Slice::new(None, None)))),
            _ => Err(not_by("range selection")),
        },
        (Coord::Text(t), query) => matching(t, query),
        (Coord::Numeric(c), Query::Equal(_) | Query::Glob(_) | Query::In(_)) => {
            // dascore reads a list of two as the ends of a range
            let kind = match query {
                Query::In(labels) if labels.len() == 2 => Kind::Type,
                _ => Kind::Parameter,
            };
            let held = c.dtype.name();
            let message = format!(
                "{name} holds labels of {held}, which text does not select. Ask for a range, or \
                 for labels of that type."
            );
            Err(Error::select(kind, message))
        }
    }
}

/// The refusal of a value of a spool's attrs as a coordinate's query.
const VALUE: &str = "A value selects a spool's attrs; a patch's coordinates take a range or \
    text labels.";

/// The labels of a numeric coordinate within a range.
fn in_range(c: &Arc<NumericCoord>, range: Range) -> Result<(Coord, Picked)> {
    let bounds = (bound(c, range.start)?, bound(c, range.stop)?);
    let (chosen, picked) = coord_select::select_range(c, bounds, false, None)?;
    let kept = match (chosen, &picked) {
        (Chosen::Same, _) => Coord::Numeric(c.clone()),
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

/// The labels where a mask is true (`np.flatnonzero`), which is as long as
/// its coordinate was given, whatever of it is `left`.
fn masked(
    name: &str,
    coord: &Coord,
    mask: &[bool],
    left: Option<Left<'_>>,
) -> Result<(Coord, Picked)> {
    let length = left.map_or_else(|| coord.length(), |(length, _)| Ok(length))?;
    if mask.len() != length {
        let message = format!(
            "The mask has {} values, and {name} has {length} labels.",
            mask.len()
        );
        return Err(Error::select(Kind::Index, message));
    }
    let mask: Vec<bool> = match left {
        None => mask.to_vec(),
        Some((_, Indexer::Span(kept))) => mask[kept.clone()].to_vec(),
        Some((_, Indexer::Positions(kept))) => kept.iter().map(|&i| mask[i]).collect(),
    };
    at(coord, picked_positions(&mask))
}

/// The labels of a numeric coordinate equal to one of these.
fn among(name: &str, c: &Arc<NumericCoord>, labels: &Labels) -> Result<(Coord, Picked)> {
    let values = column(labels)?;
    if kind(&values.dtype()) != kind(c.num_dtype()) {
        let held = c.dtype.name();
        let message = format!("{name} holds labels of {held}, none of which those asked are.");
        return Err(Error::select(Kind::Type, message));
    }
    let (_, picked) = coord_select::select_values(c, &values)?;
    let Picked::Mask(mask) = picked else {
        unreachable!("an array of values selects by a mask")
    };
    at(&Coord::Numeric(c.clone()), picked_positions(&mask))
}

/// The labels at these positions.
fn at(coord: &Coord, positions: Vec<i64>) -> Result<(Coord, Picked)> {
    if let Coord::Numeric(c) = coord
        && !c.is_blank()
        && let Some(taken) = index::take(c, &positions, MAX_INDEX_RUNS)?
    {
        return Ok((Coord::Numeric(taken), Picked::Positions(positions)));
    }
    let key = Item::Tuple(vec![Key::Positions(positions.clone())]);
    let kept = index_coord(coord, &key, MAX_INDEX_RUNS)?;
    Ok((kept, Picked::Positions(positions)))
}

/// The refusal of what does not select labels of text.
fn not_by(selection: &str) -> Error {
    let message = format!(
        "String coordinates do not support {selection}. Ask for a label, a pattern such as \
         \"HH*\", or several labels."
    );
    Error::select(Kind::Coord, message)
}

/// The text labels a query matches (`CoordString.select`), in the
/// coordinate's order.
fn matching(t: &Arc<StringCoord>, query: &Query) -> Result<(Coord, Picked)> {
    let labels = Patterns::of(query).ok_or_else(|| not_by("selection by number"))?;
    at(&Coord::Text(t.clone()), picked_positions(&labels.mask(t)))
}

/// What a text query matches labels by (dascore#1833): labels equal to its
/// text, and patterns, a label matching where any does. A string holding
/// `*`, `?` or `[` is a pattern, any other its own text; an item of a list or
/// an array that is a pattern is its own text besides, and `Equal` is its
/// text whatever it holds.
pub(crate) struct Patterns {
    texts: Vec<String>,
    patterns: Vec<Glob>,
}

impl Patterns {
    /// A text query's labels; None for a range or a value.
    pub(crate) fn of(query: &Query) -> Option<Patterns> {
        let mut labels = Patterns {
            texts: vec![],
            patterns: vec![],
        };
        match query {
            Query::Equal(text) => labels.texts.push(text.clone()),
            Query::Glob(text) => match is_pattern(text) {
                true => labels.patterns.push(Glob::parse(text)),
                false => labels.texts.push(text.clone()),
            },
            Query::In(items) | Query::Labels(Labels::Text(items)) => {
                labels.texts.clone_from(items);
                let globs = items.iter().filter(|text| is_pattern(text));
                labels.patterns.extend(globs.map(|text| Glob::parse(text)));
            }
            Query::Range(_) | Query::Value(_) | Query::Labels(_) => return None,
        }
        Some(labels)
    }

    /// Whether a label matches.
    #[cfg(feature = "spool")]
    pub(crate) fn matches(&self, label: &str) -> bool {
        self.texts.iter().any(|t| t == label) || self.patterns.iter().any(|p| p.matches(label))
    }

    /// Which of a coordinate's labels match.
    pub(crate) fn mask(&self, t: &StringCoord) -> Vec<bool> {
        let probes: Vec<Vec<u8>> = self.texts.iter().map(|l| l.as_bytes().to_vec()).collect();
        t.among(&probes, &self.patterns)
    }
}

/// Whether text is a pattern: it holds one of the characters a glob reads.
pub(crate) fn is_pattern(text: &str) -> bool {
    text.contains(['*', '?', '['])
}

/// The samples of a coordinate a slice or positions take, a text
/// coordinate's too.
fn by_samples(coord: &Coord, samples: &Samples) -> Result<(Coord, Picked)> {
    let slice = match samples {
        Samples::Range(start, stop) => Slice::new(*start, *stop),
        Samples::At(-1) => Slice::new(Some(-1), None),
        Samples::At(index) => Slice::new(Some(*index), index.checked_add(1)),
        Samples::Positions(asked) => {
            let length = coord.length()? as i64;
            let within = |k: &i64| (0..length).contains(k);
            let mut held: Vec<i64> = asked.iter().copied().filter(within).collect();
            held.sort_unstable();
            held.dedup();
            return at(coord, held);
        }
    };
    let kept = index_coord(coord, &Item::Plain(slice), MAX_INDEX_RUNS)?;
    Ok((kept, Picked::Slice(slice)))
}

/// What labels of a dtype are: durations, times (false) or numbers (None).
fn kind(dtype: &DType) -> Option<bool> {
    match dtype {
        DType::Time(t) => Some(t.delta),
        _ => None,
    }
}

/// An end as the engine reads it, refused where its kind is not the
/// coordinate's: times select times, durations durations, numbers numbers.
fn bound(coord: &NumericCoord, end: End) -> Result<Bound> {
    let time = kind(coord.num_dtype());
    let Some(value) = end_num(end) else {
        return Ok(Bound::Open);
    };
    let fits = matches!(
        (end, time),
        (End::Time(_), Some(false))
            | (End::Duration(_), Some(true))
            | (End::Int(_) | End::Float(_), None)
    );
    if !fits {
        let kind = match end {
            End::Duration(_) => Kind::Parameter,
            _ => Kind::Type,
        };
        let (end, held) = (Arg::Num(value).text(false), coord.dtype.name());
        let message = format!("A range end of {end} does not select labels of {held}.");
        return Err(Error::select(kind, message));
    }
    Ok(Bound::Value(value))
}

/// The number an end holds, as a Python caller would pass it.
fn end_num(end: End) -> Option<Num> {
    Some(match end {
        End::Open => return None,
        End::Time(ns) => Num::ns(ns, false),
        End::Duration(ns) => Num::ns(ns, true),
        End::Int(i) => Num::PyInt(i.into()),
        End::Float(x) => Num::PyFloat(x),
    })
}

/// Where a mask is true (`np.flatnonzero`).
fn picked_positions(mask: &[bool]) -> Vec<i64> {
    (mask.iter().enumerate())
        .filter(|(_, kept)| **kept)
        .map(|(i, _)| i as i64)
        .collect()
}

/// The key the manager indexes a dimension of `length` by, and the samples
/// it keeps (`positional_indexer`: a mask is its positions).
fn key_of(picked: Picked, length: usize) -> Result<(Key, Indexer)> {
    let positions = match picked {
        Picked::Slice(s) => {
            let span = Span::of_slice(length, s.start, s.stop, s.step)?;
            let (start, stop) = (span.start as usize, span.stop.max(span.start) as usize);
            return Ok((Key::Slice(s), Indexer::Span(start..stop)));
        }
        Picked::Positions(p) => p,
        Picked::Mask(mask) => picked_positions(&mask),
    };
    let kept = positions.iter().map(|&i| i as usize).collect();
    Ok((Key::Positions(positions), Indexer::Positions(kept)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::{exact_time, labels, manager, range};
    use dasrust_core::coords::build::{self, Snap};
    use dasrust_core::manager::Entry;
    use dasrust_core::values::{IntTy, Store};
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

    /// Four channels with the stations and networks riding them.
    fn stations() -> CoordManager {
        manager(
            &["channel", "time"],
            vec![
                ("channel", None, range(0i64, 1, 4, None).unwrap()),
                (
                    "time",
                    None,
                    exact_time(T0, Ratio::from(i128::from(MS)), 3).unwrap(),
                ),
                (
                    "station",
                    Some("channel"),
                    labels(&["ANMO", "SEP", "ANTO", "SEP"]).unwrap(),
                ),
                (
                    "network",
                    Some("channel"),
                    labels(&["IU", "UW", "IU", "XX"]).unwrap(),
                ),
            ],
        )
        .unwrap()
    }

    fn indexers(cm: &CoordManager, queries: &[(&str, Query)]) -> Vec<Indexer> {
        select_indexers(cm, queries).unwrap().1
    }

    fn span(cm: &CoordManager, queries: &[(&str, Query)]) -> std::ops::Range<usize> {
        let [Indexer::Span(span)] = &indexers(cm, queries)[..] else {
            panic!("one span");
        };
        span.clone()
    }

    fn times(start_ms: i64, stop_ms: i64) -> Query {
        Range::times(T0 + start_ms * MS, T0 + stop_ms * MS).into()
    }

    fn texts(cm: &CoordManager, name: &str) -> Vec<String> {
        let Coord::Text(t) = cm.coord(name).unwrap() else {
            panic!("text labels");
        };
        (0..t.values().len()).map(|i| t.text(i)).collect()
    }

    fn refused(out: Result<(CoordManager, Vec<Indexer>)>) -> Kind {
        match out {
            Err(Error::Select { kind, .. }) => kind,
            other => panic!("a refusal, not {other:?}"),
        }
    }

    #[test]
    fn open_ends_keep_the_coordinates_ends() {
        let cm = timed();
        let open = Range::new(End::Open, End::Open).into();
        assert_eq!(span(&cm, &[("time", open)]), 0..10);
        let after = Range::new(End::Time(T0 + 15 * MS), End::Open).into();
        assert_eq!(span(&cm, &[("time", after)]), 2..10);
        let before = Range::new(End::Open, End::Time(T0 + 35 * MS)).into();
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
        let ns = |a, b| Range::times(a, b).into();
        assert_eq!(span(&cm, &[("time", ns(333_333_333, 666_666_666))]), 1..3);
        assert_eq!(span(&cm, &[("time", ns(333_333_334, 666_666_666))]), 2..3);
        assert_eq!(span(&cm, &[("time", ns(0, 999_999_999))]), 0..3);
    }

    #[test]
    fn two_coordinates_of_one_dimension_select_in_turn() {
        let cm = timed();
        let sample = Range::new(End::Int(3), End::Int(8)).into();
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
        let channel = Range::new(End::Float(2.5), End::Int(5)).into();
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
        let floats = Range::new(End::Float(0.0), End::Float(1.0)).into();
        assert_eq!(
            refused(select_indexers(&cm, &[("time", floats)])),
            Kind::Type
        );
        let durations = Range::new(End::Duration(0), End::Open).into();
        assert_eq!(
            refused(select_indexers(&cm, &[("time", durations)])),
            Kind::Parameter
        );
    }

    /// A coordinate of int64 labels as stated, in the shape given.
    fn ints(values: &[i64], shape: Vec<usize>) -> Coord {
        let bytes = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let store = Store::new(DType::Int(IntTy::I64), false, shape, bytes);
        let coord = build::from_data(Arc::new(store), None, Snap::Exact, None, None, 256);
        Coord::Numeric(coord.unwrap())
    }

    #[test]
    fn unordered_labels_give_their_positions() {
        let cm = manager(
            &["depth"],
            vec![("depth", None, ints(&[3, 0, 2, 1], vec![4]))],
        )
        .unwrap();
        let ints = |a, b| Range::new(End::Int(a), End::Int(b)).into();
        let (out, indexers) = select_indexers(&cm, &[("depth", ints(1, 2))]).unwrap();
        assert_eq!(indexers, [Indexer::Positions(vec![2, 3])]);
        assert_eq!(out.coord("depth").unwrap().labels().unwrap().len(), 2);
        let (out, indexers) = select_indexers(&cm, &[("depth", ints(7, 9))]).unwrap();
        assert_eq!(indexers, [Indexer::Positions(vec![])]);
        assert_eq!(out.shape().unwrap(), [0]);
    }

    #[test]
    fn text_equal_to_a_label_keeps_its_channels() {
        let cm = stations();
        let queries = [("station", Query::Equal("SEP".into()))];
        let (out, indexers) = select_indexers(&cm, &queries).unwrap();
        assert_eq!(indexers[0], Indexer::Positions(vec![1, 3]));
        assert_eq!(indexers[1], Indexer::Span(0..3));
        assert_eq!(texts(&out, "network"), ["UW", "XX"]);
        assert_eq!(texts(&out, "station"), ["SEP", "SEP"]);
        assert_eq!(out.shape().unwrap(), [2, 3]);
    }

    #[test]
    fn membership_keeps_the_coordinates_order() {
        let cm = stations();
        let wanted = Query::In(vec!["XX".into(), "IU".into(), "nope".into()]);
        let (out, indexers) = select_indexers(&cm, &[("network", wanted)]).unwrap();
        assert_eq!(indexers[0], Indexer::Positions(vec![0, 2, 3]));
        assert_eq!(texts(&out, "station"), ["ANMO", "ANTO", "SEP"]);
    }

    #[test]
    fn a_glob_matches_as_sqlite_matches() {
        let cm = stations();
        let glob = |g: &str| indexers(&cm, &[("station", Query::Glob(g.into()))])[0].clone();
        assert_eq!(glob("AN*"), Indexer::Positions(vec![0, 2]));
        assert_eq!(glob("S?P"), Indexer::Positions(vec![1, 3]));
        assert_eq!(glob("[A]*"), Indexer::Positions(vec![0, 2]));
        assert_eq!(glob("an*"), Indexer::Positions(vec![]));
        // a set opened by `!` is one outside it, as by `^`
        assert_eq!(glob("[!A]*"), Indexer::Positions(vec![1, 3]));
        assert_eq!(glob("[^A]*"), Indexer::Positions(vec![1, 3]));
    }

    #[test]
    fn membership_matches_by_patterns() {
        let cm = stations();
        let any = |items: &[&str]| {
            let items = items.iter().map(|s| s.to_string()).collect();
            indexers(&cm, &[("station", Query::In(items))])[0].clone()
        };
        // ANMO SEP ANTO SEP: any item matching keeps a channel
        assert_eq!(any(&["ANMO", "S*"]), Indexer::Positions(vec![0, 1, 3]));
        assert_eq!(any(&["AN*"]), Indexer::Positions(vec![0, 2]));
        assert_eq!(any(&["[!A]*", "ANTO"]), Indexer::Positions(vec![1, 2, 3]));
        // text without a pattern's characters is itself; Equal is always
        let equal = Query::Equal("AN*".into());
        assert_eq!(
            indexers(&cm, &[("station", equal)])[0],
            Indexer::Positions(vec![])
        );
    }

    #[test]
    fn text_matching_nothing_keeps_no_channel() {
        let cm = stations();
        let (out, _) = select_indexers(&cm, &[("station", Query::Equal("X".into()))]).unwrap();
        assert_eq!(out.shape().unwrap(), [0, 3]);
        assert!(texts(&out, "network").is_empty());
    }

    #[test]
    fn a_text_dimension_selects_itself() {
        let cm = manager(
            &["station"],
            vec![("station", None, labels(&["B", "A", "B"]).unwrap())],
        )
        .unwrap();
        let (out, indexers) =
            select_indexers(&cm, &[("station", Query::Equal("B".into()))]).unwrap();
        assert_eq!(indexers, [Indexer::Positions(vec![0, 2])]);
        assert_eq!(texts(&out, "station"), ["B", "B"]);
    }

    #[test]
    fn text_and_numbers_each_refuse_the_others_queries() {
        let cm = stations();
        let ints = Range::new(End::Int(0), End::Int(1)).into();
        assert_eq!(
            refused(select_indexers(&cm, &[("station", ints)])),
            Kind::Coord
        );
        let refusal = |query: Query| refused(select_indexers(&cm, &[("channel", query)]));
        assert_eq!(refusal(Query::Equal("0".into())), Kind::Parameter);
        assert_eq!(refusal(Query::Glob("0*".into())), Kind::Parameter);
        assert_eq!(refusal(Query::In(vec!["0".into()])), Kind::Parameter);
        assert_eq!(refusal(Query::In(vec!["0".into(), "1".into()])), Kind::Type);
        let value = || Query::Value(Value::from("A"));
        assert_eq!(refusal(value()), Kind::Parameter);
        assert_eq!(
            refused(select_indexers(&cm, &[("station", value())])),
            Kind::Parameter
        );
    }

    #[test]
    fn a_coordinate_of_two_dimensions_is_refused_first() {
        let cm = stations();
        let mut entries = cm.entries.clone();
        entries.push(Entry {
            name: "quality".into(),
            dims: vec!["channel".into(), "time".into()],
            coord: ints(&[0; 12], vec![4, 3]),
        });
        let cm = CoordManager::new(cm.dims.clone(), entries, false).unwrap();
        let text = Query::Equal("0".into());
        let out = select_indexers(&cm, &[("quality", text)]);
        let Err(Error::Select { kind, message }) = out else {
            panic!("a refusal");
        };
        assert_eq!(kind, Kind::Coord);
        assert!(message.contains("quality has 2"), "{message}");
    }

    #[test]
    fn samples_count_as_a_python_slice() {
        let cm = timed();
        let samples = |s: Samples| {
            let [Indexer::Span(span)] = &iselect_indexers(&cm, &[("time", s)]).unwrap().1[..]
            else {
                panic!("one span");
            };
            span.clone()
        };
        assert_eq!(samples(Samples::Range(Some(2), Some(5))), 2..5);
        assert_eq!(samples(Samples::Range(None, Some(-2))), 0..8);
        assert_eq!(samples(Samples::Range(Some(-3), None)), 7..10);
        assert_eq!(samples(Samples::Range(Some(8), Some(20))), 8..10);
        assert_eq!(samples(Samples::Range(Some(6), Some(2))), 0..0);
        assert_eq!(samples(Samples::At(4)), 4..5);
        assert_eq!(samples(Samples::At(-1)), 9..10);
        assert_eq!(samples(Samples::At(i64::MAX)), 0..0);
    }

    #[test]
    fn samples_select_text_too() {
        let cm = stations();
        let (out, indexers) =
            iselect_indexers(&cm, &[("station", Samples::Range(Some(1), Some(3)))]).unwrap();
        assert_eq!(indexers[0], Indexer::Span(1..3));
        assert_eq!(texts(&out, "station"), ["SEP", "ANTO"]);
    }

    #[test]
    fn arrays_select_labels_masks_and_positions() {
        let cm = stations();
        let labels = |labels: Labels| {
            let out = select_indexers(&cm, &[("station", Query::Labels(labels))]);
            out.map(|(out, _)| texts(&out, "station"))
        };
        let named = Labels::Text(vec!["ANTO".into(), "nope".into(), "SEP".into()]);
        assert_eq!(labels(named).unwrap(), ["SEP", "ANTO", "SEP"]);
        let length = texts(&cm, "station").len();
        let mut mask = vec![false; length];
        mask[1] = true;
        assert_eq!(labels(Labels::Bool(mask)).unwrap(), ["SEP"]);
        let longer = labels(Labels::Bool(vec![true; length + 1]));
        assert_eq!(longer.unwrap_err().kind(), Some(Kind::Index));
        let numbers = labels(Labels::Int(vec![1]));
        assert_eq!(numbers.unwrap_err().kind(), Some(Kind::Coord));
        let patterns = Labels::Text(vec!["S*".into()]);
        assert_eq!(labels(patterns).unwrap(), ["SEP", "SEP"]);
        assert!(labels(Labels::Float(vec![])).unwrap().is_empty());
        let at = Samples::Positions(vec![2, 1, 2, -1, length as i64]);
        let (out, _) = iselect_indexers(&cm, &[("station", at)]).unwrap();
        assert_eq!(texts(&out, "station"), ["SEP", "ANTO"]);
    }

    #[test]
    fn samples_of_two_coordinates_of_one_dimension_are_refused() {
        let cm = timed();
        let s = Samples::Range(Some(1), None);
        let out = iselect_indexers(&cm, &[("time", s.clone()), ("sample", s)]);
        let Err(Error::Select { kind, message }) = out else {
            panic!("a refusal");
        };
        assert_eq!(kind, Kind::Coord);
        assert_eq!(
            message,
            "Cannot use {'time': (1, None), 'sample': (1, None)} for query; some coords share a dimension."
        );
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

    #[test]
    fn positions_in_order_are_one_run() {
        assert_eq!(Indexer::Positions(vec![3, 4, 5]).run(), Some(3..6));
        assert_eq!(Indexer::Positions(vec![]).run(), Some(0..0));
        assert_eq!(Indexer::Positions(vec![3, 5]).run(), None);
        assert_eq!(Indexer::Positions(vec![4, 3]).run(), None);
        assert_eq!(Indexer::Span(2..4).run(), Some(2..4));
    }
}
