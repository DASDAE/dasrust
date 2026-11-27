//! The selection log replayed onto a relation's envelopes, in call order,
//! as dascore replays its residuals onto its frame.
//!
//! An absolute range classifies each row on its envelope: a row wholly
//! inside passes untouched, a row wholly outside drops, and a row a bound
//! cuts keeps the part of its envelope inside, marked modified. A sample
//! range counts positions from each row's envelope and never drops a row;
//! a row it empties states no envelope. A relative range resolves each
//! row's bounds from its own ends, recovered first where an earlier
//! selection of the coordinate cut them. The coordinates sharing a
//! selected one's dimension take the samples it keeps, and a range ending
//! in a hole between runs ends at the runs it reaches.

mod absolute;
mod ends;
pub mod hints;
mod rebuild;
mod relative;
mod runs;
mod samples;
mod snap;
mod track;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::BooleanArray;

use crate::catalog::pred::CoordRange;
use crate::error::{Error, Kind, Result};
use crate::relation::defs::RunRow;
use crate::relation::{CoordCol, Family, Relation};

pub use rebuild::{Window, indexed_coord, row_coord, stored_window};

/// One coordinate's part of a selection.
#[derive(Clone, Debug)]
pub enum Sel {
    /// A value range, both ends inclusive.
    Range(CoordRange),
    /// Sample positions, Python's slice rules, stop excluded.
    Samples(Option<i64>, Option<i64>),
    /// Bounds relative to each row's ends.
    Relative(Rel, Rel),
    /// A selector the envelopes cannot follow; left to the patch.
    Opaque,
}

/// One end of a relative range.
#[derive(Clone, Debug)]
pub enum Rel {
    Open,
    /// A percent of the row's extent, from its start.
    Percent(f64),
    /// An offset from the start, or from the end where it is negative.
    Offset(Offset),
    /// One no row can resolve; left to the patch.
    Unresolved,
}

/// A relative end's offset, in what each row's family adds.
#[derive(Clone, Debug)]
pub struct Offset {
    /// Its sign, as its magnitude states it, is not negative.
    pub from_start: bool,
    /// A time coordinate takes an infinite offset as no bound at all.
    pub finite: bool,
    pub amount: Amount,
}

/// What an offset is.
#[derive(Clone, Debug)]
pub enum Amount {
    /// A number: added to a numeric coordinate as it is, to a time one as
    /// seconds (`ticks`, where they convert).
    Number { num: f64, ticks: Option<i64> },
    /// A duration in nanoseconds, which only a time coordinate adds.
    Duration(i64),
    /// A quantity: in seconds' nanoseconds for a time coordinate, and its
    /// magnitude in each stored unit it converts to for a numeric one.
    Quantity {
        ticks: Option<i64>,
        by_unit: Vec<(Arc<str>, f64)>,
    },
}

/// One selection call: its coordinates, in the order given.
#[derive(Clone, Debug)]
pub struct Selection {
    pub coords: Vec<(Arc<str>, Sel)>,
    pub samples: bool,
    pub relative: bool,
    /// Whether each coordinate's value is a tuple of bounds without units,
    /// which a reader may be told (`_is_reader_hintable`).
    pub bare: Vec<bool>,
}

impl Selection {
    /// Whether it trims rows nothing marks as trimmed.
    fn cuts_unmarked(&self) -> bool {
        self.samples || self.coords.iter().any(|(_, s)| matches!(s, Sel::Opaque))
    }

    fn names(&self, name: &str) -> bool {
        self.coords.iter().any(|(n, _)| &**n == name)
    }
}

/// Replay every selection onto the rows; then narrow cut rows to the
/// runs they reach, and blank what a trim leaves untrue. The candidates
/// the rows were kept from decide what the frame shows, as dascore's
/// frame is pivoted on them.
///
/// No rows to replay on present `time` as absolute times, which a range of
/// durations cannot be compared with, as dascore's frame refuses it.
/// `runs` holds, by name and row, the runs read from the sources of rows
/// whose definitions the index stores without them.
pub fn replay(
    rel: Relation,
    candidates: &Relation,
    log: &[Selection],
    runs: &SourceRuns,
) -> Result<Relation> {
    replayed(rel, candidates, log, Some(runs))
}

/// The selections replayed as a re-plan's members take their view's
/// (`collapse_working_df`): their envelopes not narrowed to their runs.
pub fn unclipped(rel: Relation, candidates: &Relation, log: &[Selection]) -> Result<Relation> {
    replayed(rel, candidates, log, None)
}

/// Runs read from sources, by coordinate name and row.
pub type SourceRuns = HashMap<Arc<str>, HashMap<usize, Vec<RunRow>>>;

fn replayed(
    rel: Relation,
    candidates: &Relation,
    log: &[Selection],
    clip: Option<&SourceRuns>,
) -> Result<Relation> {
    let durations = log.iter().flat_map(|s| &s.coords).any(|(name, sel)| {
        &**name == "time" && matches!(sel, Sel::Range(r) if r.family == Family::Dur)
    });
    if rel.is_empty() && durations {
        let msg = "float() argument must be a string or a real number, not 'datetime.timedelta'";
        return Err(Error::text(Kind::Type, msg));
    }
    let kept = kept_envelopes(&rel, log);
    let untyped: Vec<Arc<str>> = named(log)
        .into_iter()
        .filter(|n| snap::untyped(candidates, &rel, n))
        .collect();
    let mut state = State::new(rel, candidates);
    let source = snap::ends_of(&state, &kept);
    let mut tracker = track::Tracker::new(&state);
    for (p, selection) in log.iter().enumerate() {
        if selection.samples {
            for (name, sel) in &selection.coords {
                samples::replay(&mut state, &mut tracker, name, sel);
            }
            tracker.trim(&mut state, selection, true);
            continue;
        }
        let names: Vec<&str> = selection.coords.iter().map(|(n, _)| &**n).collect();
        let was = snap::Before::of(&state, &names);
        let before = tracker.watches(&state, selection).then(|| state.ends());
        let uncertain = if selection.relative {
            let uncertain = relative::endpoints(&mut state, &log[..p], selection);
            relative::replay(&mut state, selection, &uncertain);
            uncertain
        } else {
            for (name, sel) in &selection.coords {
                if let Sel::Range(range) = sel {
                    absolute::replay(&mut state, name, range);
                }
            }
            vec![]
        };
        if let Some(before) = before {
            tracker.follow(&state, &before, selection, &uncertain);
        }
        tracker.trim(&mut state, selection, true);
        for name in names
            .into_iter()
            .filter(|n| !untyped.iter().any(|u| &**u == *n))
        {
            let source = kept.contains(&name).then_some(&source);
            let unsure = uncertain.iter().find(|(n, _)| &**n == name).map(|(_, s)| s);
            snap::snap(&mut state, name, &was, source, unsure);
        }
    }
    if let Some(read) = clip {
        runs::clip(&mut state, log, read);
    }
    Ok(state.finish(log))
}

/// The names whose untrimmed envelopes the frame keeps (`_source_envelopes`):
/// those a reader may be told of and those a relative range selects; none
/// where a selected name lies off some row's dimensions, as a rider does.
fn kept_envelopes<'a>(rel: &Relation, log: &'a [Selection]) -> Vec<&'a str> {
    let mut names = hints::hintable(log);
    for s in log.iter().filter(|s| s.relative) {
        names.extend(s.coords.iter().map(|(n, _)| &**n));
    }
    let selected: Vec<&str> = log
        .iter()
        .flat_map(|s| s.coords.iter().map(|(n, _)| &**n))
        .collect();
    let off = rel
        .rows
        .dims
        .iter()
        .flatten()
        .any(|d| selected.iter().any(|n| !d.split(',').any(|x| x == *n)));
    if off { vec![] } else { names }
}

/// What the presented frame shows of a coordinate name.
struct Shown {
    name: Arc<str>,
    /// The families whose envelopes the frame presents.
    families: Vec<Family>,
}

/// The rows as the log is replayed onto them.
pub(crate) struct State {
    pub rel: Relation,
    /// A selection left the row's patch empty.
    pub emptied: Vec<bool>,
    /// Each row's position among the rows before any selection.
    pub at: Vec<usize>,
    shown: Vec<Shown>,
}

impl State {
    fn new(rel: Relation, candidates: &Relation) -> State {
        let n = rel.len();
        let mut shown: Vec<Shown> = vec![];
        for col in &candidates.coords {
            if !shown.iter().any(|s| s.name == col.name) {
                shown.push(Shown {
                    name: col.name.clone(),
                    families: candidates.shown(&col.name),
                });
            }
        }
        State {
            rel,
            emptied: vec![false; n],
            at: (0..n).collect(),
            shown,
        }
    }

    pub fn len(&self) -> usize {
        self.rel.len()
    }

    /// Whether the frame presents this column's envelopes.
    pub fn shows(&self, col: &CoordCol) -> bool {
        self.shown
            .iter()
            .any(|s| s.name == col.name && s.families.contains(&col.family))
    }

    /// The positions of the presented columns of a name.
    pub fn columns(&self, name: &str) -> Vec<usize> {
        (0..self.rel.coords.len())
            .filter(|&c| &*self.rel.coords[c].name == name && self.shows(&self.rel.coords[c]))
            .collect()
    }

    /// Which of these columns holds row `i`.
    pub fn holding(&self, columns: &[usize], i: usize) -> Option<usize> {
        columns
            .iter()
            .copied()
            .find(|&c| self.rel.coords[c].held(i))
    }

    /// The rows a mask keeps.
    pub fn keep(&mut self, keep: &[bool]) {
        if keep.iter().all(|k| *k) {
            return;
        }
        self.rel = self.rel.filter(keep);
        self.emptied = self
            .emptied
            .iter()
            .zip(keep)
            .filter(|(_, k)| **k)
            .map(|(x, _)| *x)
            .collect();
        self.at = self
            .at
            .iter()
            .zip(keep)
            .filter(|(_, k)| **k)
            .map(|(x, _)| *x)
            .collect();
    }

    /// Each row's modified flag.
    pub fn modified(&self) -> Vec<bool> {
        self.rel
            .rows
            .modified
            .iter()
            .map(|x| x == Some(true))
            .collect()
    }

    pub fn set_modified(&mut self, modified: Vec<bool>) {
        self.rel.rows.modified = BooleanArray::from(modified);
    }

    /// Every presented envelope's ends now, by column and row.
    fn ends(&self) -> ends::Snapshot {
        ends::Snapshot::of(self)
    }

    fn finish(mut self, log: &[Selection]) -> Relation {
        let all = log.iter().any(Selection::cuts_unmarked);
        let forgot: Vec<bool> = (0..self.rel.len())
            .map(|i| all || self.rel.rows.modified.value(i) || self.rel.rows.forgot.value(i))
            .collect();
        self.rel.rows.forgot = BooleanArray::from(forgot);
        self.rel.rows.emptied = BooleanArray::from(self.emptied);
        self.rel
    }
}

/// The names of every earlier selection.
fn named(log: &[Selection]) -> HashSet<Arc<str>> {
    log.iter()
        .flat_map(|s| s.coords.iter().map(|(n, _)| n.clone()))
        .collect()
}
