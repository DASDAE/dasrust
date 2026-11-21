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
mod rebuild;
mod relative;
mod runs;
mod samples;
mod track;

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::BooleanArray;

use crate::catalog::pred::CoordRange;
use crate::index::error::{Error, Result};
use crate::relation::{CoordCol, Family, Relation};

pub use rebuild::row_coord;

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
pub fn replay(rel: Relation, candidates: &Relation, log: &[Selection]) -> Result<Relation> {
    let durations = log.iter().flat_map(|s| &s.coords).any(|(name, sel)| {
        &**name == "time" && matches!(sel, Sel::Range(r) if r.family == Family::Dur)
    });
    if rel.is_empty() && durations {
        let msg = "float() argument must be a string or a real number, not 'datetime.timedelta'";
        return Err(Error::Type(msg.into()));
    }
    let mut state = State::new(rel, candidates);
    let mut tracker = track::Tracker::new(&state);
    for (p, selection) in log.iter().enumerate() {
        if selection.samples {
            for (name, sel) in &selection.coords {
                samples::replay(&mut state, &mut tracker, name, sel)?;
            }
            tracker.trim(&mut state, selection, true);
            continue;
        }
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
    }
    runs::clip(&mut state, log);
    Ok(state.finish(log))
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
            if !(0..candidates.len()).any(|i| col.held(i)) {
                continue;
            }
            match shown.iter_mut().find(|s| s.name == col.name) {
                Some(s) => s.families.push(col.family),
                None => shown.push(Shown {
                    name: col.name.clone(),
                    families: vec![col.family],
                }),
            }
        }
        // the frame's hot columns hold their family alone where any row
        // holds it, and leave the other families' rows empty
        for s in &mut shown {
            let hot = match &*s.name {
                "time" => Some(Family::Time),
                "distance" => Some(Family::Num),
                _ => None,
            };
            if let Some(hot) = hot.filter(|h| s.families.contains(h)) {
                s.families = vec![hot];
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

    /// Whether the frame presents a name's envelopes as objects, its
    /// families mixed in one column.
    pub fn mixed(&self, name: &str) -> bool {
        self.shown
            .iter()
            .any(|s| &*s.name == name && s.families.len() > 1)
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
        self.rel
    }
}

/// The names of every earlier selection.
fn named(log: &[Selection]) -> HashSet<Arc<str>> {
    log.iter()
        .flat_map(|s| s.coords.iter().map(|(n, _)| n.clone()))
        .collect()
}
