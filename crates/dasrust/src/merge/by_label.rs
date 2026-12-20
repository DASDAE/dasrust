//! What a merge joins label by label (`Merge::by_label`): the members cut
//! where the labels of one go on in different others, so that each label
//! joins with its own next piece, whichever labels the members hold beside
//! it. The planner then merges the pieces as it merges any members, those
//! of the same labels together.

use std::collections::{BTreeMap, HashSet};

use dasrust_core::plan::cells::{Key, ngroup, values};
use dasrust_core::relation::{Bounds, CoordCol, Relation};

use super::plan::{KINDS, ungrouped};
use super::{Merge, Tolerance};
use crate::error::Result;
use crate::patch::Patch;
use crate::select::Samples;
use crate::spool::{Held, Spool, Texts};

/// One label of one member: the member's row, and the label's place.
type Part = (usize, usize);

/// Labels that lie side by side in each of their members: the parts of the
/// first, and how many they are.
type Block = (Vec<Part>, usize);

/// The spool's members cut for a merge along `dim` by the labels of `name`;
/// the spool itself where all labels of each member go on together. A
/// member without the coordinate, or whose labels do not tell its samples
/// apart (one label twice, or none along a dimension) stays whole.
pub(super) fn parted(spool: &Spool, name: &str, dim: &str, options: &Merge) -> Result<Spool> {
    let rows = spool.realized()?;
    let cols: Vec<&CoordCol> = rows.coords_named(name).collect();
    if cols.is_empty() && !rows.is_empty() {
        return Err(ungrouped(name, "no patch of the spool holds"));
    }
    let along = |i: usize| {
        let dims = cols.iter().find(|c| c.held(i))?.dims.value(i);
        (!dims.is_empty() && !dims.contains(',') && dims != dim).then_some(dims)
    };
    let kinds = kinds(&rows, options);
    let trimmed = spool.trimmed(&rows);
    let mut texts = Texts::of(spool, &rows, &[]);
    let mut runs: BTreeMap<(i64, Box<[u8]>), Vec<Part>> = BTreeMap::new();
    let mut counts = vec![0; rows.len()];
    for i in 0..rows.len() {
        let Some(along) = along(i) else { continue };
        let labels: Vec<Box<[u8]>> = match texts.get((name, &cols), i)? {
            Held::One(label) => vec![label.as_bytes().into()],
            Held::Text(text) => text.labels.to_vec(),
            // (numbers are refused where the rows are told apart)
            Held::None | Held::Numbers => continue,
        };
        // (labels all alike are given as one; a row states how many samples
        // its patch had before a selection cut it)
        let held = match (labels.len(), trimmed.contains(along)) {
            (1, false) => size(&rows, along, i),
            (1, true) => of(&spool.member(&rows, i)?, along),
            (n, _) => Some(n),
        };
        let distinct = labels.iter().collect::<HashSet<_>>().len();
        if held != Some(distinct) {
            continue;
        }
        counts[i] = distinct;
        for (k, label) in labels.into_iter().enumerate() {
            runs.entry((kinds[i], label)).or_default().push((i, k));
        }
    }
    let spans = Spans::of(&rows, dim, options);
    let blocks = blocks(runs.into_values().flat_map(|parts| spans.near(parts)));
    if blocks
        .iter()
        .all(|(parts, n)| parts.iter().all(|p| counts[p.0] == *n))
    {
        return Ok(spool.clone());
    }
    let whole = (0..rows.len()).filter(|&i| counts[i] == 0);
    let mut pieces: Vec<(Part, usize)> = whole.map(|i| ((i, 0), 0)).collect();
    for (parts, n) in blocks {
        pieces.extend(parts.into_iter().map(|part| (part, n)));
    }
    pieces.sort_unstable();
    let mut cut: Vec<Patch> = vec![];
    let mut made: Option<(usize, Patch)> = None;
    for ((i, k), n) in pieces {
        let member = match made.take().filter(|(row, _)| *row == i) {
            Some((_, member)) => member,
            None => spool.member(&rows, i)?,
        };
        cut.push(match along(i).filter(|_| n != counts[i]) {
            Some(along) => {
                let places = Samples::Range(Some(k as i64), Some((k + n) as i64));
                member.iselect(&[(along, places)])?
            }
            None => member.clone(),
        });
        made = Some((i, member));
    }
    Spool::new(cut)
}

/// What keeps rows apart whatever their labels, as dense codes: their
/// dimensions, and the attrs the merge groups by.
fn kinds(rows: &Relation, options: &Merge) -> Vec<i64> {
    let names: Vec<&str> = match &options.group {
        Some(names) => names.iter().map(String::as_str).collect(),
        None => KINDS.to_vec(),
    };
    let attrs = (names.into_iter()).filter(|name| rows.attrs_named(name).next().is_some());
    let columns: Vec<Vec<Key>> = (["dims"].into_iter().chain(attrs))
        .map(|name| values(rows, name, false))
        .collect();
    let key = |i: usize| columns.iter().map(|column| column[i].clone()).collect();
    ngroup(&(0..rows.len()).map(key).collect::<Vec<_>>())
}

/// How many samples row `i` holds along a dimension, where it states it.
fn size(rows: &Relation, dim: &str, i: usize) -> Option<usize> {
    let col = rows.coords_named(dim).find(|c| c.held(i))?;
    usize::try_from(col.len.value(i)).ok()
}

/// How many samples a patch holds along a dimension.
fn of(patch: &Patch, dim: &str) -> Option<usize> {
    let at = patch.dims().iter().position(|name| name == dim)?;
    Some(patch.shape()[at])
}

/// The runs of labels that lie side by side in the same members, as blocks.
fn blocks(runs: impl Iterator<Item = Vec<Part>>) -> Vec<Block> {
    let mut runs: Vec<Vec<Part>> = runs.collect();
    runs.sort_unstable();
    let mut blocks: Vec<Block> = vec![];
    for parts in runs {
        let beside = |(first, n): &Block| {
            let next = first.iter().map(|&(i, k)| (i, k + n));
            next.eq(parts.iter().copied())
        };
        match blocks.last_mut() {
            Some(block) if beside(block) => block.1 += 1,
            _ => blocks.push((parts, 1)),
        }
    }
    blocks
}

/// Where each row lies along the merged dimension: its first and last label
/// and the step between two, endless where it does not state them.
struct Spans {
    rows: Vec<(f64, f64, f64)>,
    /// How many steps off the end of a run a row may start and go on with
    /// it: more than any seam that the planner joins.
    reach: f64,
}

impl Spans {
    fn of(rows: &Relation, dim: &str, options: &Merge) -> Spans {
        let span = |i: usize| {
            let col = rows.coords_named(dim).find(|c| c.held(i))?;
            let (lo, hi) = (number(&col.lo, i)?, number(&col.hi, i)?);
            let even = (hi - lo) / (col.len.value(i) - 1).max(1) as f64;
            Some((lo, hi, number(&col.step, i).map_or(even, f64::abs)))
        };
        let endless = (f64::NEG_INFINITY, f64::INFINITY, 0.0);
        let widest = match options.tolerance {
            Some(Tolerance::Steps(steps)) => steps,
            _ => 1.0,
        };
        Spans {
            rows: (0..rows.len())
                .map(|i| span(i).unwrap_or(endless))
                .collect(),
            reach: widest.max(1.0) + 1.0,
        }
    }

    /// The parts of one label in runs of those that may join, each in order
    /// along the dimension. A gap ends a run, so labels that went on
    /// together before it stay together there, whichever goes on after it.
    fn near(&self, mut parts: Vec<Part>) -> Vec<Vec<Part>> {
        parts.sort_by(|a, b| {
            let starts = self.rows[a.0].0.total_cmp(&self.rows[b.0].0);
            starts.then(a.cmp(b))
        });
        let mut runs: Vec<Vec<Part>> = vec![];
        let mut end = f64::NEG_INFINITY;
        for part in parts {
            let (lo, hi, step) = self.rows[part.0];
            match runs.last_mut() {
                Some(run) if lo - self.reach * step <= end => run.push(part),
                _ => runs.push(vec![part]),
            }
            end = end.max(hi);
        }
        runs
    }
}

/// A bound as a number.
fn number(bounds: &Bounds, i: usize) -> Option<f64> {
    match bounds {
        _ if bounds.is_blank(i) => None,
        Bounds::Num(x) => Some(x.value(i)),
        Bounds::Ticks(x) => Some(x.value(i) as f64),
        Bounds::Str(_) => None,
    }
}
