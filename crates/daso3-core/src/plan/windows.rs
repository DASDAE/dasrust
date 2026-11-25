//! Explicit windows (`Spool.select` with `(n, 2)` arrays): window `w` of
//! every windowed dimension pairs with each row it reaches on all of them,
//! and each pair's piece is cut to the samples the row holds there
//! (`window_plan`). Pieces come window by window, rows in order; each is
//! one output of a chunk plan, its row's other dimensions narrowed in the
//! piece's own row.

use std::sync::Arc;

use arrow_array::{Array, BooleanArray};

use crate::coords::numeric::NumericCoord;
use crate::plan::chunk::{Member, Output, Plan};
use crate::plan::planner::{Members, Sources, carry_grids};
use crate::relation::defs::{Bound, Terms};
use crate::relation::{Bounds, Family, Relation};
use crate::values::tolerance::GRID_SNAP_RTOL;
use crate::values::{Column, Num, NumTy};

/// One windowed dimension, its windows in each row's units.
pub struct Dim {
    pub name: Arc<str>,
    /// Per row, its units' code into `ends`; None where it lacks the
    /// dimension.
    pub unit: Vec<Option<usize>>,
    /// Per units code, per window: inclusive bounds, an open end at the
    /// edge of its family.
    pub ends: Vec<Vec<(Bound, Bound)>>,
    /// Per window: open at both ends, spanning the dimension.
    pub spans: Vec<bool>,
}

/// A window's piece of a row: per dimension, the bounds it is cut to,
/// None where the row lacks the dimension or the window spans it.
#[derive(Clone, Debug)]
pub struct Piece {
    pub window: usize,
    pub row: usize,
    pub cuts: Vec<Option<(Bound, Bound)>>,
}

/// Row `i`'s envelope on `name`.
pub fn envelope(rel: &Relation, name: &str, i: usize) -> Option<(Bound, Bound)> {
    let c = rel.coords_named(name).find(|c| c.held(i))?;
    Some((c.lo.get(i)?, c.hi.get(i)?))
}

/// The pieces of `count` windows reaching rows on every dimension, each
/// cut to the row's envelope.
pub fn pieces(rel: &Relation, dims: &[Dim], count: usize) -> Vec<Piece> {
    let envelopes: Vec<Vec<Option<(Bound, Bound)>>> = dims
        .iter()
        .map(|d| (0..rel.len()).map(|i| envelope(rel, &d.name, i)).collect())
        .collect();
    let mut out = vec![];
    for window in 0..count {
        'rows: for row in 0..rel.len() {
            let mut cuts = vec![];
            for (d, env) in dims.iter().zip(&envelopes) {
                let (Some(u), Some((elo, ehi))) = (d.unit[row], &env[row]) else {
                    if !d.spans[window] {
                        continue 'rows;
                    }
                    cuts.push(None);
                    continue;
                };
                let (lo, hi) = &d.ends[u][window];
                if !(lo <= ehi && hi >= elo) {
                    continue 'rows;
                }
                let cut = (lo.clone().max(elo.clone()), hi.clone().min(ehi.clone()));
                cuts.push((!d.spans[window]).then_some(cut));
            }
            out.push(Piece { window, row, cuts });
        }
    }
    out
}

/// A label as the frame states it, None for a null one.
fn stated(x: Num) -> Option<Bound> {
    match x {
        Num::Time(..) => x.ns_ticks().map(Bound::Ticks),
        _ if x.is_null() => None,
        _ => Some(Bound::Num(x.cast(NumTy::F64).as_f64())),
    }
}

/// A coordinate's least and greatest labels as the frame states them.
pub fn extent(coord: &NumericCoord) -> Option<(Bound, Bound)> {
    Some((stated(coord.min().ok()?)?, stated(coord.max().ok()?)?))
}

/// The first and last of `labels` inside `lo..=hi`, None where none is;
/// floats of a coordinate with `step` taken to rounding (`_sample_bounds`).
pub fn on_samples(
    labels: &Column,
    step: Option<f64>,
    lo: &Bound,
    hi: &Bound,
) -> Option<(Bound, Bound)> {
    let margin = step
        .filter(|s| s.is_finite() && *s != 0.0)
        .map_or(0.0, |s| s.abs() * GRID_SNAP_RTOL);
    let widened = |b: &Bound, by: f64| match b {
        Bound::Num(x) => Bound::Num(x + by),
        other => other.clone(),
    };
    let (lo, hi) = (widened(lo, -margin), widened(hi, margin));
    let mut ends: Option<(Bound, Bound)> = None;
    for k in 0..labels.len() {
        let Some(label) = stated(labels.get(k)) else {
            continue;
        };
        if label < lo || label > hi {
            continue;
        }
        ends = Some(match ends {
            None => (label.clone(), label),
            Some((a, b)) => (a.min(label.clone()), b.max(label)),
        });
    }
    ends
}

/// The rows with `name`'s envelope narrowed where `cuts` gives bounds,
/// each such row marked cut.
pub fn narrowed(mut rel: Relation, name: &str, cuts: &[Option<(Bound, Bound)>]) -> Relation {
    let n = rel.len();
    for col in rel.coords.iter_mut().filter(|c| &*c.name == name) {
        let pick = |b: &Bounds, end: fn(&(Bound, Bound)) -> &Bound| {
            let family = col.family;
            Bounds::of(
                family,
                (0..n).map(|k| match &cuts[k] {
                    Some(c) if col.held(k) => Some(end(c).clone()),
                    _ => b.get(k),
                }),
            )
        };
        let (lo, hi) = (pick(&col.lo, |c| &c.0), pick(&col.hi, |c| &c.1));
        (col.lo, col.hi) = (lo, hi);
    }
    let modified = (0..n).map(|k| rel.rows.modified.value(k) || cuts[k].is_some());
    rel.rows.modified = BooleanArray::from_iter(modified.map(Some));
    rel
}

/// A plan of one output per row of `rel`, each a piece cut to `cuts` on
/// `name` where given, else its row's, and holding whatever its row holds
/// besides (`_pieces_plan`).
pub fn plan(
    rel: &Relation,
    name: &str,
    cuts: &[Option<(Bound, Bound)>],
    policed: Vec<String>,
) -> Plan {
    let mut out = Plan {
        policed,
        outputs: vec![],
        members: vec![],
        warnings: vec![],
        tolerance_spread: false,
        clamped: 0,
        fill: false,
    };
    let carried = vec![true; out.policed.len()];
    for (k, cut) in cuts.iter().enumerate() {
        let held = rel.coords_named(name).find(|c| c.held(k));
        let text = |a: &arrow_array::StringArray| a.is_valid(k).then(|| Arc::from(a.value(k)));
        let (lo, hi) = cut
            .clone()
            .or_else(|| envelope(rel, name, k))
            .unwrap_or((Bound::Num(f64::NAN), Bound::Num(f64::NAN)));
        let step = held.and_then(|c| c.step.get(k));
        let r = &rel.rows;
        let modified = r.modified.value(k) || cut.is_some();
        out.outputs.push(Output {
            id: k as i64,
            family: held.map_or(Family::Num, |c| c.family),
            first: k,
            lo: lo.clone(),
            hi: hi.clone(),
            step: step.clone(),
            grid: None,
            stretch: None,
            dtype: text(&r.dtype).unwrap_or_else(|| Arc::from("")),
            coord_dtype: held.and_then(|c| text(&c.dtype)),
            units: held.and_then(|c| text(&c.units)),
            carried: carried.clone(),
            size: (!modified && r.data_size.is_valid(k) && !r.forgot.value(k))
                .then(|| r.data_size.value(k)),
        });
        out.members.push(Member {
            output: k as i64,
            row: k,
            lo,
            hi,
            step,
            modified,
            units: None,
            segment: None,
        });
    }
    let grids = sliced_grids(rel, name, &out.members);
    for (o, grid) in out.outputs.iter_mut().zip(grids) {
        o.grid = grid;
    }
    out
}

/// Each piece's slice of its row's exact grid on `name`, where the grid
/// ends on the row's envelope (`_carry_grids`); only times state one.
fn sliced_grids(rel: &Relation, name: &str, members: &[Member]) -> Vec<Option<Terms>> {
    let ticks = |(lo, hi): (Bound, Bound)| match (lo, hi) {
        (Bound::Ticks(a), Bound::Ticks(b)) => Some((a as i128, b as i128)),
        _ => None,
    };
    let mut sources = Sources {
        pid: vec![],
        grid: vec![],
        low: vec![],
        high: vec![],
    };
    for k in 0..rel.len() {
        let col = rel.coords_named(name).find(|c| c.held(k));
        let grid = col.and_then(|c| rel.defs.get(c.def.value(k)).grid());
        if let (Some(grid), Some((lo, hi))) = (grid, envelope(rel, name, k).and_then(ticks)) {
            sources.pid.push(rel.rows.patch_row.value(k));
            sources.grid.push(Some(grid));
            sources.low.push(lo);
            sources.high.push(hi);
        }
    }
    // each piece is its one member's output
    let on: Vec<(usize, (i128, i128))> = members
        .iter()
        .enumerate()
        .filter_map(|(k, m)| Some((k, ticks((m.lo.clone(), m.hi.clone()))?)))
        .collect();
    let picked = Members {
        out: on.iter().map(|&(k, _)| members[k].output).collect(),
        pid: on
            .iter()
            .map(|&(k, _)| rel.rows.patch_row.value(members[k].row))
            .collect(),
        lo: on.iter().map(|&(_, (lo, _))| lo).collect(),
        hi: on.iter().map(|&(_, (_, hi))| hi).collect(),
    };
    let mut out = vec![None; members.len()];
    let grids = carry_grids(&sources, &picked, &picked.out, &picked.lo, &picked.hi);
    for (&(k, _), grid) in on.iter().zip(grids) {
        out[k] = grid;
    }
    out
}
