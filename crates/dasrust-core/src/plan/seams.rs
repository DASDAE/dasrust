//! The seam test (coordinate rules 5 and 6, `chunk_plan._cell_seams`):
//! where each row of a cell continues the rows before it, where overlaps
//! trim, and the stretches the rows form.

use super::grids::steps_within;
use crate::coords::lattice::{Label, Lattice, precision_of};
use crate::coords::numbers::{fmax, fmin, nan_to_num, np_max};
use crate::error::Result;
use crate::values::exact::rint;
use crate::values::tolerance::GRID_RTOL;

/// One cell's resolved `tolerance` (`GapTolerance` in its own units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// A sample count, or None for a width.
    pub count: Option<f64>,
    /// The width (in the coordinate's numbers) when not a count.
    pub excess: f64,
    pub seam: bool,
    pub nearest: bool,
}

impl Tolerance {
    /// Whether this tolerance joins a seam `delta` wide on `step`
    /// (`chunk_plan._tolerance_joins`).
    pub fn joins(&self, delta: f64, step: f64, prec: f64) -> bool {
        let (mut reach, whole) = match self.count {
            Some(count) => (count * step + prec, count - 1.0),
            None => {
                let width = self.excess;
                let own = if self.seam { 0.0 } else { nan_to_num(step) };
                (
                    width + own + prec,
                    (width / step * (1.0 + GRID_RTOL)).floor(),
                )
            }
        };
        if self.nearest && !step.is_nan() {
            reach = (whole + 1.5) * step;
        }
        delta <= reach
    }
}

/// How a row met the row before it.
pub const STRETCH: u8 = 0;
pub const SEAM: u8 = 1;
pub const TOLERANCE: u8 = 2;
pub const GAP: u8 = 3;

/// Every column `_cell_seams` gives, in input row order.
pub struct Seams<T> {
    pub stretch: Vec<i64>,
    pub lo: Vec<T>,
    pub hi: Vec<T>,
    pub keep: Vec<bool>,
    pub joined: Vec<u8>,
    pub dropped: Vec<i64>,
    pub count: Vec<i64>,
    pub pos: Vec<i64>,
    pub first: Vec<T>,
    pub last: Vec<T>,
    pub own: Vec<f64>,
    pub forward: Vec<i64>,
    pub seam: Vec<f64>,
    pub by_tolerance: Vec<bool>,
    pub gap_min: Vec<T>,
    pub gap_max: Vec<T>,
    pub missing: Vec<f64>,
}

/// The inputs of one seam judgement, in input row order.
pub struct SeamInput<'a, T> {
    pub cells: &'a [i64],
    pub low: &'a [T],
    pub high: &'a [T],
    pub descending: &'a [bool],
    pub patch_row: &'a [i64],
    pub narrow: &'a [bool],
    pub lattice: &'a Lattice,
    pub tolerance: &'a [Option<Tolerance>],
    pub max_shift: f64,
    /// The most steps one grid over a whole stretch may move a label; None
    /// for any number, and for labels known as dascore knows them
    /// (`precision_of`).
    pub max_drift: Option<f64>,
}

/// A row's labels kept, from `low` to `last`, `own` apart.
struct Row<T> {
    low: T,
    last: T,
    own: f64,
    prec: f64,
}

/// The steps one grid over a stretch may have so far: from its first
/// label, over the samples counted, those that move no label too far. A row
/// of no step leaves its stretch no grid, and no count, which moves none.
#[derive(Clone, Copy)]
struct Even<T> {
    first: T,
    count: f64,
    steps: (f64, f64),
}

impl<T: Label> Even<T> {
    fn of(first: T) -> Even<T> {
        Even {
            first,
            count: 0.0,
            steps: (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// With a row's labels, none of them moved by more than `most` steps.
    fn with(self, row: &Row<T>, most: f64) -> Even<T> {
        let count = self.count + rint(row.last.minus(row.low).f() / row.own) + 1.0;
        let near = row.low.minus(self.first).f();
        let far = row.last.minus(self.first).f();
        let at = (self.count as i64, count as i64 - 1);
        let (low, high) = steps_within((near, far), at, row.prec, most);
        Even {
            count,
            steps: (fmax(self.steps.0, low), fmin(self.steps.1, high)),
            ..self
        }
    }

    fn fits(&self) -> bool {
        self.count.is_nan() || self.steps.0 <= self.steps.1
    }
}

/// Judge every seam in each cell, trimming overlaps (`_cell_seams`).
///
/// Rows are taken in coordinate order within each cell. The furthest
/// label reached so far is the earlier patch's end, and its step the
/// seam's step. A row continues from its first own label at least one
/// step less `max_shift` past that end, joining if that label is within
/// `max_shift` of one step past it (give or take label precision) or
/// within the cell's `tolerance`; otherwise its labels past the end
/// start a new stretch, and a row with none is dropped. Under `max_drift` a
/// row joins only where some step keeps each label of the whole stretch
/// within that many steps of where it counts to from the first; one parted
/// by that alone starts past the labels recorded twice, those `max_shift` of
/// a step past the end or less. Stretch numbers run on across cells, which
/// are taken in code order.
pub fn seams<T: Label>(input: &SeamInput<'_, T>) -> Result<Seams<T>> {
    let n = input.cells.len();
    let lat = input.lattice;
    let own = lat.own_steps();
    let n_cells = input.cells.iter().map(|&c| c + 1).max().unwrap_or(0) as usize;
    // a cell holding a descending row is taken descending
    let mut descends = vec![false; n_cells];
    for i in 0..n {
        descends[input.cells[i] as usize] |= input.descending[i];
    }
    let fwd: Vec<i64> = input
        .cells
        .iter()
        .map(|&c| if descends[c as usize] { -1 } else { 1 })
        .collect();
    let first_in: Vec<T> = (0..n)
        .map(|i| {
            if fwd[i] > 0 {
                input.low[i]
            } else {
                input.high[i].signed(-1)
            }
        })
        .collect();
    let last_in: Vec<T> = (0..n)
        .map(|i| {
            if fwd[i] > 0 {
                input.high[i]
            } else {
                input.low[i].signed(-1)
            }
        })
        .collect();
    // np.lexsort((patch_row, first, cells)): cell, then first, then patch row
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        input.cells[a]
            .cmp(&input.cells[b])
            .then_with(|| first_in[a].order(first_in[b]))
            .then_with(|| input.patch_row[a].cmp(&input.patch_row[b]))
    });
    let first: Vec<T> = order.iter().map(|&i| first_in[i]).collect();
    let last: Vec<T> = order.iter().map(|&i| last_in[i]).collect();
    let own_o: Vec<f64> = order.iter().map(|&i| own[i]).collect();
    let forward: Vec<i64> = order.iter().map(|&i| fwd[i]).collect();
    let cells: Vec<i64> = order.iter().map(|&i| input.cells[i]).collect();
    let narrow_o: Vec<bool> = order.iter().map(|&i| input.narrow[i]).collect();
    let tol: Vec<Option<Tolerance>> = cells.iter().map(|&c| input.tolerance[c as usize]).collect();
    let head: Vec<bool> = (0..n).map(|i| i == 0 || cells[i] != cells[i - 1]).collect();
    // the furthest label reached before each row, and the row owning it
    let mut reach = Vec::with_capacity(n);
    let mut owner = vec![0usize; n];
    let (mut best, mut ext) = (last.first().copied().unwrap_or(T::zero()), 0usize);
    for i in 0..n {
        if head[i] {
            best = last[i];
            reach.push(last[i]);
            owner[i] = i;
            ext = i;
            continue;
        }
        reach.push(best);
        owner[i] = ext;
        // the row ending furthest so far owns the next seam
        if last[i] > best {
            ext = i;
        }
        if last[i] > best {
            best = last[i];
        }
    }
    let ticks = T::TICKS;
    let max_shift = input.max_shift;
    let bounded = input.max_drift.is_some();
    // any number of steps parts no row
    let max_drift = input.max_drift.filter(|most| most.is_finite());
    let seam_step: Vec<f64> = owner.iter().map(|&o| own_o[o]).collect();
    let prec: Vec<f64> = (0..n)
        .map(|i| {
            let narrow = narrow_o[i] || narrow_o[owner[i]];
            precision_of(ticks, seam_step[i], narrow, (reach[i], first[i]), bounded)
        })
        .collect();
    let stepless: Vec<bool> = own_o.iter().map(|x| x.is_nan()).collect();
    let behind: Vec<f64> = (0..n).map(|i| reach[i].minus(first[i]).f()).collect();
    let threshold: Vec<f64> = (0..n)
        .map(|i| behind[i] + nan_to_num((1.0 - max_shift) * seam_step[i] - prec[i]))
        .collect();
    // each row's first own label at or past an offset from its first; the
    // last one, computed, may round to past the one recorded
    let label_past = |offset: &[f64]| -> Result<Vec<T>> {
        let labels = lat.own_label_at(offset, &order, &forward, &first, &own_o, true, true)?;
        let near = |i: usize, x: T| x.minus(last[i]).f().abs() < own_o[i] / 2.0;
        let held = labels.into_iter().enumerate();
        Ok(held
            .map(|(i, x)| if near(i, x) { last[i] } else { x })
            .collect())
    };
    let labelled = label_past(&threshold)?;
    let eff: Vec<T> = (0..n)
        .map(|i| {
            if threshold[i] <= 0.0 {
                first[i]
            } else {
                labelled[i]
            }
        })
        .collect();
    let past: Vec<f64> = (0..n)
        .map(|i| behind[i] + if ticks { 1.0 } else { prec[i] })
        .collect();
    let beyond = label_past(&past)?;
    // where a row that `max_drift` alone parts starts
    let twice: Vec<f64> = (0..n)
        .map(|i| behind[i] + nan_to_num(max_shift * seam_step[i] + prec[i]))
        .collect();
    let apart = match max_drift {
        Some(_) => label_past(&twice)?,
        None => vec![],
    };
    let mut out_stretch = vec![0i64; n];
    let mut lo = Vec::with_capacity(n);
    let mut keep = vec![false; n];
    let mut joined = vec![0u8; n];
    let mut by_tol = vec![false; n];
    let mut delta = vec![0f64; n];
    let mut stretch = -1i64;
    let mut even = Even::of(T::zero());
    for i in 0..n {
        let delta_i = eff[i].minus(reach[i]).f();
        delta[i] = delta_i;
        let has = eff[i] <= last[i] && !stepless[i];
        let step = seam_step[i];
        let by_shift = has && (delta_i - step).abs() <= max_shift * step + prec[i];
        let mut by_tolerance = has && tol[i].is_some_and(|t| t.joins(delta_i, step, prec[i]));
        if stepless[i] {
            // a row with no step joins where it overlaps, and across a
            // seam only a distance does
            let spaced = first[i].minus(reach[i]).f();
            let width = tol[i].is_some_and(|t| t.joins(spaced, f64::NAN, prec[i]));
            by_tolerance = first[i] <= reach[i] || width;
        }
        let mut joins = (by_shift || by_tolerance) && !head[i];
        let row = |low: T| Row {
            low,
            last: last[i],
            own: own_o[i],
            prec: precision_of(ticks, own_o[i], narrow_o[i], (low, last[i]), bounded),
        };
        let longer = max_drift.map(|most| even.with(&row(eff[i]), most));
        let drifted = joins && longer.is_some_and(|even| !even.fits());
        if drifted {
            (joins, by_tolerance) = (false, false);
        }
        let unstepped = if first[i] > reach[i] {
            first[i]
        } else {
            reach[i].next_up()
        };
        let fresh = if stepless[i] {
            unstepped
        } else if drifted {
            if twice[i] <= 0.0 { first[i] } else { apart[i] }
        } else if first[i] > reach[i] {
            first[i]
        } else {
            beyond[i]
        };
        let low = if head[i] {
            first[i]
        } else if joins && !stepless[i] {
            eff[i]
        } else {
            fresh
        };
        lo.push(low);
        // a row only reaching the furthest label again adds nothing to it
        keep[i] = low <= last[i] && (head[i] || last[i] > reach[i]);
        let opens = head[i] || (!joins && keep[i]);
        if opens {
            stretch += 1;
        }
        if let (true, Some(most), Some(longer)) = (keep[i], max_drift, longer) {
            even = match opens {
                true => Even::of(low).with(&row(low), most),
                false => longer,
            };
        }
        out_stretch[i] = stretch;
        joined[i] = if head[i] {
            STRETCH
        } else if opens {
            GAP
        } else if by_shift {
            SEAM
        } else {
            TOLERANCE
        };
        by_tol[i] = by_tolerance && !by_shift && !stepless[i];
    }
    // each row's samples dropped and kept, and its position on its stretch
    let mut dropped = vec![0i64; n];
    let mut kept = vec![0i64; n];
    let mut pos = vec![0i64; n];
    let mut missing = vec![0f64; n];
    let mut running = 0f64;
    for i in 0..n {
        if i == 0 || out_stretch[i] != out_stretch[i - 1] {
            running = 0.0;
        }
        let d = if stepless[i] {
            0.0
        } else {
            rint(lo[i].minus(first[i]).f() / own_o[i])
        };
        let k = if stepless[i] {
            -1.0
        } else {
            rint(last[i].minus(lo[i]).f() / own_o[i]) + 1.0
        };
        dropped[i] = nan_to_num(d) as i64;
        kept[i] = nan_to_num(k) as i64;
        let held = if keep[i] { k } else { 0.0 };
        pos[i] = running as i64;
        running += held;
        let m = rint(lo[i].minus(reach[i]).f() / seam_step[i]) - 1.0;
        missing[i] = if seam_step[i].is_nan() {
            f64::NAN
        } else {
            np_max(nan_to_num(m), 0.0)
        };
    }
    // back to input row order
    let mut out = Seams {
        stretch: vec![0; n],
        lo: vec![T::zero(); n],
        hi: vec![T::zero(); n],
        keep: vec![false; n],
        joined: vec![0; n],
        dropped: vec![0; n],
        count: vec![0; n],
        pos: vec![0; n],
        first: vec![T::zero(); n],
        last: vec![T::zero(); n],
        own: vec![0.0; n],
        forward: vec![0; n],
        seam: vec![0.0; n],
        by_tolerance: vec![false; n],
        gap_min: vec![T::zero(); n],
        gap_max: vec![T::zero(); n],
        missing: vec![0.0; n],
    };
    for (i, &row) in order.iter().enumerate() {
        let ahead = forward[i] > 0;
        out.stretch[row] = out_stretch[i];
        out.lo[row] = if ahead { lo[i] } else { last[i].signed(-1) };
        out.hi[row] = if ahead { last[i] } else { lo[i].signed(-1) };
        out.keep[row] = keep[i];
        out.joined[row] = joined[i];
        out.dropped[row] = dropped[i];
        out.count[row] = kept[i];
        out.pos[row] = pos[i];
        out.first[row] = lo[i];
        out.last[row] = last[i];
        out.own[row] = own_o[i];
        out.forward[row] = forward[i];
        out.seam[row] = delta[i] / seam_step[i];
        out.by_tolerance[row] = by_tol[i];
        out.gap_min[row] = if ahead { reach[i] } else { lo[i].signed(-1) };
        out.gap_max[row] = if ahead { lo[i] } else { reach[i].signed(-1) };
        out.missing[row] = missing[i];
    }
    Ok(out)
}
