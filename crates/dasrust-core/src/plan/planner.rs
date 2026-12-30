//! The chunk planner (`chunk_plan.build_chunk_plan`): the rows partitioned
//! into stretches, each stretch's grid, windows cut on it, and every
//! window mapped onto the rows feeding it, with each output's slice of its
//! stretch's grid.
//!
//! Lengths, overlaps, steps and window edges are numbers of numpy's two
//! kinds (`Num`): ticks, which numpy keeps in int64, and floats; every
//! operation promotes as numpy's does, so windows land where numpy's
//! `arange` put them.

use std::cmp::Ordering;
use std::collections::HashMap;

use super::grids::{Grid, GridRows, fit_grids};
use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::FloatGrid;
use crate::coords::intervals::{Refusal, aligned, get_intervals};
use crate::coords::lattice::{
    Label, Lattice, exact_grid, grid_scale, nearest_label, outward, sharp,
};
use crate::coords::numbers::{np_max, np_min, num_less, num_max, search, t_max, t_min, whole};
use crate::error::{Arg, Error, Kind, Result};
use crate::relation::defs::Terms;
use crate::values::exact::checked_floor_div;
use crate::values::tolerance::{GRID_SNAP_RTOL, READ_PAD};
use crate::values::{DType, Num};

/// What the planner reads of the relation, in its row order.
pub struct Rows<T> {
    pub low: Vec<T>,
    pub high: Vec<T>,
    pub patch_row: Vec<i64>,
    pub modified: Vec<bool>,
    pub adopted: Vec<bool>,
    /// The native step of each row (None where null).
    pub step: Vec<Option<Num>>,
    // the seam test's columns (`chunk_plan._cell_seams`)
    pub stretch: Vec<i64>,
    pub lo: Vec<T>,
    pub hi: Vec<T>,
    pub keep: Vec<bool>,
    pub first: Vec<T>,
    pub last: Vec<T>,
    pub own: Vec<f64>,
    pub pos: Vec<i64>,
    pub count: Vec<i64>,
    pub forward: Vec<i64>,
    pub dropped: Vec<i64>,
    /// How each row met the row before it (`seams::STRETCH` and on).
    pub joined: Vec<u8>,
    pub narrow: Vec<bool>,
    /// Each row's `_dtype`, factorized (None without the column).
    pub dtype: Option<Vec<i64>>,
    /// Each row's exact grid `(num, den, phase, count)`, where it states
    /// one (None without the column).
    pub grid: Option<Vec<Option<Terms>>>,
    /// The float grid the index records for each row's source where the
    /// row states it in the source's units.
    pub recorded: Vec<Option<(FloatGrid, DType)>>,
    /// The labels read for a row stating no step (`with_labels`).
    pub labels: Vec<Option<super::labels::Held<T>>>,
}

/// How the labels are counted.
#[derive(Clone, Copy)]
pub struct Kinds {
    /// The frame's labels are nanoseconds.
    pub time: bool,
    /// The labels the grid states (the stored dtype) are ticks.
    pub label_ticks: bool,
    pub label_time: bool,
    /// The stored labels are float32.
    pub label_f32: bool,
    /// The frame holds its envelopes in float32.
    pub frame_f32: bool,
}

/// The relation's partitions (stretches), in plan order.
pub struct Partitions<T> {
    /// The relation's rows, sorted by partition, first label and patch row.
    pub order: Vec<usize>,
    /// Where each partition's rows begin in `order`.
    pub starts: Vec<usize>,
    /// Each row's partition (relation order).
    pub row_part: Vec<usize>,
    pub low: Vec<T>,
    pub high: Vec<T>,
    /// The least patch row of each.
    pub patch_row: Vec<i64>,
    /// The row whose step is the partition's (the middle one).
    pub step_row: Vec<usize>,
    pub step: Vec<Option<Num>>,
}

/// The kept rows of every partition, in plan order.
pub struct Kept<T> {
    /// Each kept row's relation row.
    pub rows: Vec<usize>,
    pub codes: Vec<usize>,
    /// Where each partition's kept rows begin (one past the end last).
    pub offsets: Vec<usize>,
    pub lat: Lattice,
    pub own_min: Vec<Option<T>>,
    pub own_max: Vec<Option<T>>,
    pub first: Vec<T>,
    pub last: Vec<T>,
    pub count: Vec<i64>,
    pub pos: Vec<i64>,
}

/// The planner over one relation.
pub struct Planner<T> {
    pub rows: Rows<T>,
    pub kinds: Kinds,
    pub parts: Partitions<T>,
    pub kept: Kept<T>,
    pub grids: Vec<Grid>,
    pub relabel: Vec<bool>,
    /// How far its stretch's grid moves each relation row's labels at
    /// most, in steps.
    pub shift: Vec<f64>,
    /// Each relation row's samples changed from its source's.
    pub mod_after: Vec<bool>,
    /// The one dtype every row of a partition states, by partition.
    uniform: Vec<Option<i64>>,
    /// A fill's plan, whose windows inside a gap no row feeds.
    pub(super) filled: bool,
}

/// np.sort's order of steps: nulls last.
fn step_order(a: Option<Num>, b: Option<Num>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Greater,
        (_, None) => Ordering::Less,
        (Some(x), Some(y)) => x.compare(y).unwrap_or(Ordering::Equal),
    }
}

/// Whether every row of a partition states one dtype, and which.
fn uniform_dtype<T>(rows: &Rows<T>, parts: &Partitions<T>, part: usize) -> Option<i64> {
    let dtype = rows.dtype.as_ref()?;
    let end = parts
        .starts
        .get(part + 1)
        .copied()
        .unwrap_or(parts.order.len());
    let rows = &parts.order[parts.starts[part]..end];
    let first = dtype[rows[0]];
    rows.iter().all(|&r| dtype[r] == first).then_some(first)
}

/// Order the relation by (partition, first label, patch row)
/// (`_partition_frames`): partitions by their first label and least
/// patch row, never by input order.
fn order_rows<T: Label>(rows: &Rows<T>) -> Partitions<T> {
    let n = rows.low.len();
    // the stretches, in order of first appearance
    let mut index: HashMap<i64, usize> = HashMap::new();
    let mut label = vec![0usize; n];
    let mut lows: Vec<Option<T>> = vec![];
    let mut highs: Vec<Option<T>> = vec![];
    let mut pids: Vec<i64> = vec![];
    for (i, slot) in label.iter_mut().enumerate() {
        let next = index.len();
        let g = *index.entry(rows.stretch[i]).or_insert(next);
        if g == next {
            lows.push(None);
            highs.push(None);
            pids.push(rows.patch_row[i]);
        }
        *slot = g;
        // groupby min and max skip NaN
        let (lo, hi) = (rows.lo[i], rows.hi[i]);
        if !lo.is_nan() && lows[g].is_none_or(|x| lo < x) {
            lows[g] = Some(lo);
        }
        if !hi.is_nan() && highs[g].is_none_or(|x| hi > x) {
            highs[g] = Some(hi);
        }
        pids[g] = pids[g].min(rows.patch_row[i]);
    }
    let null = T::from_f64(f64::NAN);
    let low: Vec<T> = lows.iter().map(|x| x.unwrap_or(null)).collect();
    let high: Vec<T> = highs.iter().map(|x| x.unwrap_or(null)).collect();
    let groups = low.len();
    // sort_values(["_min", "_pid"], kind="stable"), NaN last
    let mut ranked: Vec<usize> = (0..groups).collect();
    ranked.sort_by(|&a, &b| low[a].order(low[b]).then_with(|| pids[a].cmp(&pids[b])));
    let mut rank = vec![0usize; groups];
    for (r, &g) in ranked.iter().enumerate() {
        rank[g] = r;
    }
    let row_part: Vec<usize> = label.iter().map(|&g| rank[g]).collect();
    // np.lexsort((patch_row, min, codes)), stable
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        row_part[a]
            .cmp(&row_part[b])
            .then_with(|| rows.low[a].order(rows.low[b]))
            .then_with(|| rows.patch_row[a].cmp(&rows.patch_row[b]))
    });
    let mut starts = vec![];
    for (i, &row) in order.iter().enumerate() {
        if i == 0 || row_part[row] != row_part[order[i - 1]] {
            starts.push(i);
        }
    }
    // D7: one step everywhere per partition, the middle of its sorted steps
    let mut step_row = vec![];
    let mut step = vec![];
    for p in 0..starts.len() {
        let end = starts.get(p + 1).copied().unwrap_or(n);
        let mut members: Vec<usize> = order[starts[p]..end].to_vec();
        members.sort_by(|&a, &b| step_order(rows.step[a], rows.step[b]));
        let middle = members[(members.len() - 1) / 2];
        step_row.push(middle);
        step.push(rows.step[middle]);
    }
    Partitions {
        order,
        starts,
        row_part,
        low: ranked.iter().map(|&g| low[g]).collect(),
        high: ranked.iter().map(|&g| high[g]).collect(),
        patch_row: ranked.iter().map(|&g| pids[g]).collect(),
        step_row,
        step,
    }
}

fn same<T: Label>(a: T, b: T) -> bool {
    // numpy's ==: NaN is unequal to itself
    !a.is_nan() && !b.is_nan() && a.order(b) == Ordering::Equal
}

impl<T: Label> Planner<T> {
    /// Partition the relation and give each partition its grid.
    ///
    /// `lat`, `own_min` and `own_max` are the kept rows' lattice
    /// (`_sample_lattices`), in relation order; `shifts` are `fit_grids`'
    /// `max_shift` and `max_drift`. A fill (`fill` names its
    /// dimension) keeps each stretch on its first row's grid.
    pub fn new(
        rows: Rows<T>,
        kinds: Kinds,
        lat: Lattice,
        own: (Vec<Option<T>>, Vec<Option<T>>),
        shifts: (f64, Option<f64>),
        fill: Option<&str>,
    ) -> Result<Planner<T>> {
        let n = rows.low.len();
        let parts = order_rows(&rows);
        let n_parts = parts.starts.len();
        let mod_after: Vec<bool> = (0..n)
            .map(|i| {
                rows.modified[i]
                    || !same(rows.lo[i], rows.low[i])
                    || !same(rows.hi[i], rows.high[i])
            })
            .collect();
        // the kept rows' places in relation order, which the lattice is in
        let mut place = vec![usize::MAX; n];
        let mut counted = 0;
        for (slot, &keep) in place.iter_mut().zip(&rows.keep) {
            if keep {
                *slot = counted;
                counted += 1;
            }
        }
        if lat.den.len() != counted || own.0.len() != counted || own.1.len() != counted {
            return Err(Error::text(
                Kind::Value,
                "a lattice row per kept row is needed",
            ));
        }
        let kept_rows: Vec<usize> = parts
            .order
            .iter()
            .copied()
            .filter(|&i| rows.keep[i])
            .collect();
        let codes: Vec<usize> = kept_rows.iter().map(|&i| parts.row_part[i]).collect();
        let mut offsets = vec![0usize; n_parts + 1];
        for &c in &codes {
            offsets[c + 1] += 1;
        }
        for p in 0..n_parts {
            offsets[p + 1] += offsets[p];
        }
        let klat = lat.take(&kept_rows.iter().map(|&i| place[i]).collect::<Vec<_>>());
        let kept = Kept {
            codes,
            offsets,
            own_min: kept_rows.iter().map(|&i| own.0[place[i]]).collect(),
            own_max: kept_rows.iter().map(|&i| own.1[place[i]]).collect(),
            first: kept_rows.iter().map(|&i| rows.first[i]).collect(),
            last: kept_rows.iter().map(|&i| rows.last[i]).collect(),
            count: kept_rows.iter().map(|&i| rows.count[i]).collect(),
            pos: kept_rows.iter().map(|&i| rows.pos[i]).collect(),
            lat: klat,
            rows: kept_rows,
        };
        let uniform = (0..n_parts)
            .map(|p| uniform_dtype(&rows, &parts, p))
            .collect();
        let mut planner = Planner {
            rows,
            kinds,
            parts,
            kept,
            grids: vec![],
            relabel: vec![],
            shift: vec![0.0; n],
            mod_after,
            uniform,
            filled: fill.is_some(),
        };
        match fill {
            Some(name) => planner.fill_grids(name)?,
            None => planner.fit_grids(shifts)?,
        }
        Ok(planner)
    }

    fn n_parts(&self) -> usize {
        self.parts.starts.len()
    }

    /// A label of the frame as the number numpy reads it.
    fn num(&self, x: T) -> Num {
        if self.kinds.frame_f32 {
            Num::f32(x.f() as f32)
        } else {
            x.num()
        }
    }

    fn kept_of<A: Copy>(&self, column: &[A]) -> Vec<A> {
        self.kept.rows.iter().map(|&i| column[i]).collect()
    }

    /// Each stretch's grid (`_fit_grids`).
    fn fit_grids(&mut self, shifts: (f64, Option<f64>)) -> Result<()> {
        let codes: Vec<i64> = self.kept.codes.iter().map(|&c| c as i64).collect();
        let own = self.kept_of(&self.rows.own);
        let narrow = self.kept_of(&self.rows.narrow);
        let forward = self.kept_of(&self.rows.forward);
        let dropped = self.kept_of(&self.rows.dropped);
        let k = &self.kept;
        let grid_rows = GridRows {
            codes: &codes,
            first: &k.first,
            last: &k.last,
            own: &own,
            pos: &k.pos,
            count: &k.count,
            narrow: &narrow,
            forward: &forward,
            dropped: &dropped,
        };
        let (grids, relabel, shift) = fit_grids(
            &grid_rows,
            self.n_parts(),
            &k.lat,
            self.kinds.label_ticks,
            self.kinds.label_time,
            shifts,
        )?;
        for (&i, s) in self.kept.rows.iter().zip(shift) {
            self.shift[i] = s;
        }
        self.grids = grids;
        self.relabel = relabel;
        Ok(())
    }
}

/// The length and overlap one partition is cut by.
#[derive(Clone, Copy)]
pub struct Cut {
    pub length: Num,
    pub overlap: Option<Num>,
    /// Windows start at whole multiples of the distance between them, not
    /// from the first label of their stretch.
    pub align: bool,
    /// The two count samples, along the positions of a stretch's grid.
    pub counted: bool,
}

impl Cut {
    /// Where the windows of a stretch whose first label is `low` begin.
    fn from(&self, low: Num) -> std::result::Result<Num, Refusal> {
        Ok(match self.align {
            true => aligned(low, self.length, self.overlap)?,
            false => low,
        })
    }
}

/// One output's slice of its stretch's grid (`_describe_pieces`).
#[derive(Clone, Copy, PartialEq, Default)]
pub enum Piece {
    /// Not relabelled: the output keeps its members' labels.
    #[default]
    Kept,
    /// The stretch has no grid: labels as recorded.
    Labels,
    /// Positions `first .. first + size` of its partition's grid.
    Slice { first: i64, size: i64 },
}

/// The plan's outputs and members.
#[derive(Default)]
pub struct Plan<T> {
    pub out_part: Vec<usize>,
    pub out_id: Vec<i64>,
    pub out_start: Vec<T>,
    pub out_stop: Vec<T>,
    pub out_piece: Vec<Piece>,
    pub out_dtypes: Vec<Vec<i64>>,
    pub out_adopted: Vec<bool>,
    pub out_grid: Vec<Option<Terms>>,
    pub m_out: Vec<i64>,
    pub m_row: Vec<usize>,
    pub m_part: Vec<usize>,
    pub m_lo: Vec<T>,
    pub m_hi: Vec<T>,
    pub m_modified: Vec<bool>,
    pub active: Vec<bool>,
    pub fed: Vec<i64>,
    pub sub_sample: Vec<bool>,
    /// The id of each partition's first window.
    pub first_id: Vec<i64>,
    /// The first window error, and the partition it stopped at.
    pub deferred: Option<(Refusal, usize)>,
}

/// One partition's outputs, filled in partition order.
#[derive(Default)]
struct Slot<T> {
    part: usize,
    ids: Vec<i64>,
    starts: Vec<T>,
    stops: Vec<T>,
    /// Each member's output (an index into `ids`), kept row, and trim.
    m_out: Vec<usize>,
    m_kept: Vec<usize>,
    m_lo: Vec<T>,
    m_hi: Vec<T>,
    pieces: Vec<Piece>,
    dtypes: Vec<Vec<i64>>,
}

/// The first and last position of each window on a grid.
type Positions = (Vec<i64>, Vec<i64>);

impl<T: Label> Planner<T> {
    /// The first and last position of each window on a stretch's grid
    /// (`_grid_windows`); None where the stretch is too short for one.
    fn grid_windows(
        &self,
        grid: &Grid,
        cut: Cut,
        keep: bool,
    ) -> std::result::Result<Option<Positions>, Refusal> {
        let count = grid.count();
        // `_numbers(np.asarray(...))`: numpy int64 or float64 scalars
        let strong = |x: Num| match x {
            Num::Int(..) | Num::PyInt(_) => Num::i64(whole(x)),
            _ => Num::f64(x.as_f64()),
        };
        let length = strong(cut.length);
        let hop = cut.overlap.map_or(Num::PyInt(0), strong);
        let (firsts, ends): (Vec<i64>, Vec<i64>) = match grid {
            Grid::Exact(g) => {
                let label = |k: i64| g.tick(k.into()) as i64;
                let (one, last, after) = (label(0), label(count - 1), label(count));
                let sign: i64 = if g.num > 0 { 1 } else { -1 };
                let step = (g.num.abs() / g.den) as i64;
                let low = Num::PyInt((sign * one).into());
                let Some((starts, stops, float)) = get_intervals(
                    (cut.from(low)? - low)?,
                    Num::PyInt((sign * (last - one)).into()),
                    length,
                    Some(hop),
                    Some(Num::PyInt(step.into())),
                    keep,
                    Some(Num::PyInt((sign * (after - last)).into())),
                    false,
                    false,
                )?
                else {
                    return Ok(None);
                };
                if g.num == 0 {
                    // a lone sample, whose step its ticks do not state
                    return Ok(Some((vec![0], vec![count - 1])));
                }
                // an integer label is in a window from the first tick at or past its edge
                let index = |x: Num| -> i64 {
                    let whole = if float {
                        x.as_f64().ceil() as i64
                    } else {
                        i64::from_num(x)
                    };
                    let edge = one as i128 + sign as i128 * whole as i128;
                    g.index_of(edge, true) as i64
                };
                (
                    starts.iter().map(|&x| index(x)).collect(),
                    stops.iter().map(|&x| index(x)).collect(),
                )
            }
            Grid::Float(g) => {
                let step = g.step.abs();
                let span = (count - 1) as f64 * step;
                let low = Num::PyFloat(g.label(0) * g.step.signum());
                let Some((starts, stops, _)) = get_intervals(
                    (cut.from(low)? - low)?,
                    Num::f64(span),
                    length,
                    Some(hop),
                    Some(Num::f64(step)),
                    keep,
                    None,
                    false,
                    false,
                )?
                else {
                    return Ok(None);
                };
                let at = |x: Num| (x.as_f64() / step - 1e-9).ceil() as i64;
                (
                    starts.iter().map(|&x| at(x)).collect(),
                    stops.iter().map(|&x| at(x)).collect(),
                )
            }
            Grid::None => unreachable!("only a stretch with a grid is cut on one"),
        };
        let mut out = (vec![], vec![]);
        for (f, e) in firsts.into_iter().zip(ends) {
            // (before the first sample only the first aligned window starts)
            let (first, last) = (f.max(0), (e - 1).min(count - 1));
            if last >= first && (f == first || keep) {
                out.0.push(first);
                out.1.push(last);
            }
        }
        Ok((!cut.align || !out.0.is_empty()).then_some(out))
    }

    /// A member's first and last label in its window `[start, end)`
    /// (`_member_samples`): edges not on the row's own labels move onto
    /// its lattice; a float row without one keeps the window's edges,
    /// moved in by a read's pad.
    fn member_samples(&self, k: usize, first: T, last: T, start: Num, end: Num) -> Result<(T, T)> {
        let lat = &self.kept.lat;
        let width = lat.width[k];
        let free = lat.stride_f[k] == 0.0;
        let inside = num_max(first, start);
        let (low, end_t) = (edge::<T>(inside), edge::<T>(end));
        let bump = if T::TICKS {
            T::from_i64(1)
        } else {
            T::from_f64(2.0 * GRID_SNAP_RTOL * width)
        };
        let on_grid = T::lattice(low, lat, k, false)?;
        let at_last = T::lattice(last.plus(bump), lat, k, true)?;
        let at_end = T::lattice(end_t, lat, k, true)?;
        let top = t_min(at_last, at_end);
        let eq = |a: Num, b: Option<T>| b.is_some_and(|b| a.num_eq(b.num()));
        let mut lo = if eq(inside, self.kept.own_min[k]) {
            low
        } else {
            on_grid
        };
        let mut hi = if at_last < at_end && eq(last.num(), self.kept.own_max[k]) {
            last
        } else {
            top
        };
        // a row's own label and a lattice label naming one sample differ by rounding
        if on_grid <= top && lo.order(hi) == Ordering::Greater {
            (lo, hi) = (hi, lo);
        }
        if !T::TICKS && free {
            let pad = READ_PAD * width;
            let (lowf, lastf, endf, bumpf) = (low.f(), last.f(), end_t.f(), bump.f());
            let inner = np_min(lowf + pad - bumpf, np_max(lastf, lowf - bumpf));
            let mut short = (endf - pad - bumpf).next_down();
            if lowf < endf - bumpf {
                short = np_max(short, lowf);
            }
            let lo_f = if first.num().lt(start) { inner } else { lowf };
            let hi_f = if last.num().lt(end) { lastf } else { short };
            lo = T::from_f64(lo_f);
            hi = T::from_f64(hi_f);
        }
        Ok((lo, hi))
    }
}

/// A window's edge as a label: an integer label is in a window from the
/// first at or past it.
fn edge<T: Label>(x: Num) -> T {
    match x {
        Num::Int(v, _) | Num::PyInt(v) if T::TICKS => T::from_i64(v as i64),
        _ if T::TICKS => T::from_f64(x.as_f64().ceil()),
        _ => T::from_f64(x.as_f64()),
    }
}

/// The extras a regular window reads of each kept row: whether its trim
/// is its own labels (`plain`) and its far edge with float slack.
struct Plain<T> {
    plain: Vec<bool>,
    edge: Vec<Num>,
    _t: std::marker::PhantomData<T>,
}

impl<T: Label> Planner<T> {
    fn plain(&self) -> Plain<T> {
        let k = &self.kept;
        let m = k.rows.len();
        let mut plain = vec![false; m];
        let mut edge = vec![Num::i64(0); m];
        for i in 0..m {
            let (lo, hi) = (self.rows.lo[k.rows[i]], self.rows.hi[k.rows[i]]);
            let own = |a: T, b: Option<T>| b.is_some_and(|b| same(a, b));
            plain[i] = k.lat.stride_f[i] == 0.0 || (own(lo, k.own_min[i]) && own(hi, k.own_max[i]));
            edge[i] = if T::TICKS {
                hi.num()
            } else {
                Num::f64(hi.f() + 2.0 * GRID_SNAP_RTOL * k.lat.width[i])
            };
        }
        Plain {
            plain,
            edge,
            _t: std::marker::PhantomData,
        }
    }

    /// The distinct dtypes of the kept rows given (or the partition's one).
    fn dtypes_of(&self, part: usize, kept: &[usize]) -> Vec<i64> {
        let Some(dtype) = self.rows.dtype.as_ref() else {
            return vec![];
        };
        if let Some(one) = self.uniform[part] {
            return vec![one];
        }
        let mut out: Vec<i64> = kept.iter().map(|&k| dtype[self.kept.rows[k]]).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Every row's dtype in a partition, kept or not.
    fn part_dtypes(&self, part: usize) -> Vec<i64> {
        let Some(dtype) = self.rows.dtype.as_ref() else {
            return vec![];
        };
        let p = &self.parts;
        let end = p.starts.get(part + 1).copied().unwrap_or(p.order.len());
        let mut out: Vec<i64> = p.order[p.starts[part]..end]
            .iter()
            .map(|&i| dtype[i])
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The members of one partition's windows over its envelopes, for a
    /// partition with no grid (the interval path of `build_chunk_plan`).
    fn interval_slot(
        &self,
        part: usize,
        ids: Vec<i64>,
        starts: &[Num],
        stops: &[Num],
        regular: bool,
        plain: &Plain<T>,
    ) -> Result<Slot<T>> {
        let k = &self.kept;
        let (a, b) = (k.offsets[part], k.offsets[part + 1]);
        let s1: Vec<Num> = (a..b).map(|i| self.rows.lo[k.rows[i]].num()).collect();
        let s2: Vec<Num> = (a..b).map(|i| self.rows.hi[k.rows[i]].num()).collect();
        let last_row = s1.len() as i64 - 1;
        let mut pairs: Vec<(usize, usize)> = vec![];
        for w in 0..starts.len() {
            let first = (search(&s1, starts[w], true, num_less) as i64 - 1).max(0);
            let mut last = (search(&s2, stops[w], false, num_less) as i64).min(last_row);
            if regular {
                last = last.min(search(&s1, stops[w], false, num_less) as i64 - 1);
            }
            for src in first..=last {
                pairs.push((w, a + src as usize));
            }
        }
        let lo_of = |k: usize| self.rows.lo[self.kept.rows[k]];
        let hi_of = |k: usize| self.rows.hi[self.kept.rows[k]];
        let mut lo: Vec<T> = vec![];
        let mut hi: Vec<T> = vec![];
        let mut none = vec![false; pairs.len()];
        if regular {
            let whole = pairs.iter().all(|&(w, src)| {
                plain.plain[src] && starts[w].le(lo_of(src).num()) && plain.edge[src].lt(stops[w])
            });
            for &(w, src) in &pairs {
                let (mut l, mut h) = if whole {
                    (lo_of(src), hi_of(src))
                } else {
                    self.member_samples(src, lo_of(src), hi_of(src), starts[w], stops[w])?
                };
                // a member whose row holds its labels is placed by them
                if let Some(held) = &self.rows.labels[self.kept.rows[src]] {
                    let window = (edge::<T>(starts[w]), edge::<T>(stops[w]));
                    match super::labels::placed(held, lo_of(src), window.0, window.1) {
                        Some(found) => (l, h) = found,
                        None => none[lo.len()] = true,
                    }
                }
                lo.push(l);
                hi.push(h);
            }
        } else {
            for &(w, src) in &pairs {
                lo.push(t_max(lo_of(src), T::from_num(starts[w])));
                hi.push(t_min(hi_of(src), T::from_num(stops[w])));
            }
        }
        // a member whose window holds none of its samples drops (#1008)
        let mut slot = Slot {
            part,
            ..Default::default()
        };
        let mut members: Vec<Vec<usize>> = vec![vec![]; starts.len()];
        for (i, &(w, src)) in pairs.iter().enumerate() {
            if lo[i] <= hi[i] && !none[i] {
                members[w].push(slot.m_out.len());
                slot.m_out.push(w);
                slot.m_kept.push(src);
                slot.m_lo.push(lo[i]);
                slot.m_hi.push(hi[i]);
            }
        }
        // only fed outputs are published; every output has a member
        let mut index = vec![usize::MAX; starts.len()];
        for (w, held) in members.iter().enumerate() {
            if held.is_empty() {
                continue;
            }
            index[w] = slot.ids.len();
            slot.ids.push(ids[w]);
            let (start, stop) = if regular {
                // an output's envelope is its members' first and last samples
                let mut s = slot.m_lo[held[0]];
                let mut e = slot.m_hi[held[0]];
                for &m in &held[1..] {
                    s = t_min(s, slot.m_lo[m]);
                    e = t_max(e, slot.m_hi[m]);
                }
                (s, e)
            } else {
                (T::from_num(starts[w]), T::from_num(stops[w]))
            };
            slot.starts.push(start);
            slot.stops.push(stop);
            slot.pieces.push(Piece::Labels);
            let kept: Vec<usize> = held.iter().map(|&m| slot.m_kept[m]).collect();
            slot.dtypes.push(self.dtypes_of(part, &kept));
        }
        slot.m_out = slot.m_out.iter().map(|&w| index[w]).collect();
        Ok(slot)
    }

    /// The members of every gridded stretch's windows at once
    /// (`_grid_members`), each pair's window and kept row with the row's
    /// own first and last label inside it, for the caller to order by
    /// window then row; a float one between the row's ends moved out as a
    /// rider's is (`outward`), unless the row's grid needs no rounding.
    fn grid_members(&self, windows: &[(usize, i64, i64)]) -> Result<Vec<(usize, usize, T, T)>> {
        let k = &self.kept;
        let n_parts = self.n_parts();
        let mut offsets = vec![-(1i64 << 62); n_parts];
        let mut total = 0i64;
        for (offset, grid) in offsets.iter_mut().zip(&self.grids) {
            if grid.is_some() {
                *offset = total;
            }
            total += grid.count();
        }
        let m = k.rows.len();
        let flat: Vec<i64> = (0..m).map(|i| offsets[k.codes[i]] + k.pos[i]).collect();
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by_key(|&i| flat[i]);
        let sorted: Vec<i64> = order.iter().map(|&i| flat[i]).collect();
        let tops: Vec<i64> = order.iter().map(|&i| flat[i] + k.count[i] - 1).collect();
        let mut pairs: Vec<(usize, usize, i64, i64)> = vec![];
        for (w, &(part, first, last)) in windows.iter().enumerate() {
            let (low, high) = (offsets[part] + first, offsets[part] + last);
            let a = search(&tops, low, false, |x, y| x < y);
            let b = search(&sorted, high, true, |x, y| x < y);
            for &src in &order[a..b] {
                let (at, size) = (flat[src], k.count[src]);
                pairs.push((w, src, low.max(at) - at, high.min(at + size - 1) - at));
            }
        }
        let own: Vec<f64> = pairs
            .iter()
            .map(|&(_, s, _, _)| self.rows.own[k.rows[s]])
            .collect();
        let sign: Vec<i64> = pairs
            .iter()
            .map(|&(_, s, _, _)| self.rows.forward[k.rows[s]])
            .collect();
        let rows: Vec<usize> = pairs.iter().map(|&(_, s, _, _)| s).collect();
        let begin: Vec<T> = rows.iter().map(|&s| k.first[s]).collect();
        let narrow: Vec<bool> = rows.iter().map(|&s| self.rows.narrow[k.rows[s]]).collect();
        // a row's own labels where the index records its file's grid
        let recorded: Vec<Option<&(FloatGrid, DType)>> = rows
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let ends = (begin[i].f(), k.last[s].f());
                let held = self.rows.recorded[k.rows[s]].as_ref().filter(|_| !T::TICKS);
                held.filter(|(g, _)| sharp(own[i], narrow[i], ends, grid_scale(g)))
            })
            .collect();
        let loose: Vec<bool> = (0..pairs.len())
            .map(|i| {
                let s = rows[i];
                let exact = exact_grid(begin[i].f(), own[i], k.count[s] as f64, narrow[i]);
                !T::TICKS && own[i].is_finite() && !exact && recorded[i].is_none()
            })
            .collect();
        let mut edges = vec![];
        for after in [true, false] {
            let guess: Vec<f64> = pairs
                .iter()
                .zip(&own)
                .map(|(&(_, _, l0, l1), &own)| {
                    let local = if after { l0 } else { l1 };
                    (local as f64 + if after { -0.5 } else { 0.5 }) * own
                })
                .collect();
            let labels = k
                .lat
                .own_label_at(&guess, &rows, &sign, &begin, &own, after, false)?;
            // forward numbers: the first label moves down
            let toward = if after { -1.0 } else { 1.0 };
            let edge: Vec<T> = pairs
                .iter()
                .enumerate()
                .map(|(i, &(_, s, l0, l1))| {
                    let at_edge = if after { l0 == 0 } else { l1 == k.count[s] - 1 };
                    let whole = if after { k.first[s] } else { k.last[s] };
                    let label = match loose[i] {
                        true => {
                            let scale = k.first[s].f().abs().max(k.last[s].f().abs());
                            T::from_f64(outward(labels[i].f(), scale, own[i], narrow[i], toward))
                        }
                        false => labels[i],
                    };
                    let value = if at_edge { whole } else { label }.signed(sign[i]);
                    match recorded[i] {
                        Some((g, d)) => nearest_label(g, d, value.f()).map_or(value, T::from_f64),
                        None => value,
                    }
                })
                .collect();
            edges.push(edge);
        }
        Ok(pairs
            .iter()
            .enumerate()
            .map(|(i, &(w, s, _, _))| {
                (
                    w,
                    s,
                    t_min(edges[0][i], edges[1][i]),
                    t_max(edges[0][i], edges[1][i]),
                )
            })
            .collect())
    }
}

/// A float label rounded to the stored float32, if it is one.
fn stored(x: f64, f32: bool) -> f64 {
    if f32 { f64::from(x as f32) } else { x }
}

impl<T: Label> Planner<T> {
    /// A grid's label at a position, as a label of the frame's kind.
    fn grid_label(&self, grid: &Grid, index: i64) -> T {
        match grid {
            Grid::Exact(g) => T::from_i64(g.tick(index.into()) as i64),
            Grid::Float(g) => T::from_f64(stored(g.label(index), self.kinds.label_f32)),
            Grid::None => unreachable!("a window on a grid"),
        }
    }

    /// Cut each partition's windows and map them onto the rows feeding
    /// them. `cuts` holds each partition's length and overlap (None
    /// merges); partitions from `stop_at` on are not cut, as a length
    /// which could not be resolved stops the plan there.
    pub fn plan(&self, cuts: Option<&[Cut]>, keep: bool, stop_at: usize) -> Result<Plan<T>> {
        let n_parts = self.n_parts();
        let regular = cuts.is_some();
        let plain = self.plain();
        let mut plan = Plan {
            active: vec![false; n_parts],
            fed: vec![0; n_parts],
            sub_sample: vec![false; n_parts],
            first_id: vec![0; n_parts],
            ..Default::default()
        };
        let mut slots: Vec<Slot<T>> = vec![];
        // gridded slots, with each window's first and last position
        let mut pending: Vec<(usize, Vec<i64>, Vec<i64>)> = vec![];
        let mut next_id = 0i64;
        let time = self.kinds.time;
        let below = |length: Num, step: Option<Num>| -> Result<bool> {
            let Some(step) = step else { return Ok(false) };
            if length.is_time() && !time {
                // numpy has no comparison of a duration with a number
                let template = "ufunc 'less' did not contain a loop with signature matching \
                                types ({!r}, {!r}) -> None";
                let args = vec![Arg::DType(length.dtype()), Arg::DType(step.dtype())];
                return Err(Error::new(Kind::Type, template, args));
            }
            Ok(length.lt(step.abs()))
        };
        for part in 0..n_parts.min(stop_at) {
            plan.first_id[part] = next_id;
            let step = self.parts.step[part];
            let grid = &self.grids[part];
            if grid.is_some() {
                let (firsts, lasts) = match cuts {
                    None => (vec![0], vec![grid.count() - 1]),
                    Some(cuts) => {
                        let cut = cuts[part];
                        let found = if cut.counted {
                            let places = ExactGrid::new(0, 1, 1, grid.count(), 0, 0)?;
                            self.grid_windows(&Grid::Exact(places), cut, keep)
                        } else {
                            plan.sub_sample[part] = below(cut.length, step)?;
                            self.grid_windows(grid, cut, keep)
                        };
                        match found {
                            Ok(Some(x)) => x,
                            Ok(None) => continue,
                            Err(e) => {
                                plan.deferred = Some((e, part));
                                break;
                            }
                        }
                    }
                };
                plan.active[part] = true;
                let ids: Vec<i64> = (next_id..next_id + firsts.len() as i64).collect();
                next_id += firsts.len() as i64;
                pending.push((slots.len(), firsts, lasts));
                slots.push(Slot {
                    part,
                    ids,
                    ..Default::default()
                });
                continue;
            }
            // a float32 frame's envelopes are numpy float32 scalars
            let (low, high) = (
                self.num(self.parts.low[part]),
                self.num(self.parts.high[part]),
            );
            let (starts, stops) = match cuts {
                None => (vec![low], vec![high]),
                Some(cuts) => {
                    let cut = cuts[part];
                    plan.sub_sample[part] = below(cut.length, step)?;
                    // interval arithmetic is over (direction-free) envelope
                    // values; a descending coordinate's negative step would
                    // invert the final partial interval
                    let cell = step.map(Num::abs);
                    // a stretch with no step has no partial window
                    let keep = keep || step.is_none_or(Num::is_null);
                    let found = cut.from(low).and_then(|from| {
                        get_intervals(
                            from,
                            high,
                            cut.length,
                            cut.overlap,
                            cell,
                            keep,
                            cell,
                            self.kinds.time,
                            self.kinds.label_f32,
                        )
                    });
                    match found {
                        Ok(Some((mut starts, mut stops, _))) => {
                            // the first aligned window may lack its beginning
                            let lacks = |first: Num| {
                                Ok::<_, Error>((first + cell.expect("a step"))?.le(low))
                            };
                            if cut.align && !keep && lacks(starts[0])? {
                                starts.remove(0);
                                stops.remove(0);
                            }
                            if starts.is_empty() {
                                continue;
                            }
                            (starts, stops)
                        }
                        Ok(None) => continue,
                        Err(e) => {
                            plan.deferred = Some((e, part));
                            break;
                        }
                    }
                }
            };
            plan.active[part] = true;
            let ids: Vec<i64> = (next_id..next_id + starts.len() as i64).collect();
            next_id += starts.len() as i64;
            let slot = self.interval_slot(part, ids, &starts, &stops, regular, &plain)?;
            plan.fed[part] = slot.ids.len() as i64;
            slots.push(slot);
        }
        if !pending.is_empty() {
            self.fill_pending(&mut slots, &pending, &mut plan)?;
        }
        self.assemble(slots, &mut plan)?;
        Ok(plan)
    }

    /// Every gridded slot's members, envelopes and pieces at once.
    fn fill_pending(
        &self,
        slots: &mut [Slot<T>],
        pending: &[(usize, Vec<i64>, Vec<i64>)],
        plan: &mut Plan<T>,
    ) -> Result<()> {
        let mut windows: Vec<(usize, i64, i64)> = vec![];
        let mut edges = vec![0usize];
        for (slot, firsts, lasts) in pending {
            let part = slots[*slot].part;
            for (&f, &l) in firsts.iter().zip(lasts) {
                windows.push((part, f, l));
            }
            edges.push(windows.len());
        }
        let mut pairs = self.grid_members(&windows)?;
        let mut fed = vec![false; windows.len()];
        for &(w, ..) in &pairs {
            fed[w] = true;
        }
        // a window inside a filled gap reads one sample of its stretch's
        // nearest row; every other position belongs to a row
        let alone: Vec<bool> = fed.iter().map(|&x| !x).collect();
        for (w, &(part, first, _)) in windows.iter().enumerate() {
            if alone[w] {
                assert!(self.filled, "every window on a grid is fed");
                let (row, edge) = self.lone(part, first);
                pairs.push((w, row, edge, edge));
            }
        }
        pairs.sort_by_key(|&(w, s, ..)| (w, s));
        let mut held: Vec<Vec<usize>> = vec![vec![]; windows.len()];
        for (i, &(w, _, _, _)) in pairs.iter().enumerate() {
            held[w].push(i);
        }
        for (num, (slot, firsts, lasts)) in pending.iter().enumerate() {
            let slot = &mut slots[*slot];
            let part = slot.part;
            let grid = &self.grids[part];
            let moved = self.relabel[part];
            for (j, w) in (edges[num]..edges[num + 1]).enumerate() {
                let members = &held[w];
                let (e0, e1) = (
                    self.grid_label(grid, firsts[j]),
                    self.grid_label(grid, lasts[j]),
                );
                let (start, stop) = if moved {
                    (t_min(e0, e1), t_max(e0, e1))
                } else {
                    let mut s = pairs[members[0]].2;
                    let mut e = pairs[members[0]].3;
                    for &m in &members[1..] {
                        s = t_min(s, pairs[m].2);
                        e = t_max(e, pairs[m].3);
                    }
                    (s, e)
                };
                slot.starts.push(start);
                slot.stops.push(stop);
                slot.pieces.push(if moved {
                    Piece::Slice {
                        first: firsts[j],
                        size: lasts[j] - firsts[j] + 1,
                    }
                } else {
                    Piece::Kept
                });
                // an all-fill window takes its stretch's dtype, rows wholly
                // inside others included, not its donor's
                let kept: Vec<usize> = members.iter().map(|&m| pairs[m].1).collect();
                slot.dtypes.push(match alone[w] {
                    true => self.part_dtypes(part),
                    false => self.dtypes_of(part, &kept),
                });
                for &m in members {
                    slot.m_out.push(j);
                    slot.m_kept.push(pairs[m].1);
                    slot.m_lo.push(pairs[m].2);
                    slot.m_hi.push(pairs[m].3);
                }
            }
            plan.fed[part] = slot.ids.len() as i64;
        }
        Ok(())
    }

    /// The plan's outputs and members from its slots, in partition order,
    /// with each output's piece of its stretch's grid and its carried grid.
    fn assemble(&self, slots: Vec<Slot<T>>, plan: &mut Plan<T>) -> Result<()> {
        let k = &self.kept;
        for slot in slots {
            let base = plan.out_id.len();
            for (j, &id) in slot.ids.iter().enumerate() {
                plan.out_part.push(slot.part);
                plan.out_id.push(id);
                plan.out_start.push(slot.starts[j]);
                plan.out_stop.push(slot.stops[j]);
                plan.out_piece.push(slot.pieces[j]);
                plan.out_dtypes.push(slot.dtypes[j].clone());
                plan.out_adopted.push(true);
            }
            for (i, &j) in slot.m_out.iter().enumerate() {
                let kept = slot.m_kept[i];
                let row = k.rows[kept];
                let (lo, hi) = (slot.m_lo[i], slot.m_hi[i]);
                let unchanged = same(lo, self.rows.low[row])
                    && same(hi, self.rows.high[row])
                    && !self.mod_after[row];
                plan.m_out.push(slot.ids[j]);
                plan.m_row.push(row);
                plan.m_part.push(slot.part);
                plan.m_lo.push(lo);
                plan.m_hi.push(hi);
                plan.m_modified.push(!unchanged);
                // an output only of adopted samples states no step, as they don't
                plan.out_adopted[base + j] &= self.rows.adopted[row];
            }
        }
        plan.out_grid = self.carried_grids(plan)?;
        Ok(())
    }

    /// Each output's exact grid (`_describe_pieces`, then `_carry_grids`):
    /// a fractional stretch grid's slice, or for an output it does not
    /// relabel, the one grid its members' samples lie on.
    fn carried_grids(&self, plan: &Plan<T>) -> Result<Vec<Option<Terms>>> {
        let n = plan.out_id.len();
        let mut out: Vec<Option<Terms>> = vec![None; n];
        for (i, slot) in out.iter_mut().enumerate() {
            if let (Piece::Slice { first, size }, Grid::Exact(g)) =
                (plan.out_piece[i], &self.grids[plan.out_part[i]])
            {
                let piece = g.sliced(first as i128, 1, size)?;
                if g.den > 1 && piece.den > 1 {
                    *slot = Some(Terms::of(&piece, size));
                }
            }
        }
        let fitted: Vec<bool> = plan.out_piece.iter().map(|&p| p != Piece::Kept).collect();
        let Some(grids) = self.rows.grid.as_ref() else {
            return Ok(out);
        };
        if fitted.iter().all(|&x| x) || !T::TICKS {
            // only whole labels state a grid `grid_fits` reads
            return Ok(out);
        }
        let kept = &self.kept;
        let mut on: Vec<Option<OnGrid>> = grids.iter().map(|_| None).collect();
        for (&row, (&first, &stride)) in
            (kept.rows.iter()).zip(kept.lat.base_i.iter().zip(&kept.lat.stride_i))
        {
            // (no stride where nothing says where a row's samples start)
            on[row] = grids[row]
                .filter(|_| stride != 0)
                .and_then(|g| OnGrid::of(&g, first));
        }
        let members = Members {
            out: plan.m_out.clone(),
            row: plan.m_row.clone(),
            lo: plan.m_lo.iter().map(|x| x.as_i128()).collect(),
            hi: plan.m_hi.iter().map(|x| x.as_i128()).collect(),
        };
        let starts: Vec<i128> = plan.out_start.iter().map(|x| x.as_i128()).collect();
        let stops: Vec<i128> = plan.out_stop.iter().map(|x| x.as_i128()).collect();
        let carried = carry_grids(&on, &members, &plan.out_id, &starts, &stops);
        Ok(out
            .into_iter()
            .zip(carried)
            .zip(&fitted)
            .map(|((own, carried), &fitted)| if fitted { own } else { carried })
            .collect())
    }
}

/// The exact grid a row's samples lie on: its labels are
/// `(ideal + k * num) // den` ticks.
pub struct OnGrid {
    num: i128,
    den: i128,
    ideal: i128,
}

impl OnGrid {
    /// A grid, by the least label of the coordinate it counts; None for a
    /// single sample's of no step.
    pub fn of(grid: &Terms, least: i64) -> Option<OnGrid> {
        let den = i128::from(grid.den);
        (grid.num != 0).then(|| OnGrid {
            num: i128::from(grid.num),
            den,
            ideal: i128::from(least) * den + i128::from(grid.first_phase()),
        })
    }

    /// What rows on one lattice share.
    fn kind(&self) -> (i128, i128, i128) {
        (self.num, self.den, self.ideal.rem_euclid(self.num.abs()))
    }

    /// The grid of the samples labelled from `low` to `high`.
    pub fn part(&self, low: i128, high: i128) -> Terms {
        let (first, last) = self.span(low, high);
        Terms {
            num: self.num as i64,
            den: self.den as i64,
            phase: (self.ideal + first * self.num).rem_euclid(self.den) as i64,
            count: (last - first + 1) as i64,
        }
    }

    /// The least and greatest of the labels from `low` to `high`, which
    /// stay where none lies between them.
    pub fn labels(&self, low: i128, high: i128) -> (i128, i128) {
        let (first, last) = self.span(low, high);
        let at = |k: i128| (self.ideal + k * self.num).div_euclid(self.den);
        match first <= last {
            true => (at(first).min(at(last)), at(first).max(at(last))),
            false => (low, high),
        }
    }

    /// The first and last sample labelled from `low` to `high`
    /// (`_lattice_span`).
    fn span(&self, low: i128, high: i128) -> (i128, i128) {
        let OnGrid { num, den, ideal } = *self;
        let (top, bottom) = ((high + 1) * den - ideal, low * den - ideal);
        let fl = |a: i128, b: i128| checked_floor_div(a, b).unwrap_or(0);
        match num > 0 {
            true => (-fl(-bottom, num), -fl(-top, num) - 1),
            false => (fl(top, num) + 1, fl(bottom, num)),
        }
    }
}

/// A plan's members: each one's output, row and trim, in ticks.
#[derive(Default)]
pub struct Members {
    pub out: Vec<i64>,
    pub row: Vec<usize>,
    pub lo: Vec<i128>,
    pub hi: Vec<i128>,
}

/// Give outputs on one exact grid the grid of their samples (`_carry_grids`).
///
/// A whole-tick envelope cannot restate a fractional step, so a later plan
/// over the output would cut on a drifting lattice. A grid's labels are
/// `(ideal + k * num) // den` ticks; members on one lattice share num,
/// den and ideal origin modulo num. A grid counts only where the output's
/// members hold every sample once; `rows` gives each row's, where it says
/// where its samples start.
pub fn carry_grids(
    rows: &[Option<OnGrid>],
    members: &Members,
    out_id: &[i64],
    starts: &[i128],
    stops: &[i128],
) -> Vec<Option<Terms>> {
    let index: HashMap<i64, usize> = out_id.iter().enumerate().map(|(i, &x)| (x, i)).collect();
    let mut held: Vec<Vec<usize>> = vec![vec![]; out_id.len()];
    for (i, id) in members.out.iter().enumerate() {
        if let Some(&o) = index.get(id) {
            held[o].push(i);
        }
    }
    let carried = |(o, held): (usize, &mut Vec<usize>)| {
        let on = |i: &usize| rows[members.row[*i]].as_ref();
        let first = held.first().and_then(on)?;
        let alike = |i| on(i).is_some_and(|x| x.kind() == first.kind());
        if !held.iter().all(alike) {
            return None;
        }
        held.sort_by_key(|&i| (members.lo[i], members.hi[i]));
        let apart = |w: &[usize]| members.hi[w[0]] < members.lo[w[1]];
        let count = |i: &usize| first.part(members.lo[*i], members.hi[*i]).count;
        let grid = first.part(starts[o], stops[o]);
        // a fill the members do not hold is padded on whole ticks, off the grid,
        // and joined patches that overlap hold some samples twice
        let whole = grid.count == held.iter().map(count).sum::<i64>();
        (whole && held.windows(2).all(apart)).then_some(grid)
    };
    held.iter_mut().enumerate().map(carried).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_sort_with_nulls_last_as_numpy_sorts_nan() {
        let mut steps = [None, Some(Num::f64(2.0)), None, Some(Num::f64(1.0))];
        steps.sort_by(|a, b| step_order(*a, *b));
        let shown: Vec<Option<f64>> = steps.iter().map(|s| s.map(|x| x.as_f64())).collect();
        assert_eq!(shown, [Some(1.0), Some(2.0), None, None]);
    }
}
