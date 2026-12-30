//! A plan's outputs as a spool keeps them, to assemble when a row loads
//! (spool.md §4): the rows the plan was made over, each output's members
//! and its slice of its stretch's grid; the window and trims each member
//! is read with, and the order members join in. The bindings read each
//! member and merge them; what to read and in what order is decided here.

pub mod collapse;
mod cut_coords;
pub mod frames;
pub mod over;

use std::sync::Arc;

use arrow_array::Array;

use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::Linspace;
use crate::plan::along::Origin;
use crate::plan::output::{Conflict, Member, Mode, Stretch};
use crate::relation::codec::{self, Malformed, R, Read, W};
use crate::relation::defs::{Bound, Terms};
use crate::relation::{CoordCol, Family, Relation};
use crate::values::Erased;
use crate::values::exact::gcd;
use crate::values::tolerance::READ_PAD;

/// A plan's outputs, and what assembles each from its members.
#[derive(Clone)]
pub struct Planned {
    pub mode: Mode,
    /// Rows per output, for a concatenation.
    pub count: Option<usize>,
    pub conflict: Conflict,
    /// The rows the members are, of the spool the plan was made over.
    pub rows: Arc<Relation>,
    pub dim: String,
    /// A collapsed plan, whose members load from their sources without
    /// the parent's selections, which their windows already state.
    pub raw: bool,
    /// Per row: the row keeps its source's own range along the dimension,
    /// as dascore's member rows do (`_with_source_range`); None where
    /// the plan's selections withhold it from every row.
    pub ranged: Option<Vec<bool>>,
    /// Per row: where its samples along the dimension count from
    /// (`_{dim}_source_envelope`): its source's first label, or that of a
    /// segment a plan cut it from.
    pub origins: Vec<Origin>,
    /// Per row: its envelope along the dimension is in the units a plan
    /// restated it in, not its source's (`_{dim}_units_source`).
    pub restated: Vec<bool>,
    /// Each output's slice of its stretch's grid, for a chunk.
    pub stretches: Vec<Option<Stretch>>,
    /// Each output's members, in plan order.
    pub members: Vec<Vec<Member>>,
    /// Some member stated no step before `kept` left outputs out.
    pub left_unstepped: bool,
    /// Some output moved times before `kept` left outputs out.
    pub left_moved: bool,
}

/// The options a plan's outputs merge with, as dascore's merge takes
/// them: the attrs policy, the seam tolerance and shift, and a fill's
/// value. The tolerance and the value are the bindings' own.
#[derive(Clone)]
pub struct Merge {
    pub conflict: Conflict,
    /// dascore's `GapTolerance`, as resolved; None where none was given.
    pub tolerance: Option<Erased>,
    pub max_shift: f64,
    /// A fill's value, which its outputs' gaps are filled with.
    pub fill: Option<Erased>,
}

impl Merge {
    /// The values only these options hold (`Residuals::sole_values`).
    pub fn sole_values(&self) -> Vec<&Erased> {
        let held = [&self.tolerance, &self.fill];
        let sole = |v: &&Erased| Arc::strong_count(v) == 1;
        held.into_iter().flatten().filter(sole).collect()
    }
}

/// A member's range along one of its row's dimensions, as a read takes it
/// for a hint or a load trims to: its ends, and whether ticks are
/// absolute times (None for numbers and text, whose ticks are whole
/// numbers).
#[derive(Clone, Debug, PartialEq)]
pub struct Trim {
    pub dim: String,
    pub lo: Option<Bound>,
    pub hi: Option<Bound>,
    pub time: Option<bool>,
}

/// The last whole number, on the side `next` steps to, that rounds to the
/// float `x`; None past int64.
fn rounding(x: f64, next: fn(f64) -> f64) -> Option<i64> {
    let (at, to) = (x as i128, next(x) as i128);
    let half = at + (to - at) / 2;
    let last = match half as f64 == x {
        true => half,
        false => half - (to - at).signum(),
    };
    i64::try_from(last).ok()
}

/// Row `i`'s bound along a coordinate, `next` stepping out of its range:
/// one of whole-number labels past 2^53 as the first or last whole number
/// that rounds to it, in ticks. The plan holds labels in float64, an even
/// grid compares them exactly.
fn unrounded(c: &CoordCol, i: usize, bound: Bound, next: fn(f64) -> f64) -> Bound {
    let ints = c.dtype.is_valid(i) && matches!(c.dtype.value(i), "int64" | "uint64");
    match bound {
        Bound::Num(x) if ints && x.abs() >= 2f64.powi(53) => {
            rounding(x, next).map_or(bound, Bound::Ticks)
        }
        _ => bound,
    }
}

/// Row `i`'s ends along a coordinate beside the plan's, as a load trims it
/// to them.
pub fn ends(c: &CoordCol, i: usize) -> (Option<Bound>, Option<Bound>) {
    (
        c.lo.get(i).map(|b| unrounded(c, i, b, f64::next_down)),
        c.hi.get(i).map(|b| unrounded(c, i, b, f64::next_up)),
    )
}

impl Planned {
    /// Whether a member's ticks along the dimension are absolute times;
    /// None where its ends are not ticks.
    pub fn time(&self, m: &Member) -> Option<bool> {
        matches!(m.lo, Bound::Ticks(_)).then(|| {
            self.rows
                .coords_named(&self.dim)
                .any(|c| c.held(m.row) && c.family == Family::Time)
        })
    }

    /// A member's window as a load trims it, where its row was cut: a float
    /// bound known only to rounding widened by a tenth of a step
    /// (`_row_bounds`), and one with no step as `unrounded` has it. None of
    /// text, which no range cuts.
    pub fn window(&self, m: &Member) -> Option<(Bound, Bound)> {
        if !m.modified || matches!(m.lo, Bound::Str(_)) {
            return None;
        }
        let pad = match (&m.lo, &m.step) {
            (Bound::Num(_), Some(Bound::Num(s))) if !s.is_nan() => s.abs() * READ_PAD,
            _ => 0.0,
        };
        let held = self.rows.coords_named(&self.dim).find(|c| c.held(m.row));
        let widened = |b: &Bound, by: f64, next| match (b, held) {
            (Bound::Num(x), _) if pad != 0.0 => Bound::Num(x + by),
            (b, Some(c)) => unrounded(c, m.row, b.clone(), next),
            (b, None) => b.clone(),
        };
        Some((
            widened(&m.lo, -pad, f64::next_down),
            widened(&m.hi, pad, f64::next_up),
        ))
    }

    /// A member's ranges along each of its row's dimensions where the row
    /// was cut, the plan's own its window unless the source spells its units
    /// otherwise (`PlanResolver._load_member`): a collapsed plan's member is
    /// read with them as hints, and one loaded under a sample or relative
    /// selection is trimmed to them after. Of the other dimensions only those
    /// `told` holds for: one that no selection names was cut by what rides
    /// it, which no range says.
    pub fn trims<E>(
        &self,
        m: &Member,
        mut told: impl FnMut(&str) -> Result<bool, E>,
    ) -> Result<Vec<Trim>, E> {
        let (rel, i) = (&self.rows, m.row);
        let cut = m.modified || (self.mode == Mode::Concat && rel.rows.modified.value(i));
        if !cut || !rel.rows.dims.is_valid(i) {
            return Ok(vec![]);
        }
        let mut out = vec![];
        for dim in rel.rows.dims.value(i).split(',').filter(|d| !d.is_empty()) {
            let held = rel.coords_named(dim).find(|c| c.held(i));
            if dim == self.dim {
                let Some((lo, hi)) = self.window(m) else {
                    continue;
                };
                let own = held.and_then(|c| c.units.is_valid(i).then(|| c.units.value(i)));
                let same = m.units.is_none() || own == m.units.as_deref();
                if same && !self.restated[i] {
                    let time = self.time(m);
                    out.push(Trim {
                        dim: dim.into(),
                        lo: Some(lo),
                        hi: Some(hi),
                        time,
                    });
                }
                continue;
            }
            // no range cuts text, and one of the whole extent cuts nothing,
            // where a read by it would lose the labels that are NaN
            let Some(c) = held.filter(|c| c.family != Family::Str) else {
                continue;
            };
            let (lo, hi, def) = (c.lo.get(i), c.hi.get(i), rel.defs.get(c.def.value(i)));
            if (&lo, &hi) == (&def.min, &def.max) || !told(dim)? {
                continue;
            }
            let (lo, hi) = ends(c, i);
            out.push(Trim {
                dim: dim.into(),
                lo,
                hi,
                time: (c.family != Family::Num).then_some(c.family == Family::Time),
            });
        }
        Ok(out)
    }

    /// Whether a member states no step along the dimension, of the outputs
    /// left out too.
    pub fn unstepped(&self) -> bool {
        self.left_unstepped || self.members.iter().flatten().any(|m| m.step.is_none())
    }

    /// Whether an output labels times off where its members end: its
    /// stretch's grid holds no such label. Of the outputs left out too.
    pub fn moves_times(&self) -> bool {
        let off = |grid: &ExactGrid, m: &Member| {
            [&m.lo, &m.hi].into_iter().any(|end| match end {
                Bound::Ticks(x) if grid.num != 0 => {
                    let x = i128::from(*x);
                    grid.tick(grid.index_of(x, true)) != x
                }
                _ => false,
            })
        };
        let mut outputs = self.stretches.iter().zip(&self.members);
        self.left_moved
            || outputs.any(|(stretch, members)| match stretch {
                Some(Stretch::Exact { grid, .. }) => members.iter().any(|m| off(grid, m)),
                _ => false,
            })
    }

    /// Whether an output's labels run down: a member steps down, or the grid
    /// they are a slice of does, which members of one sample, stating no
    /// step, do not tell.
    pub fn descends(&self, output: usize) -> bool {
        let stretch = self.stretches[output].as_ref();
        let steps_down = |m: &Member| match m.step {
            Some(Bound::Num(x)) => x < 0.0,
            Some(Bound::Ticks(x)) => x < 0,
            _ => false,
        };
        self.members[output].iter().any(steps_down)
            || match stretch {
                Some(Stretch::Exact { grid, .. }) => grid.num < 0,
                Some(Stretch::Float { grid, .. }) => grid.step < 0.0,
                Some(Stretch::Labels) | None => false,
            }
    }

    /// An output's members in the order its coordinate runs, by their first
    /// labels.
    pub fn order(&self, output: usize) -> Vec<usize> {
        let descending = self.descends(output);
        let members = &self.members[output];
        // ticks compare exactly; text, and a NaN, keep the members' order
        let mut order: Vec<usize> = (0..members.len()).collect();
        order.sort_by(|&a, &b| {
            let o = match (&members[a].lo, &members[b].lo) {
                (Bound::Str(_), Bound::Str(_)) => None,
                (x, y) => x.partial_cmp(y),
            };
            let o = o.unwrap_or(std::cmp::Ordering::Equal);
            if descending { o.reverse() } else { o }
        });
        order
    }

    /// The plan with only these outputs' members and the rows they draw
    /// on, renumbered, as a pickle of a view presenting those outputs holds
    /// it; the other outputs keep their places, empty.
    pub fn kept(&self, outputs: &std::collections::HashSet<usize>) -> Planned {
        let mut rows: Vec<usize> = self
            .members
            .iter()
            .enumerate()
            .filter(|(o, _)| outputs.contains(o))
            .flat_map(|(_, held)| held.iter().map(|m| m.row))
            .collect();
        rows.sort_unstable();
        rows.dedup();
        let at: std::collections::HashMap<usize, usize> =
            rows.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        let pick = |v: &[bool]| rows.iter().map(|&i| v[i]).collect::<Vec<_>>();
        let members = self
            .members
            .iter()
            .enumerate()
            .map(|(o, held)| {
                held.iter()
                    .filter(|_| outputs.contains(&o))
                    .map(|m| Member {
                        row: at[&m.row],
                        ..m.clone()
                    })
                    .collect()
            })
            .collect();
        Planned {
            mode: self.mode,
            count: self.count,
            conflict: self.conflict,
            rows: Arc::new(self.rows.take(&rows)),
            dim: self.dim.clone(),
            raw: self.raw,
            ranged: self.ranged.as_deref().map(pick),
            origins: rows.iter().map(|&i| self.origins[i].clone()).collect(),
            restated: pick(&self.restated),
            stretches: self.stretches.clone(),
            members,
            left_unstepped: self.unstepped(),
            left_moved: self.moves_times(),
        }
    }
}

/// An origin, or none, as bytes.
fn put_origin(w: &mut W, o: Option<&Origin>) {
    match o {
        None => w.u8(0),
        Some(Origin::Unplaced) => w.u8(1),
        Some(Origin::Source) => w.u8(2),
        Some(Origin::Label(first, grid)) => {
            w.u8(3);
            w.bound(&Some(first.clone()));
            // none as terms that state none
            let terms = grid.map_or([0, 1, 0, 0], |g| [g.num, g.den, g.phase, g.count]);
            terms.into_iter().for_each(|x| w.i64(x));
        }
    }
}

/// An origin, or none, back from bytes.
fn origin(r: &mut R<'_>) -> Read<Option<Origin>> {
    Ok(match r.u8()? {
        0 => None,
        1 => Some(Origin::Unplaced),
        2 => Some(Origin::Source),
        3 => {
            let first = r.bound()?.ok_or(Malformed)?;
            let (num, den, phase, count) = (r.i64()?, r.i64()?, r.i64()?, r.i64()?);
            if den < 1 {
                return Err(Malformed);
            }
            Some(Origin::Label(first, Terms::stated(num, den, phase, count)))
        }
        _ => return Err(Malformed),
    })
}

/// A plan as bytes and back, for pickling a spool of its outputs.
impl Planned {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W(vec![]);
        let rows = codec::encode(&self.rows);
        w.u64(rows.len() as u64);
        w.0.extend(rows);
        w.str(&self.dim);
        w.u8(match self.mode {
            Mode::Chunk => 0,
            Mode::Concat => 1,
        });
        w.opt_i64(self.count.map(|c| c as i64));
        w.u8(match self.conflict {
            Conflict::Raise => 0,
            Conflict::Drop => 1,
            Conflict::KeepFirst => 2,
        });
        w.u8(u8::from(self.raw));
        let flags = |w: &mut W, v: &[bool]| {
            w.u64(v.len() as u64);
            v.iter().for_each(|&x| w.u8(u8::from(x)));
        };
        w.u8(u8::from(self.ranged.is_some()));
        if let Some(r) = &self.ranged {
            flags(&mut w, r);
        }
        w.u64(self.origins.len() as u64);
        self.origins
            .iter()
            .for_each(|o| put_origin(&mut w, Some(o)));
        flags(&mut w, &self.restated);
        w.u8(u8::from(self.left_unstepped));
        w.u8(u8::from(self.left_moved));
        w.u64(self.members.len() as u64);
        for held in &self.members {
            w.u64(held.len() as u64);
            for m in held {
                w.i64(m.output);
                w.u64(m.row as u64);
                w.bound(&Some(m.lo.clone()));
                w.bound(&Some(m.hi.clone()));
                w.bound(&m.step);
                w.u8(u8::from(m.modified));
                w.opt_str(m.units.as_deref());
                put_origin(&mut w, m.segment.as_ref());
            }
        }
        let wide = |w: &mut W, x: i128| w.0.extend_from_slice(&x.to_le_bytes());
        w.u64(self.stretches.len() as u64);
        for s in &self.stretches {
            match s {
                None => w.u8(0),
                Some(Stretch::Labels) => w.u8(1),
                Some(Stretch::Exact {
                    grid,
                    first,
                    size,
                    dtype,
                }) => {
                    w.u8(2);
                    for x in [grid.origin, grid.num, grid.den, grid.phase] {
                        wide(&mut w, x);
                    }
                    w.i64(grid.count);
                    w.i64(*first);
                    w.i64(*size);
                    w.str(dtype);
                }
                Some(Stretch::Float {
                    grid,
                    first,
                    size,
                    dtype,
                }) => {
                    w.u8(3);
                    w.f64(grid.origin);
                    w.f64(grid.step);
                    w.i64(grid.count);
                    w.i64(*first);
                    w.i64(*size);
                    w.str(dtype);
                }
            }
        }
        w.0
    }

    pub fn decode(bytes: &[u8]) -> Result<Planned, Malformed> {
        let mut r = R(bytes);
        let n = r.len()?;
        let rows = Arc::new(codec::decode(r.take(n)?)?);
        let dim = r.str()?;
        let mode = match r.u8()? {
            0 => Mode::Chunk,
            1 => Mode::Concat,
            _ => return Err(Malformed),
        };
        let count = r.opt_i64()?.map(usize::try_from).transpose();
        let count = count.map_err(|_| Malformed)?;
        let conflict = match r.u8()? {
            0 => Conflict::Raise,
            1 => Conflict::Drop,
            2 => Conflict::KeepFirst,
            _ => return Err(Malformed),
        };
        let raw = r.flag()?;
        let flags =
            |r: &mut R<'_>| -> Read<Vec<bool>> { (0..r.len()?).map(|_| r.flag()).collect() };
        let ranged = if r.flag()? {
            Some(flags(&mut r)?)
        } else {
            None
        };
        let origins = (0..r.len()?)
            .map(|_| origin(&mut r)?.ok_or(Malformed))
            .collect::<Read<Vec<Origin>>>()?;
        let restated = flags(&mut r)?;
        let left_unstepped = r.flag()?;
        let left_moved = r.flag()?;
        let mut members = vec![];
        for _ in 0..r.len()? {
            let mut held = vec![];
            for _ in 0..r.len()? {
                held.push(Member {
                    output: r.i64()?,
                    row: r.len()?,
                    lo: r.bound()?.ok_or(Malformed)?,
                    hi: r.bound()?.ok_or(Malformed)?,
                    step: r.bound()?,
                    modified: r.flag()?,
                    units: r.opt_str()?,
                    segment: origin(&mut r)?,
                    record: None,
                });
            }
            members.push(held);
        }
        let wide = |r: &mut R<'_>| -> Read<i128> {
            let bytes = r.take(16)?.try_into().map_err(|_| Malformed)?;
            Ok(i128::from_le_bytes(bytes))
        };
        let mut stretches = vec![];
        for _ in 0..r.len()? {
            stretches.push(match r.u8()? {
                0 => None,
                1 => Some(Stretch::Labels),
                2 => {
                    let (origin, num, den, phase) =
                        (wide(&mut r)?, wide(&mut r)?, wide(&mut r)?, wide(&mut r)?);
                    let count = r.i64()?;
                    // a grid as `ExactGrid::new` leaves one, or no grid
                    let normal = den > 0 && (0..den).contains(&phase) && count >= 0;
                    if !normal || gcd(gcd(num, den), phase) != 1 {
                        return Err(Malformed);
                    }
                    Some(Stretch::Exact {
                        grid: ExactGrid {
                            origin,
                            num,
                            den,
                            count,
                            phase,
                        },
                        first: r.i64()?,
                        size: r.i64()?,
                        dtype: Arc::from(r.str()?),
                    })
                }
                3 => Some(Stretch::Float {
                    grid: Linspace {
                        origin: r.f64()?,
                        step: r.f64()?,
                        count: r.i64()?,
                    },
                    first: r.i64()?,
                    size: r.i64()?,
                    dtype: Arc::from(r.str()?),
                }),
                _ => return Err(Malformed),
            });
        }
        // per row flags, members of those rows, a stretch for each output
        let n = rows.len();
        let flagged = ranged.as_ref().is_none_or(|v| v.len() == n)
            && origins.len() == n
            && restated.len() == n;
        let held = members.iter().flatten().all(|m| m.row < n);
        if !r.0.is_empty() || !flagged || !held || stretches.len() != members.len() {
            return Err(Malformed);
        }
        Ok(Planned {
            mode,
            count,
            conflict,
            rows,
            dim,
            raw,
            ranged,
            origins,
            restated,
            stretches,
            members,
            left_unstepped,
            left_moved,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::codec::tests::sample;
    use crate::relation::coords::Bounds;
    use arrow_array::{BooleanArray, StringArray};

    fn member(row: usize, lo: f64, hi: f64, modified: bool) -> Member {
        Member {
            output: 1,
            row,
            lo: Bound::Num(lo),
            hi: Bound::Num(hi),
            step: Some(Bound::Num(1.0)),
            modified,
            units: Some(Arc::from("m")),
            segment: modified.then_some(Origin::Label(Bound::Num(lo), None)),
            record: None,
        }
    }

    fn planned() -> Planned {
        Planned {
            mode: Mode::Chunk,
            count: None,
            conflict: Conflict::KeepFirst,
            rows: Arc::new(sample()),
            dim: "distance".into(),
            raw: false,
            ranged: Some(vec![true, false]),
            origins: vec![
                Origin::Unplaced,
                Origin::Label(Bound::Num(0.5), Terms::stated(10, 3, 1, 26)),
            ],
            restated: vec![false, false],
            stretches: vec![
                Some(Stretch::Exact {
                    grid: ExactGrid {
                        origin: -(1i128 << 70),
                        num: 3,
                        den: 7,
                        count: 9,
                        phase: 2,
                    },
                    first: 1,
                    size: 4,
                    dtype: Arc::from("datetime64[ns]"),
                }),
                Some(Stretch::Labels),
            ],
            members: vec![
                vec![member(0, 2.0, 1.0, true), member(1, 0.0, 1.0, false)],
                vec![],
            ],
            left_unstepped: false,
            left_moved: false,
        }
    }

    /// A member's ranges, `told` those along any dimension.
    fn trims(plan: &Planned, m: &Member) -> Vec<Trim> {
        let told = |_: &str| Ok::<_, Malformed>(true);
        plan.trims(m, told).ok().unwrap()
    }

    #[test]
    fn a_cut_member_reads_its_padded_window() {
        let plan = planned();
        let cut = &plan.members[0][0];
        assert_eq!(plan.window(cut), Some((Bound::Num(1.9), Bound::Num(1.1))));
        assert_eq!(plan.window(&plan.members[0][1]), None);
        let trims = trims(&plan, cut);
        assert_eq!(trims.len(), 1);
        assert_eq!((trims[0].dim.as_str(), trims[0].time), ("distance", None));
        assert_eq!(plan.order(0), vec![1, 0]);
    }

    #[test]
    fn the_last_whole_number_that_rounds_to_a_float() {
        let ends = |x| (rounding(x, f64::next_down), rounding(x, f64::next_up));
        let two = 2f64.powi(53);
        assert_eq!(ends(two), (Some(1 << 53), Some((1 << 53) + 1)));
        // a tie rounds to the even float, on either side of zero
        let odd = (1 << 53) + 2;
        assert_eq!(ends(two + 2.0), (Some(odd), Some(odd)));
        assert_eq!(ends(-two - 2.0), (Some(-odd), Some(-odd)));
        for x in [1.7e18, 1.7e18f64.next_up(), -1.7e18] {
            let (Some(lo), Some(hi)) = ends(x) else {
                panic!("in int64")
            };
            assert!(lo < hi && [lo, hi].iter().all(|&k| k as f64 == x));
            assert!([lo - 1, hi + 1].iter().all(|&k| k as f64 != x));
        }
        assert_eq!(rounding(2f64.powi(63), f64::next_up), None);
    }

    #[test]
    fn a_concatenated_member_cut_by_its_row_trims_its_other_dims() {
        let mut plan = planned();
        plan.mode = Mode::Concat;
        let mut rows = (*plan.rows).clone();
        rows.rows.dims = StringArray::from(vec!["distance,time"; 2]);
        rows.rows.modified = BooleanArray::from(vec![true, true]);
        plan.rows = Arc::new(rows.clone());
        // an uncut member of a cut row has no window along the plan's
        // dimension, and a dimension of no coordinate no range
        assert!(trims(&plan, &plan.members[0][1]).is_empty());
        plan.dim = "time".into();
        assert!(trims(&plan, &plan.members[0][1]).is_empty());
        // the whole of a dimension is no cut, and a part of it is
        assert!(trims(&plan, &plan.members[0][0]).is_empty());
        rows.coords[0].lo = Bounds::Num(vec![Some(1.0), None].into());
        plan.rows = Arc::new(rows);
        let cut = trims(&plan, &plan.members[0][0]);
        let dims: Vec<_> = cut.iter().map(|t| (t.dim.as_str(), t.lo.clone())).collect();
        assert_eq!(dims, [("distance", Some(Bound::Num(1.0)))]);
        // but none a read is told of, where no selection names it
        let untold = plan.trims(&plan.members[0][0], |_| Ok::<_, Malformed>(false));
        assert!(untold.is_ok_and(|t| t.is_empty()));
    }

    #[test]
    fn text_members_keep_their_order() {
        let mut plan = planned();
        let text = |row, lo: &str| Member {
            lo: Bound::Str(Arc::from(lo)),
            hi: Bound::Str(Arc::from(lo)),
            step: None,
            ..member(row, 0.0, 0.0, false)
        };
        plan.members[0] = vec![text(0, "b"), text(1, "a")];
        assert_eq!(plan.order(0), vec![0, 1]);
    }

    #[test]
    fn every_mode_conflict_and_origin_round_trips() {
        let mut plan = planned();
        plan.mode = Mode::Concat;
        plan.ranged = None;
        plan.origins = vec![Origin::Unplaced, Origin::Source];
        for conflict in [Conflict::Raise, Conflict::Drop] {
            plan.conflict = conflict;
            let back = Planned::decode(&plan.encode()).expect("decodes");
            assert_eq!((back.mode, back.conflict), (Mode::Concat, conflict));
            assert_eq!((&back.ranged, &back.origins), (&None, &plan.origins));
        }
        // the mode's tag follows the rows and the dimension, the
        // conflict's the count, and the origins the raw and ranged flags
        let bytes = plan.encode();
        let n = u64::from_le_bytes(bytes[..8].try_into().expect("a length"));
        let mode = 8 + n as usize + 8 + "distance".len();
        let conflict = mode + 2;
        let origin = conflict + 3 + 8;
        assert_eq!((bytes[mode], bytes[conflict], bytes[origin]), (1, 1, 1));
        for at in [mode, conflict, origin] {
            let mut bad = bytes.clone();
            bad[at] = 9;
            assert!(Planned::decode(&bad).is_err(), "{at}");
        }
    }

    #[test]
    fn members_order_by_exact_ticks() {
        let mut plan = planned();
        let at = 1_700_000_000_000_000_000i64;
        let tick = |row, lo: i64, step: i64| Member {
            lo: Bound::Ticks(lo),
            hi: Bound::Ticks(lo + 10),
            step: Some(Bound::Ticks(step)),
            ..member(row, 0.0, 0.0, false)
        };
        plan.members[0] = vec![tick(0, at + 1, 1), tick(1, at, 1)];
        assert_eq!(plan.order(0), vec![1, 0]);
        plan.members[0] = vec![tick(0, at, -1), tick(1, at + 1, -1)];
        assert_eq!(plan.order(0), vec![1, 0]);
    }

    #[test]
    fn members_of_no_step_order_as_their_grid_runs() {
        let mut plan = planned();
        let alone = |row, at: f64| Member {
            step: None,
            ..member(row, at, at, false)
        };
        plan.members[0] = vec![alone(0, 1.0), alone(1, 2.0)];
        for (step, order) in [(1.0, [0, 1]), (-1.0, [1, 0])] {
            let grid = Linspace {
                origin: 2.0,
                step,
                count: 2,
            };
            plan.stretches[0] = Some(Stretch::Float {
                grid,
                first: 0,
                size: 2,
                dtype: "float64".into(),
            });
            assert_eq!(plan.order(0), order);
        }
        // beside one that states the grid's step too
        plan.members[0][0].step = Some(Bound::Num(-1.0));
        assert_eq!(plan.order(0), [1, 0]);
    }

    #[test]
    fn a_plan_round_trips_and_keeps_only_what_is_asked() {
        let plan = planned();
        let back = Planned::decode(&plan.encode()).expect("decodes");
        assert_eq!(back.stretches, plan.stretches);
        assert_eq!(back.members[0].len(), 2);
        assert_eq!(back.members[0][0].lo, Bound::Num(2.0));
        assert_eq!((&back.ranged, &back.origins), (&plan.ranged, &plan.origins));
        let segments = |p: &Planned| {
            p.members[0]
                .iter()
                .map(|m| m.segment.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(segments(&back), segments(&plan));
        assert!(Planned::decode(&plan.encode()[..20]).is_err());
        let broken: [fn(&mut Planned); 6] = [
            |p| p.origins.truncate(1),
            |p| {
                if let Origin::Label(_, Some(grid)) = &mut p.origins[1] {
                    grid.den = 0;
                }
            },
            |p| p.members[0][0].row = 2,
            |p| p.stretches.truncate(1),
            |p| {
                if let Some(Stretch::Exact { grid, .. }) = &mut p.stretches[0] {
                    grid.phase = 9;
                }
            },
            |p| {
                if let Some(Stretch::Exact { grid, .. }) = &mut p.stretches[0] {
                    (grid.origin, grid.phase) = (i128::MAX, grid.den);
                }
            },
        ];
        for (k, breaks) in broken.iter().enumerate() {
            let mut bad = planned();
            breaks(&mut bad);
            assert!(Planned::decode(&bad.encode()).is_err(), "case {k}");
        }
        let mut tagged = plan.encode();
        let at = tagged.len() - 1 - "datetime64[ns]".len() - 8 * 4 - 16 * 4 - 1;
        assert_eq!(tagged[at], 2, "the exact stretch's tag");
        tagged[at] = 7;
        assert!(Planned::decode(&tagged).is_err());
        let kept = plan.kept(&[0].into_iter().collect());
        assert_eq!(kept.rows.len(), 2);
        let none = plan.kept(&[1].into_iter().collect());
        assert_eq!((none.rows.len(), none.members[0].len()), (0, 0));
        assert!(!none.unstepped());
        // a member of no step it leaves out is remembered
        let mut plan = planned();
        plan.members[0][0].step = None;
        let left = plan.kept(&[1].into_iter().collect());
        assert!(Planned::decode(&left.encode()).unwrap().unstepped());
        // and an output that moved times
        let mut plan = planned();
        let grid = ExactGrid::new(0, 7, 2, 9, 0, 0).unwrap();
        let (first, size, dtype) = (0, 9, Arc::from("datetime64[ns]"));
        plan.stretches[0] = Some(Stretch::Exact {
            grid,
            first,
            size,
            dtype,
        });
        plan.members[0][0].lo = Bound::Ticks(4);
        let left = plan.kept(&[1].into_iter().collect());
        assert!(Planned::decode(&left.encode()).unwrap().moves_times());
    }
}
