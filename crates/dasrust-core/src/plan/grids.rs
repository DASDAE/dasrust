//! One grid per stretch (coordinate rule 6, `chunk_plan._fit_grids`), and
//! the grids' labels as dascore's `Grid` gives them.

use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::Linspace;
use crate::coords::lattice::{Label, Lattice, precision_of};
use crate::coords::numbers::{fmax, fmin, nan_to_num, roundness};
use crate::error::{Error, Kind, Result};
use crate::values::Frac;
use crate::values::exact::gcd;

/// The kept rows of every stretch, in plan order, as `_fit_grids` reads them.
pub struct GridRows<'a, T> {
    pub codes: &'a [i64],
    pub first: &'a [T],
    pub last: &'a [T],
    pub own: &'a [f64],
    pub pos: &'a [i64],
    pub count: &'a [i64],
    pub narrow: &'a [bool],
    pub forward: &'a [i64],
    pub dropped: &'a [i64],
}

/// The steps of a grid that puts a row's first and last labels, `near` and
/// `far` past the stretch's first one, within `within` steps of positions
/// `pos` and `end`, give or take `prec`: the least and the greatest.
pub fn steps_within(
    (near, far): (f64, f64),
    (pos, end): (i64, i64),
    prec: f64,
    within: f64,
) -> (f64, f64) {
    let (posf, endf) = (pos as f64, end as f64);
    let least = |d: f64, k: f64| match k > 0.0 {
        true => (d - prec) / (k + within),
        false => f64::NEG_INFINITY,
    };
    // (a position less than `within` steps in bounds no step above)
    let greatest = |d: f64, k: f64| match k > 0.0 && k > within {
        true => (d + prec) / (k - within),
        false => f64::INFINITY,
    };
    let low = fmax(least(near, posf), least(far, endf));
    let high = fmin(greatest(near, posf), greatest(far, endf));
    (low, high)
}

/// The even step `num / den` in ticks, or the nearest to it from `low` to
/// `high`, over the same `den`.
fn clamped((num, den): (i128, i128), (low, high): (f64, f64)) -> i128 {
    let step = num as f64 / den as f64;
    if low > high || (low <= step && step <= high) {
        return num;
    }
    let (least, most) = (low * den as f64, high * den as f64);
    match step < low {
        true => least.ceil().min(most.round()) as i128,
        false => most.floor().max(least.round()) as i128,
    }
}

/// Row `row`'s own fractional grid from the label `first` on, up it or down
/// it by `sign`: `size` samples of it, each labelled as the row labels it.
pub fn own_grid(
    lat: &Lattice,
    row: usize,
    (first, sign): (i128, i64),
    size: i64,
) -> Result<ExactGrid> {
    let own = ExactGrid::new(
        lat.base_i[row].into(),
        lat.stride_i[row].into(),
        lat.den[row].into(),
        size,
        0,
        lat.phase[row].into(),
    )?;
    own.sliced(own.index_of(first, sign > 0), sign.into(), size)
}

/// Fit each stretch's grid from its kept rows (`chunk_plan._fit_grids`).
///
/// The grid starts at the stretch's first label. Its step is the roundest
/// any row states (ties to the earliest) for which every row's first and
/// last label lies within `max_shift` of its numbered position; failing
/// that it spreads the stretch evenly between its end labels. Under a
/// `max_drift` no label lies further than that many steps from its
/// position: neither step may put one there, the even one moved as little
/// as that takes (`seams` joins no row that leaves no such step). `ticks`
/// says the labels count ticks (`time` that they are nanoseconds), whatever
/// `T` the frame holds them in. Returns each partition's grid, whether it
/// relabels its rows, and how far it moves each row's labels at most, in
/// steps; a stretch too long for int64 to number its step's denominator
/// refuses as Python's `limit_denominator` does.
pub fn fit_grids<T: Label>(
    rows: &GridRows<'_, T>,
    n_parts: usize,
    lat: &Lattice,
    ticks: bool,
    time: bool,
    (max_shift, max_drift): (f64, Option<f64>),
) -> Result<(Vec<Grid>, Vec<bool>, Vec<f64>)> {
    let n = rows.codes.len();
    let part = |i: usize| rows.codes[i] as usize;
    let stated = max_drift.map_or(max_shift, |most| most.min(max_shift));
    // the head row of each partition holds its first position
    let mut head: Vec<Option<usize>> = vec![None; n_parts];
    for i in 0..n {
        let h = &mut head[part(i)];
        if h.is_none_or(|j| rows.pos[i] < rows.pos[j]) {
            *h = Some(i);
        }
    }
    let head_rows: Vec<usize> = head.iter().map(|x| x.unwrap_or(0)).collect();
    let mut low = vec![f64::NAN; n_parts];
    let mut high = vec![f64::NAN; n_parts];
    // the steps that move no label past `max_drift`
    let mut drift = vec![(f64::NEG_INFINITY, f64::INFINITY); n_parts];
    let mut stepless = vec![true; n_parts];
    let mut seen = vec![false; n_parts];
    let mut count = vec![1i64; n_parts];
    let mut counted = vec![false; n_parts];
    let mut finals: Vec<Option<T>> = vec![None; n_parts];
    for i in 0..n {
        let p = part(i);
        let start = rows.first[head_rows[p]];
        let near = rows.first[i].minus(start).f();
        let far = rows.last[i].minus(start).f();
        let prec = precision_of(
            ticks,
            rows.own[i],
            rows.narrow[i],
            (rows.first[i], rows.last[i]),
            max_drift.is_some(),
        );
        let (pos, end) = (rows.pos[i], rows.pos[i] + rows.count[i] - 1);
        let (lo, hi) = steps_within((near, far), (pos, end), prec, stated);
        if let Some(most) = max_drift {
            let (lo, hi) = steps_within((near, far), (pos, end), prec, most);
            drift[p] = (fmax(drift[p].0, lo), fmin(drift[p].1, hi));
        }
        low[p] = fmax(low[p], lo);
        high[p] = fmin(high[p], hi);
        if !seen[p] {
            seen[p] = true;
            stepless[p] = false;
        }
        stepless[p] |= rows.own[i].is_nan();
        count[p] = if counted[p] {
            count[p].max(end + 1)
        } else {
            end + 1
        };
        counted[p] = true;
        finals[p] = Some(match finals[p] {
            Some(x) if x >= rows.last[i] => x,
            _ => rows.last[i],
        });
    }
    let float_values = !T::TICKS;
    let has: Vec<bool> = (0..n_parts)
        .map(|p| seen[p] && !stepless[p] && (!ticks || !float_values))
        .collect();
    // each row's stated step, as a numerator and denominator of ticks
    let (num, den): (Vec<f64>, Vec<i64>) = (0..n)
        .map(|i| {
            let width = lat.width[i];
            let steps = if width > 0.0 { width } else { f64::NAN };
            if !ticks {
                return (steps, 0);
            }
            let exact = lat.den[i] > 1 && lat.stride_f[i] > 0.0;
            let whole = steps.is_finite() && nan_to_num(steps) % 1.0 == 0.0;
            let num = if exact {
                lat.stride_f[i]
            } else if whole {
                nan_to_num(steps)
            } else {
                0.0
            };
            let den = if exact {
                lat.den[i]
            } else if whole {
                1
            } else {
                0
            };
            // astype(int64) of the float: truncation
            ((num as i64) as f64, den)
        })
        .unzip();
    let num_i: Vec<i64> = num.iter().map(|&x| x as i64).collect();
    let mut chosen: Vec<Option<(i64, i64, usize)>> = vec![None; n_parts];
    for i in 0..n {
        let p = part(i);
        let stated = if den[i] > 0 {
            num[i] / den[i].max(1) as f64
        } else {
            num[i]
        };
        let stated = stated / if time { 1e9 } else { 1.0 };
        let fits = rows.own[i] >= low[p] * (1.0 - 1e-12)
            && rows.own[i] <= high[p] * (1.0 + 1e-12)
            && (den[i] > 0 || !ticks);
        if !fits {
            continue;
        }
        let rank = (roundness(stated), rows.pos[i], i);
        if chosen[p].is_none_or(|x| rank < x) {
            chosen[p] = Some(rank);
        }
    }
    let mut grids = Vec::with_capacity(n_parts);
    for p in 0..n_parts {
        if !has[p] {
            grids.push(Grid::None);
            continue;
        }
        let pick = chosen[p].map(|x| x.2);
        let (top, size) = (head_rows[p], count[p]);
        let sign = rows.forward[top];
        let begin = rows.first[top];
        let spread = finals[p].unwrap_or(begin).minus(begin);
        if !ticks {
            let step = match pick {
                Some(i) => num[i],
                None => {
                    let (step, (low, high)) = (spread.f() / (size - 1).max(1) as f64, drift[p]);
                    match low <= high {
                        true => step.clamp(low, high),
                        false => step,
                    }
                }
            };
            let sign = sign as f64;
            let step = sign * step;
            let origin = sign * begin.f() + 0.0 * step;
            grids.push(Grid::Float(Linspace {
                origin,
                step,
                count: size,
            }));
            continue;
        }
        let (n0, d0) = match pick {
            Some(i) => (num_i[i] as i128, den[i] as i128),
            None => {
                let den = (size - 1).max(1) as i128;
                (clamped((spread.as_i128(), den), drift[p]), den)
            }
        };
        let g = gcd(n0, d0).max(1);
        let (mut fnum, mut fden) = (n0 / g, d0 / g);
        if fden < 0 {
            (fnum, fden) = (-fnum, -fden);
        }
        let size_i = size as i128;
        if fden * size_i >= 1i128 << 62 {
            let f = Frac::new(fnum, fden)
                .limit_denominator((1i128 << 62) / size_i)
                .ok_or_else(|| Error::text(Kind::Value, "max_denominator should be at least 1"))?;
            (fnum, fden) = (f.num, f.den);
        }
        if fden > 1 && fnum < 100 * fden {
            grids.push(Grid::None); // no grid states it on its ticks
            continue;
        }
        let origin = begin.signed(sign).as_i128();
        let sign_i = sign as i128;
        let mut grid = ExactGrid::new(origin, sign_i * fnum, fden, size, 0, 0)?;
        if pick == Some(top) && lat.den[top] > 1 {
            // a stretch on its first row's own fractional grid keeps its phase
            grid = own_grid(lat, top, (origin, sign), size)?;
        }
        grids.push(Grid::Exact(grid));
    }
    // one whole row on its own grid already has the stretch's labels
    let mut sizes = vec![0i64; n_parts];
    for i in 0..n {
        sizes[part(i)] += 1;
    }
    let relabel = (0..n_parts)
        .map(|p| {
            let picked = chosen[p].map_or(-1, |x| x.2 as i64);
            sizes[p] > 1 || picked != head_rows[p] as i64 || rows.dropped[head_rows[p]] != 0
        })
        .collect();
    // no grid, no move
    let shift = (0..n)
        .map(|i| {
            let p = part(i);
            let step = match &grids[p] {
                Grid::None => f64::NAN,
                Grid::Exact(g) => (g.num as f64 / g.den as f64).abs(),
                Grid::Float(g) => g.step.abs(),
            };
            let start = rows.first[head_rows[p]];
            let (pos, end) = (rows.pos[i], rows.pos[i] + rows.count[i] - 1);
            let near = (rows.first[i].minus(start).f() - pos as f64 * step).abs();
            let far = (rows.last[i].minus(start).f() - end as f64 * step).abs();
            nan_to_num(fmax(near, far) / step)
        })
        .collect();
    Ok((grids, relabel, shift))
}

/// A stretch's grid.
#[derive(Clone, Copy, Debug)]
pub enum Grid {
    None,
    Exact(ExactGrid),
    Float(Linspace),
}

impl Grid {
    pub fn count(&self) -> i64 {
        match self {
            Grid::None => 0,
            Grid::Exact(e) => e.count,
            Grid::Float(f) => f.count,
        }
    }

    pub fn is_some(&self) -> bool {
        !matches!(self, Grid::None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rows_own_grid_labels_as_the_row_does_either_way() {
        // 300 Hz counted from 17 ns, a third of a tick on
        let lat = Lattice::new(
            vec![17],
            vec![10_000_000],
            vec![3],
            vec![1],
            vec![3_333_333.0],
        );
        let row = ExactGrid::new(17, 10_000_000, 3, 9, 0, 1).unwrap();
        for (sign, from) in [(1, 2), (-1, 6)] {
            let grid = own_grid(&lat, 0, (row.tick(from), sign), 5).unwrap();
            assert_eq!(grid.count, 5);
            for k in 0..5 {
                assert_eq!(grid.tick(k), row.tick(from + i128::from(sign) * k));
            }
        }
    }
}
