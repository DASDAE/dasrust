//! One grid per stretch (coordinate rule 6, `chunk_plan._fit_grids`), and
//! the grids' labels as dascore's `Grid` gives them.

use super::lattice::{Label, Lattice, precision_of};
use super::numbers::{fmax, fmin, nan_to_num, roundness};
use crate::error::{Error, Kind, Result};
use crate::values::Frac;
use crate::values::exact::checked_floor_div;
use crate::values::exact::{divmod, gcd};

/// An exact grid (`dascore.core.coords.Grid` with a denominator): label
/// `k` is `origin + (phase + k * num) // den`, normalized as Grid is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exact {
    pub origin: i128,
    pub num: i128,
    pub den: i128,
    pub count: i64,
    pub phase: i128,
}

impl Exact {
    pub fn new(origin: i128, num: i128, den: i128, count: i64, phase: i128) -> Exact {
        let (whole, phase) = divmod(phase, den);
        let common = gcd(gcd(num, den), phase);
        Exact {
            origin: origin + whole,
            num: num / common,
            den: den / common,
            count,
            phase: phase / common,
        }
    }

    /// The run of samples `first, first + stride, ...` (`Grid.sliced`).
    pub fn sliced(&self, first: i128, stride: i128, count: i64) -> Exact {
        let (whole, phase) = divmod(self.phase + first * self.num, self.den);
        Exact::new(
            self.origin + whole,
            self.num * stride,
            self.den,
            count,
            phase,
        )
    }

    /// The sample index a label tick maps to (`Grid.index_of`).
    pub fn index_of(&self, tick: i128, forward: bool) -> i128 {
        let (num, den) = (self.num, self.den);
        let rel = (tick - self.origin) * den - self.phase;
        let fl = |a: i128, b: i128| checked_floor_div(a, b).expect("a nonzero step");
        if forward == (num > 0) {
            if num > 0 {
                -fl(-rel, num)
            } else {
                fl(rel, num)
            }
        } else if num > 0 {
            -fl(-(rel + den), num) - 1
        } else {
            fl(rel + den, num) + 1
        }
    }
}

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

/// Fit each stretch's grid from its kept rows (`chunk_plan._fit_grids`).
///
/// The grid starts at the stretch's first label. Its step is the roundest
/// any row states (ties to the earliest) for which every row's first and
/// last label lies within `max_shift` of its numbered position; failing
/// that it spreads the stretch evenly between its end labels. `ticks` says
/// the labels count ticks (`time` that they are nanoseconds), whatever
/// `T` the frame holds them in. Returns each partition's grid and whether
/// it relabels its rows; a stretch too long for int64 to number its
/// step's denominator refuses as Python's `limit_denominator` does.
#[allow(clippy::too_many_arguments)]
pub fn fit_grids<T: Label>(
    rows: &GridRows<'_, T>,
    n_parts: usize,
    lat: &Lattice,
    ticks: bool,
    time: bool,
    max_shift: f64,
) -> Result<(Vec<Grid>, Vec<bool>)> {
    let n = rows.codes.len();
    let part = |i: usize| rows.codes[i] as usize;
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
            rows.first[i],
            rows.last[i],
        );
        let (pos, end) = (rows.pos[i], rows.pos[i] + rows.count[i] - 1);
        let (posf, endf) = (pos as f64, end as f64);
        let lo = fmax(
            if pos > 0 {
                (near - prec) / (posf + max_shift)
            } else {
                f64::NEG_INFINITY
            },
            if end > 0 {
                (far - prec) / (endf + max_shift)
            } else {
                f64::NEG_INFINITY
            },
        );
        let hi = fmin(
            if pos > 0 {
                (near + prec) / (posf - max_shift)
            } else {
                f64::INFINITY
            },
            if end > 0 {
                (far + prec) / (endf - max_shift)
            } else {
                f64::INFINITY
            },
        );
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
                None => spread.f() / (size - 1).max(1) as f64,
            };
            let sign = sign as f64;
            let step = sign * step;
            let origin = sign * begin.f() + 0.0 * step;
            grids.push(Grid::Float(FloatGrid {
                origin,
                step,
                count: size,
            }));
            continue;
        }
        let (n0, d0) = match pick {
            Some(i) => (num_i[i] as i128, den[i] as i128),
            None => (spread.as_i128(), (size - 1).max(1) as i128),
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
        let mut grid = Exact::new(origin, sign_i * fnum, fden, size, 0);
        if pick == Some(top) && lat.den[top] > 1 && sign > 0 {
            // a stretch on its first row's own fractional grid keeps its phase
            let own = Exact::new(
                lat.base_i[top] as i128,
                lat.stride_i[top] as i128,
                lat.den[top] as i128,
                size,
                lat.phase[top] as i128,
            );
            grid = own.sliced(own.index_of(origin, true), 1, size);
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
    Ok((grids, relabel))
}

/// A float grid as `Grid` holds a fitted or filled one: labels spaced as
/// numpy's `linspace` spaces them.
#[derive(Clone, Copy, Debug)]
pub struct FloatGrid {
    pub origin: f64,
    pub step: f64,
    pub count: i64,
}

impl FloatGrid {
    /// The label at `index` (`Grid.labels`), in float64.
    pub fn label(&self, index: i64) -> f64 {
        let (start, step, num) = (self.origin, self.step, self.count);
        if num == 1 {
            return start + index as f64 * step;
        }
        let last = (start + step * num as f64) - step;
        let delta = last - start;
        let spacing = delta / (num - 1) as f64;
        let scaled = index as f64;
        let scaled = if spacing == 0.0 {
            scaled / (num - 1) as f64 * delta
        } else {
            scaled * spacing
        };
        if index == num - 1 {
            last
        } else {
            scaled + start
        }
    }
}

/// A stretch's grid.
#[derive(Clone, Copy, Debug)]
pub enum Grid {
    None,
    Exact(Exact),
    Float(FloatGrid),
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

/// The label of an exact grid at `index`, as int64 ticks (`Grid.labels`).
pub fn exact_label(grid: &Exact, index: i64) -> i64 {
    let (whole, part) = divmod(grid.num, grid.den);
    let index = index as i128;
    let ticks = index * whole + checked_floor_div(grid.phase + index * part, grid.den).unwrap_or(0);
    (grid.origin + ticks) as i64
}
