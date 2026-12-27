//! A fill's grids (`chunk_plan._fill_grids`): each stretch on its first
//! row's grid, each row at its nearest positions on it, and the windows
//! inside a filled gap each fed one sample of the nearest row.

use super::grids::Grid;
use super::planner::Planner;
use crate::coords::exact_grid::ExactGrid;
use crate::coords::float_grid::Linspace;
use crate::coords::lattice::{Label, precision_of};
use crate::coords::stored::exact_of;
use crate::error::{Arg, Error, Kind, Result, escape};
use crate::values::text::py_repr;
use crate::values::{NAT, Num};

impl<T: Label> Planner<T> {
    /// Place each kept row on its stretch's first row's grid, as
    /// `Patch.fill_gaps` places segments: its ends move onto its own
    /// samples, and each must lie within half a step of the grid's
    /// positions. A stretch whose first row states no step has no grid.
    pub(super) fn fill_grids(&mut self, name: &str) -> Result<()> {
        let n_parts = self.parts.starts.len();
        let ticks = self.kinds.label_ticks;
        let k = &self.kept;
        let m = k.rows.len();
        let own: Vec<f64> = k.rows.iter().map(|&i| self.rows.own[i]).collect();
        let sign: Vec<i64> = k.rows.iter().map(|&i| self.rows.forward[i]).collect();
        let narrow: Vec<bool> = k.rows.iter().map(|&i| self.rows.narrow[i]).collect();
        let (mut first, mut last) = (k.first.clone(), k.last.clone());
        // a view's edges move onto its own samples, so rows state what loads
        let prec: Vec<f64> = (0..m)
            .map(|i| match ticks {
                true => 0.0,
                false => precision_of(false, own[i], narrow[i], (first[i], last[i]), false),
            })
            .collect();
        let rows: Vec<usize> = (0..m).collect();
        let back: Vec<f64> = prec.iter().map(|x| -x).collect();
        first = k
            .lat
            .own_label_at(&back, &rows, &sign, &first, &own, true, true)?;
        last = k
            .lat
            .own_label_at(&prec, &rows, &sign, &last, &own, false, true)?;
        let count: Vec<i64> = (0..m)
            .map(|i| {
                let n = (last[i].minus(first[i]).f() / own[i]).round_ties_even() + 1.0;
                match (own[i].is_nan(), n > 0.0) {
                    (true, _) => -1,
                    (false, true) => n as i64,
                    (false, false) => 0,
                }
            })
            .collect();
        let mut head: Vec<Option<usize>> = vec![None; n_parts];
        let mut size_of = vec![0usize; n_parts];
        for i in 0..m {
            let h = &mut head[k.codes[i]];
            if h.is_none_or(|j| first[i] < first[j]) {
                *h = Some(i);
            }
            size_of[k.codes[i]] += 1;
        }
        let mut pos = vec![0i64; m];
        for i in 0..m {
            let h = head[k.codes[i]].expect("a kept row's stretch has a head");
            let rel = first[i].minus(first[h]).f() / own[h];
            let at = rel.round_ties_even();
            let end = last[i].minus(first[h]).f() / own[h] - (at + count[i] as f64 - 1.0);
            let off = (rel - at).abs() >= 0.5 || end.abs() >= 0.5;
            if off || (own[i].is_nan() && size_of[k.codes[i]] > 1) {
                let step = |r: usize| match self.rows.step[k.rows[r]] {
                    Some(s) if self.kinds.time => Num::ns(s.as_f64() as i64, true),
                    Some(s) => Num::f64(s.as_f64()),
                    None if self.kinds.time => Num::ns(NAT, true),
                    None => Num::f64(f64::NAN),
                };
                let template = format!(
                    "Cannot fill a gap along {} between samples on step {{}} and samples on \
                     step {{}}, which do not fit its grid within half a step. Fill with a \
                     smaller size, select first, or resample to one step.",
                    escape(&py_repr(name))
                );
                let args = vec![Arg::Num(step(h)), Arg::Num(step(i))];
                return Err(Error::new(Kind::Coord, &template, args));
            }
            pos[i] = if at.is_nan() { 0 } else { at as i64 };
        }
        let mut sizes = vec![i64::MIN; n_parts];
        for i in 0..m {
            let p = k.codes[i];
            sizes[p] = sizes[p].max(pos[i] + count[i]);
        }
        let mut grids = Vec::with_capacity(n_parts);
        for p in 0..n_parts {
            let Some(h) = head[p].filter(|&h| !own[h].is_nan() && sizes[p] > 0) else {
                grids.push(Grid::None);
                continue;
            };
            let (size, origin) = (sizes[p], first[h].signed(sign[h]));
            if !ticks {
                let (origin, step) = (origin.f(), sign[h] as f64 * own[h]);
                grids.push(Grid::Float(Linspace {
                    origin,
                    step,
                    count: size,
                }));
                continue;
            }
            let lat = &k.lat;
            // a frame holding integers in floats keeps no integer lattice
            let at = |v: &Vec<i64>| v.get(h).copied().unwrap_or(0);
            let (base, stride, den) = (at(&lat.base_i), at(&lat.stride_i), at(&lat.den));
            let grid = if den > 1 && stride > 0 && sign[h] > 0 {
                // its own fractional grid
                let g = ExactGrid::new(
                    base.into(),
                    stride.into(),
                    den.into(),
                    size,
                    0,
                    at(&lat.phase).into(),
                )?;
                g.sliced(g.index_of(origin.as_i128(), true), 1, size)?
            } else {
                // a half tick, as a 1024 Hz step has, is exact in a float
                let f = exact_of(Num::PyFloat(own[h]))
                    .and_then(|f| f.limit_denominator(1024))
                    .ok_or_else(|| Error::text(Kind::Value, "a step with no fraction"))?;
                ExactGrid::new(origin.as_i128(), sign[h] as i128 * f.num, f.den, size, 0, 0)?
            };
            grids.push(Grid::Exact(grid));
        }
        self.kept.first = first;
        self.kept.last = last;
        self.kept.count = count;
        self.kept.pos = pos;
        self.grids = grids;
        self.relabel = vec![true; n_parts];
        Ok(())
    }

    /// The member feeding a window inside a filled gap: one sample of its
    /// stretch's row nearest it, which gives it the stretch's other
    /// dimensions; as a kept row and its first label.
    pub(super) fn lone(&self, part: usize, first: i64) -> (usize, T) {
        let k = &self.kept;
        let (a, b) = (k.offsets[part], k.offsets[part + 1]);
        let row = (a..b)
            .min_by_key(|&r| (k.pos[r] - first).abs())
            .expect("a stretch holds a row");
        (row, k.first[row].signed(self.rows.forward[k.rows[row]]))
    }
}
