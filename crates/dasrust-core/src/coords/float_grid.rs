//! Float grids: evenly sampled labels spaced as numpy's `linspace` spaces
//! them, bit for bit. Origin and step keep their numpy or Python types, since
//! those decide the arithmetic. A slice keeps its parent's grid and maps
//! samples through `k0` and `stride`, so every label stays the one the
//! parent computes.

use crate::error::{Error, Result};
use crate::values::exact::float_parts;
use crate::values::{Column, DType, FloatTy, Num, NumTy};

#[derive(Clone, Copy, Debug)]
pub struct FloatGrid {
    pub origin: Num,
    pub step: Num,
    pub count: i64,
    pub k0: i64,
    pub stride: i64,
    /// The length of the grid a slice keeps; None for a grid of its own.
    pub parent: Option<i64>,
}

impl FloatGrid {
    /// A grid normalized as `Grid.__post_init__` normalizes one: a grid of
    /// its own folds `k0` into its origin (`origin + k0 * step`, which can
    /// change the origin's type), and a slice of the whole parent is the
    /// parent.
    pub fn new(
        origin: Num,
        step: Num,
        count: i64,
        k0: i64,
        parent: Option<i64>,
        stride: i64,
    ) -> Result<FloatGrid> {
        if count < 0 {
            return Err(crate::err!(Coord, "A run cannot hold {} samples.", count));
        }
        let mut grid = FloatGrid {
            origin,
            step,
            count,
            k0,
            stride,
            parent,
        };
        match parent {
            None => {
                grid.origin = (origin + (Num::PyInt(k0 as i128) * step)?)?;
                grid.k0 = 0;
            }
            Some(total) => {
                if total < 1 || stride == 0 {
                    return Err(Error::coord(
                        "A float slice needs a positive length and nonzero stride.",
                    ));
                }
                if (k0, stride, count) == (0, 1, total) {
                    grid.parent = None;
                }
            }
        }
        Ok(grid)
    }

    /// Whether two grids are equal as dascore's dataclass compares them:
    /// field by field, numbers by value whatever their type.
    pub fn same(&self, other: &FloatGrid) -> bool {
        let terms = |g: &FloatGrid| (g.count, g.k0, g.stride, g.parent);
        self.origin.num_eq(other.origin)
            && self.step.num_eq(other.step)
            && terms(self) == terms(other)
    }

    /// A plain grid: `Grid(origin, step, 0, count)`.
    pub fn plain(origin: Num, step: Num, count: i64) -> Result<FloatGrid> {
        FloatGrid::new(origin, step, count, 0, None, 1)
    }

    fn total(&self) -> i64 {
        self.parent.unwrap_or(self.count)
    }

    /// The grid's last label, and the dtype its labels are computed in
    /// (`_linspace_end`).
    pub fn end(&self) -> Result<(Num, NumTy)> {
        let total = Num::PyInt(self.total() as i128);
        let last = ((self.origin + (self.step * total)?)? - self.step)?;
        Ok((last, wide_float(self.origin, last)))
    }

    /// The spacing between neighbouring labels.
    pub fn step(&self) -> Result<Num> {
        Ok((self.step * Num::PyInt(self.stride as i128))?)
    }

    /// The labels at these indices, which may lie outside the run, as `dtype`.
    pub fn labels(&self, indices: &[i64], dtype: &DType) -> Result<Column> {
        let total = self.total();
        let positions = indices
            .iter()
            .map(|i| self.k0.wrapping_add(i.wrapping_mul(self.stride)));
        let numbers = |values: Vec<Num>| {
            Column::from_nums(dtype, values)
                .ok_or_else(|| Error::coord("A grid needs a numeric dtype."))
        };
        if total == 1 || dtype.is_time() {
            let label = |pos| self.origin + (Num::i64(pos) * self.step)?;
            return numbers(
                positions
                    .map(label)
                    .collect::<std::result::Result<_, _>>()?,
            );
        }
        // Match linspace's inferred floating dtype, rounding, and exact endpoint.
        let start = self.origin;
        let (last, wide) = self.end()?;
        let delta = (last.cast(wide) - start.cast(wide))?;
        let spacing = (delta / Num::PyInt(total as i128 - 1))?;
        let flat = spacing.num_eq(Num::PyInt(0));
        let scaled_ty = NumTy::promote(wide, start.ty()).unwrap_or(wide);
        let where_ty = NumTy::promote(last.ty(), scaled_ty).unwrap_or(scaled_ty);
        if let (NumTy::Float(w), true) = (wide, scaled_ty == wide && where_ty == wide) {
            let (first, last) = (start.cast(wide).as_f64(), last.cast(wide).as_f64());
            let (spacing, delta) = (spacing.as_f64(), delta.as_f64());
            let denom = (total - 1) as f64;
            let (k0, stride) = (self.k0, self.stride);
            let values = crate::pool::map(indices.len(), |k| {
                let pos = k0.wrapping_add(indices[k].wrapping_mul(stride));
                if pos == total - 1 {
                    last
                } else {
                    linspace_label(w, pos, first, spacing, delta, denom, flat)
                }
            });
            let floats = Column::floats(values, w);
            return floats
                .cast(dtype)
                .ok_or_else(|| Error::coord("A grid needs a numeric dtype."));
        }
        let mut out = vec![];
        for pos in positions {
            let value = if pos == total - 1 {
                last.cast(where_ty)
            } else {
                let scaled = Num::i64(pos).cast(wide);
                let scaled = if flat {
                    ((scaled / Num::PyInt(total as i128 - 1))? * delta)?
                } else {
                    (scaled * spacing)?
                };
                (scaled + start)?.cast(where_ty)
            };
            out.push(value);
        }
        numbers(out)
    }

    /// The run of the samples `first, first + stride, ...` (count of them).
    pub fn sliced(&self, first: i64, stride: i64, count: i64) -> Result<FloatGrid> {
        let int = |x: i64| Num::PyInt(x as i128);
        if self.origin.is_time() {
            let origin = (self.origin + (int(first) * self.step)?)?;
            return FloatGrid::plain(origin, (self.step * int(stride))?, count);
        }
        if self.arithmetic_exact() {
            let start = (self.origin + (int(self.k0 + first * self.stride) * self.step)?)?;
            let flat = FloatGrid::plain(
                start,
                ((self.step * int(self.stride))? * int(stride))?,
                count,
            )?;
            if flat.arithmetic_exact() {
                return Ok(flat);
            }
        }
        // a stride past an i64 is held at its limit, as a window's is: it
        // only steps a slice of one sample
        FloatGrid::new(
            self.origin,
            self.step,
            count,
            self.k0 + first * self.stride,
            Some(self.total()),
            self.stride.saturating_mul(stride),
        )
    }

    /// The grid restated at another length, from its first label and step.
    pub fn resized(&self, count: i64, dtype: &DType) -> Result<FloatGrid> {
        let first = self.labels(&[0], dtype)?.get(0);
        FloatGrid::plain(first, self.step()?, count)
    }

    /// Whether the float expression needs no rounding on its binary grid
    /// (`_float_arithmetic_exact`): every intermediate, in units of the
    /// finest denominator, within the narrowest operand's precision.
    pub fn arithmetic_exact(&self) -> bool {
        let parts = |x: Num| -> Option<(i128, i32)> {
            match x {
                Num::Float(v, _) | Num::PyFloat(v) => {
                    if !v.is_finite() {
                        return None;
                    }
                    let (m, e) = float_parts(v);
                    Some((m as i128, e))
                }
                other => Some((other.int_value()?, 0)),
            }
        };
        let (Some((sm, se)), Some((tm, te))) = (parts(self.origin), parts(self.step)) else {
            return false;
        };
        let bits = [self.origin, self.step]
            .iter()
            .map(|x| nmant_of(*x) + 1)
            .min()
            .unwrap_or(53);
        // the finest denominator, a power of two: 2**shift
        let shift = [0, -se, -te].into_iter().max().unwrap_or(0);
        let scaled = |m: i128, e: i32| -> Option<i128> {
            if m == 0 {
                return Some(0);
            }
            let up = e + shift;
            if up > 100 {
                return None;
            }
            m.checked_mul(1i128.checked_shl(up as u32)?)
        };
        let limit = 1i128 << bits;
        let (Some(start), Some(step)) = (scaled(sm, se), scaled(tm, te)) else {
            return false;
        };
        let Some(span) = step.checked_mul(self.total() as i128) else {
            return false;
        };
        let Some(end) = start.checked_add(span) else {
            return false;
        };
        start.abs().max(span.abs()).max(end.abs()) <= limit
    }
}

/// The float `np.result_type(start, last, 0.0)` computes in.
fn wide_float(start: Num, last: Num) -> NumTy {
    let ty = NumTy::promote(start.ty(), last.ty()).and_then(|t| NumTy::promote(t, NumTy::PyFloat));
    match ty {
        Some(NumTy::Float(t)) => NumTy::Float(t),
        _ => NumTy::F64,
    }
}

/// Mantissa bits of `np.result_type(x, 0.0)`.
fn nmant_of(x: Num) -> u32 {
    match x {
        Num::Float(_, t) => t.nmant(),
        _ => FloatTy::F64.nmant(),
    }
}

/// One interior `linspace` label, in the grid's own float width.
pub fn linspace_label(
    width: FloatTy,
    pos: i64,
    first: f64,
    spacing: f64,
    delta: f64,
    denom: f64,
    flat: bool,
) -> f64 {
    match width {
        FloatTy::F64 => {
            let scaled = pos as f64;
            let scaled = if flat {
                scaled / denom * delta
            } else {
                scaled * spacing
            };
            scaled + first
        }
        FloatTy::F32 => {
            let scaled = pos as f32;
            let (spacing, delta, denom, first) =
                (spacing as f32, delta as f32, denom as f32, first as f32);
            let scaled = if flat {
                scaled / denom * delta
            } else {
                scaled * spacing
            };
            f64::from(scaled + first)
        }
    }
}

/// A float64 grid: `count` labels from `origin` by `step`, spaced as
/// numpy's `linspace` spaces them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Linspace {
    pub origin: f64,
    pub step: f64,
    pub count: i64,
}

impl Linspace {
    /// The label at `index` (`Grid.labels`), in float64.
    pub fn label(&self, index: i64) -> f64 {
        let (start, step, num) = (self.origin, self.step, self.count);
        if num == 1 {
            return start + index as f64 * step;
        }
        let last = (start + step * num as f64) - step;
        let (delta, denom) = (last - start, (num - 1) as f64);
        let spacing = delta / denom;
        if index == num - 1 {
            return last;
        }
        linspace_label(
            FloatTy::F64,
            index,
            start,
            spacing,
            delta,
            denom,
            spacing == 0.0,
        )
    }
}

/// A float grid's terms as the index states them (`grid_origin`,
/// `grid_step`, `grid_count`, `grid_first`, `grid_stride`): the grid the
/// labels are spaced on, and where the labels start in it and how far
/// apart they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatTerms {
    pub grid: Linspace,
    pub first: i64,
    pub stride: i64,
}

impl FloatTerms {
    /// The terms of a float grid of float32 or float64 labels whose terms
    /// compute as the dtype's own scalars would (`_float_grid_terms`):
    /// numpy scalars of the dtype or Python numbers beside one, each held
    /// exactly by it, and a length it counts exactly to; None otherwise.
    pub fn of(grid: &FloatGrid, dtype: &DType) -> Option<FloatTerms> {
        let ty = match dtype {
            DType::Float(ty @ (FloatTy::F32 | FloatTy::F64)) => *ty,
            _ => return None,
        };
        let own = |x: &Num| match x {
            Num::PyInt(_) | Num::PyFloat(_) => Some(false),
            Num::Float(_, t) if *t == ty => Some(true),
            _ => None,
        };
        let (a, b) = (own(&grid.origin)?, own(&grid.step)?);
        // Python numbers alone compute as float64, or as int64 if both are ints
        let python_float =
            matches!(grid.origin, Num::PyFloat(_)) || matches!(grid.step, Num::PyFloat(_));
        if !(a || b || (ty == FloatTy::F64 && python_float)) {
            return None;
        }
        let held = |x: f64| ty == FloatTy::F64 || f64::from(x as f32) == x;
        let (origin, step) = (grid.origin.as_f64(), grid.step.as_f64());
        let count = grid.parent.unwrap_or(grid.count);
        let mant = if ty == FloatTy::F32 { 24 } else { 53 };
        let counted = 0 < count && count <= 1i64 << mant;
        (counted && held(origin) && held(step)).then_some(FloatTerms {
            grid: Linspace {
                origin,
                step,
                count,
            },
            first: grid.k0,
            stride: grid.stride,
        })
    }

    /// The part of the grid of `count` labels of `dtype` these terms state
    /// that runs from one label to another, and its length (`grid_between`);
    /// None where the ends are not labels of it.
    pub fn between(
        &self,
        count: i64,
        (low, high): (f64, f64),
        dtype: &DType,
    ) -> Option<(FloatTerms, i64)> {
        let grid = self.grid(count, dtype)?;
        let ends = |grid: &FloatGrid, dtype: &DType| {
            let labels = grid.labels(&[0, grid.count - 1], dtype).ok()?;
            Some((labels.get(0).as_f64(), labels.get(1).as_f64()))
        };
        let spans = |grid: &FloatGrid| {
            ends(grid, dtype).is_some_and(|(a, b)| (a.min(b), a.max(b)) == (low, high))
        };
        if spans(&grid) {
            return Some((*self, count));
        }
        let (begin, end) = ends(&grid, &DType::F64)?;
        let last = (count - 1) as f64;
        let at = |x: f64| ((x - begin) / (end - begin) * last).round_ties_even();
        let (first, stop) = (at(low).min(at(high)), at(low).max(at(high)));
        if !(first >= 0.0 && stop <= last) {
            return None;
        }
        let (first, count) = (first as i64, (stop - first) as i64 + 1);
        let part = grid.sliced(first, 1, count).ok().filter(spans)?;
        Some((FloatTerms::of(&part, dtype)?, count))
    }

    /// The grid of `count` labels of `dtype` these terms state (`float_grid`).
    pub fn grid(&self, count: i64, dtype: &DType) -> Option<FloatGrid> {
        let DType::Float(ty) = dtype else {
            return None;
        };
        let num = |x: f64| Num::Float(x, *ty);
        let parent = Some(self.grid.count);
        FloatGrid::new(
            num(self.grid.origin),
            num(self.grid.step),
            count,
            self.first,
            parent,
            self.stride,
        )
        .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(g: &FloatGrid, n: i64) -> Vec<f64> {
        let column = g.labels(&(0..n).collect::<Vec<_>>(), &DType::F64).unwrap();
        column.nums().map(Num::as_f64).collect()
    }

    #[test]
    fn no_run_holds_fewer_than_no_samples() {
        let err = FloatGrid::plain(Num::f64(0.0), Num::f64(1.0), -1).unwrap_err();
        assert!(err.to_string().contains("A run cannot hold {} samples."));
    }

    /// Interior labels are start + k * spacing, the last is the endpoint.
    #[test]
    fn labels_follow_linspace() {
        let g = FloatGrid::plain(Num::PyFloat(0.0), Num::PyFloat(0.1), 11).unwrap();
        let got = values(&g, 11);
        let last = (0.0 + 0.1 * 11.0) - 0.1;
        let spacing = (last - 0.0) / 10.0;
        for (k, value) in got.iter().enumerate().take(10) {
            assert_eq!(*value, k as f64 * spacing);
        }
        assert_eq!(got[10], last);
    }

    /// A grid of its own folds `0 * step` into its origin, which takes the
    /// step's type.
    #[test]
    fn origin_takes_the_step_type() {
        let g =
            FloatGrid::plain(Num::PyInt(0), Num::Float(0.1f32 as f64, FloatTy::F32), 5).unwrap();
        assert!(matches!(g.origin, Num::Float(x, FloatTy::F32) if x == 0.0));
    }

    /// A slice keeps every label its parent computes.
    #[test]
    fn slices_keep_parent_labels() {
        let g = FloatGrid::plain(Num::PyFloat(0.1), Num::PyFloat(0.1), 100).unwrap();
        let all = values(&g, 100);
        let sliced = g.sliced(3, 7, 10).unwrap();
        let got = values(&sliced, 10);
        for (k, value) in got.iter().enumerate() {
            assert_eq!(*value, all[3 + 7 * k], "{k}");
        }
        let again = sliced.sliced(2, 2, 3).unwrap();
        let got = values(&again, 3);
        for (k, value) in got.iter().enumerate() {
            assert_eq!(*value, all[3 + 7 * (2 + 2 * k)]);
        }
    }

    /// Binary-exact grids slice flat.
    #[test]
    fn exact_arithmetic_slices_flat() {
        let g = FloatGrid::plain(Num::PyFloat(0.0), Num::PyFloat(0.5), 100).unwrap();
        assert!(g.arithmetic_exact());
        let sliced = g.sliced(10, 2, 5).unwrap();
        assert!(sliced.parent.is_none());
        assert_eq!(values(&sliced, 5), vec![5.0, 6.0, 7.0, 8.0, 9.0]);
        let tenth = FloatGrid::plain(Num::PyFloat(0.0), Num::PyFloat(0.1), 100).unwrap();
        assert!(!tenth.arithmetic_exact());
    }

    #[test]
    fn whole_parent_slice_is_the_parent() {
        let g = FloatGrid::plain(Num::PyFloat(0.0), Num::PyFloat(0.1), 10).unwrap();
        let back = FloatGrid::new(g.origin, g.step, 10, 0, Some(10), 1).unwrap();
        assert!(back.parent.is_none());
        assert!(FloatGrid::new(g.origin, g.step, 3, 0, Some(10), 0).is_err());
    }

    /// A stride past an i64 steps only one sample, and is held at its limit.
    #[test]
    fn far_strides_hold_at_the_limit() {
        let g = FloatGrid::plain(Num::PyFloat(0.1), Num::PyFloat(0.1), 10).unwrap();
        let far = g.sliced(0, 1 << 62, 1).unwrap().sliced(0, 4, 1).unwrap();
        assert_eq!(far.stride, i64::MAX);
        assert_eq!(values(&far, 1), vec![0.1]);
    }
}
