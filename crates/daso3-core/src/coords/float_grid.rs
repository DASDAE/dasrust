//! Float grids: evenly sampled labels spaced as numpy's `linspace` spaces
//! them, bit for bit. Origin and step keep their numpy or Python types, since
//! those decide the arithmetic. A slice keeps its parent's grid and maps
//! samples through `k0` and `stride`, so every label stays the one the
//! parent computes.

use crate::coords::error::{Error, Result};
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

    /// A plain grid: `Grid(origin, step, 0, count)`.
    pub fn plain(origin: Num, step: Num, count: i64) -> Result<FloatGrid> {
        FloatGrid::new(origin, step, count, 0, None, 1)
    }

    fn total(&self) -> i64 {
        self.parent.unwrap_or(self.count)
    }

    /// The spacing between neighbouring labels.
    pub fn step(&self) -> Result<Num> {
        Ok((self.step * Num::PyInt(self.stride as i128))?)
    }

    /// The labels at these indices, which may lie outside the run, as
    /// `dtype`; array arithmetic, so no scalar warnings.
    pub fn labels(&self, indices: &[i64], dtype: &DType) -> Result<Column> {
        crate::values::num::quietly(|| self.array_labels(indices, dtype))
    }

    fn array_labels(&self, indices: &[i64], dtype: &DType) -> Result<Column> {
        let total = self.total();
        let positions = indices
            .iter()
            .map(|i| self.k0.wrapping_add(i.wrapping_mul(self.stride)));
        let mut out = Column::empty(dtype, indices.len())
            .ok_or_else(|| Error::coord("A grid needs a numeric dtype."))?;
        if total == 1 || dtype.is_time() {
            for pos in positions {
                out.push((self.origin + (Num::i64(pos) * self.step)?)?);
            }
            return Ok(out);
        }
        // Match linspace's inferred floating dtype, rounding, and exact endpoint.
        let start = self.origin;
        let last = ((start + (self.step * Num::PyInt(total as i128))?)? - self.step)?;
        let wide = wide_float(start, last);
        let delta = (last.cast(wide) - start.cast(wide))?;
        let spacing = (delta / Num::PyInt(total as i128 - 1))?;
        let flat = spacing.num_eq(Num::PyInt(0));
        let scaled_ty = NumTy::promote(wide, start.ty()).unwrap_or(wide);
        let where_ty = NumTy::promote(last.ty(), scaled_ty).unwrap_or(scaled_ty);
        if let (NumTy::Float(w), true) = (wide, scaled_ty == wide && where_ty == wide) {
            let (first, last) = (start.cast(wide).as_f64(), last.cast(wide).as_f64());
            let (spacing, delta) = (spacing.as_f64(), delta.as_f64());
            let denom = (total - 1) as f64;
            let values: Vec<f64> = positions
                .map(|pos| {
                    if pos == total - 1 {
                        last
                    } else {
                        linspace_label(w, pos, first, spacing, delta, denom, flat)
                    }
                })
                .collect();
            if *dtype == DType::Float(w) {
                return Ok(Column::Float(values, w));
            }
            for value in values {
                out.push(Num::Float(value, w));
            }
            return Ok(out);
        }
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
        Ok(out)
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
        FloatGrid::new(
            self.origin,
            self.step,
            count,
            self.k0 + first * self.stride,
            Some(self.total()),
            self.stride * stride,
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

    /// The terms naming the run's labels (`Grid.canonical`).
    pub fn canonical(&self) -> (Num, Num, i64, Option<(i64, i64, i64)>) {
        (
            self.origin,
            self.step,
            self.count,
            self.parent.map(|p| (p, self.k0, self.stride)),
        )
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
fn linspace_label(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn values(g: &FloatGrid, n: i64) -> Vec<f64> {
        let column = g.labels(&(0..n).collect::<Vec<_>>(), &DType::F64).unwrap();
        column.nums().map(Num::as_f64).collect()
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
}
