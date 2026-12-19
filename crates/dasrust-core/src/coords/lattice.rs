//! Labels and the sample lattices they lie on (`chunk_plan._sample_lattices`,
//! `_lattice_label`, `_own_label_at`, `_precision`, `_outward`,
//! `_exact_grids`), and the labels a float grid the index records gives
//! (`_sharp`, `_recorded_samples`, `_nearest_labels`).
//!
//! Labels are numbers of one of two kinds. Ticks are whole numbers
//! (nanoseconds for time, the integers themselves otherwise) whose
//! lattices are exact fractions, worked in i128 so a long fractional
//! grid's products never overflow. Floats follow numpy's float64
//! arithmetic operation for operation.

use std::cmp::Ordering;

use super::numbers::{nan_to_num, np_max};
use crate::coords::build::spacing;
use crate::coords::float_grid::FloatGrid;
use crate::error::{Error, Result};
use crate::values::exact::checked_floor_div;
use crate::values::tolerance::{
    GRID_RTOL, GRID_SNAP_RTOL, GRID_ULPS, MIN_FRACTION_TICKS, READ_PAD,
};
use crate::values::{DType, FloatTy, Num};

/// One tick label of a lattice, in Python ints:
/// `base + (phase - ((phase - (x - base) * den) // stride + before) * stride) // den`.
/// None where Python would raise (a zero divisor) or the answer is no
/// int64.
pub(crate) fn tick_label(
    x: i64,
    base: i64,
    stride: i64,
    den: i64,
    phase: i64,
    before: bool,
) -> Option<i64> {
    let (x, base, stride, den, phase) = (
        x as i128,
        base as i128,
        stride as i128,
        den as i128,
        phase as i128,
    );
    let inner = phase.checked_sub((x - base).checked_mul(den)?)?;
    let k = checked_floor_div(inner, stride)?.checked_add(i128::from(before))?;
    let num = phase.checked_sub(k.checked_mul(stride)?)?;
    let found = base.checked_add(checked_floor_div(num, den)?)?;
    i64::try_from(found).ok()
}

/// One float label of a lattice:
/// `base + (ceil((x - base) / stride - 1e-9) - before) * stride`.
fn float_label(x: f64, base: f64, stride: f64, before: bool) -> f64 {
    base + (((x - base) / stride - GRID_SNAP_RTOL).ceil() - f64::from(u8::from(before))) * stride
}

/// The error Python gives an int too large for int64.
pub fn overflow() -> Error {
    Error::overflow("Python int too large to convert to C long")
}

/// A label kind: whole ticks (i64) or float64.
pub trait Label: Copy + PartialOrd + Send + Sync + Default + std::fmt::Debug + 'static {
    /// Whether labels are whole ticks.
    const TICKS: bool;
    /// The label as numpy's `astype(float64)` gives it.
    fn f(self) -> f64;
    /// `a - b` (int64 wraps as numpy does).
    fn minus(self, other: Self) -> Self;
    /// `a + b`.
    fn plus(self, other: Self) -> Self;
    /// `self * sign` for a sign of +-1.
    fn signed(self, sign: i64) -> Self;
    /// `self + whole(offset)` for ticks (`ceil` if `up`, else `floor`),
    /// `self + offset` for floats.
    fn offset(self, offset: f64, up: bool) -> Self;
    /// The next label up: a tick, or the next float.
    fn next_up(self) -> Self;
    /// The bump past a label which still names it: a tick, or a float
    /// rounding of the row's own step.
    fn bump(own: f64) -> Self;
    /// The first lattice label at or after `x` (the last before it).
    fn lattice(x: Self, lat: &Lattice, row: usize, before: bool) -> Result<Self>;
    /// Ordering for sorting (NaN last, -0.0 equal to 0.0).
    fn order(self, other: Self) -> Ordering;
    /// Zero.
    fn zero() -> Self;
    /// The label as Python's `int` gives it.
    fn as_i128(self) -> i128;
    /// An int64 tick as a label (a float for float labels).
    fn from_i64(v: i64) -> Self;
    /// A float as a label (truncated to a tick, as `astype(int64)` does).
    fn from_f64(v: f64) -> Self;
    /// Whether the label is NaN.
    fn is_nan(self) -> bool;

    /// The label as a number: an int64 tick, or a float64.
    fn num(self) -> Num {
        if Self::TICKS {
            Num::i64(self.as_i128() as i64)
        } else {
            Num::f64(self.f())
        }
    }

    /// A number as a label (a float truncated to a tick).
    fn from_num(x: Num) -> Self {
        match x.int_value() {
            Some(v) => Self::from_i64(v as i64),
            None => Self::from_f64(x.as_f64()),
        }
    }
}

impl Label for i64 {
    const TICKS: bool = true;
    fn f(self) -> f64 {
        self as f64
    }
    fn minus(self, other: Self) -> Self {
        self.wrapping_sub(other)
    }
    fn plus(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    fn signed(self, sign: i64) -> Self {
        self.wrapping_mul(sign)
    }
    fn offset(self, offset: f64, up: bool) -> Self {
        let whole = if up { offset.ceil() } else { offset.floor() };
        self.wrapping_add(whole as i64)
    }
    fn next_up(self) -> Self {
        self.wrapping_add(1)
    }
    fn bump(_own: f64) -> Self {
        1
    }
    fn lattice(x: Self, lat: &Lattice, row: usize, before: bool) -> Result<Self> {
        let (den, phase) = (lat.den[row], lat.phase[row]);
        let stride = if lat.stride_i[row] > 0 {
            lat.stride_i[row]
        } else {
            1
        };
        tick_label(x, lat.base_i[row], stride, den, phase, before).ok_or_else(overflow)
    }
    fn order(self, other: Self) -> Ordering {
        self.cmp(&other)
    }
    fn zero() -> Self {
        0
    }
    fn as_i128(self) -> i128 {
        self as i128
    }
    fn from_i64(v: i64) -> Self {
        v
    }
    fn from_f64(v: f64) -> Self {
        v as i64
    }
    fn is_nan(self) -> bool {
        false
    }
}

impl Label for f64 {
    const TICKS: bool = false;
    fn f(self) -> f64 {
        self
    }
    fn minus(self, other: Self) -> Self {
        self - other
    }
    fn plus(self, other: Self) -> Self {
        self + other
    }
    fn signed(self, sign: i64) -> Self {
        self * sign as f64
    }
    fn offset(self, offset: f64, _up: bool) -> Self {
        self + offset
    }
    fn next_up(self) -> Self {
        // numpy's nextafter(x, inf): NaN stays NaN, inf stays inf
        f64::next_up(self)
    }
    fn bump(own: f64) -> Self {
        2.0 * GRID_SNAP_RTOL * nan_to_num(own)
    }
    fn lattice(x: Self, lat: &Lattice, row: usize, before: bool) -> Result<Self> {
        let stride = if lat.stride_f[row] > 0.0 {
            lat.stride_f[row]
        } else {
            1.0
        };
        Ok(float_label(x, lat.base_f[row], stride, before))
    }
    fn order(self, other: Self) -> Ordering {
        match self.partial_cmp(&other) {
            Some(x) => x,
            None => self.is_nan().cmp(&other.is_nan()),
        }
    }
    fn zero() -> Self {
        0.0
    }
    fn as_i128(self) -> i128 {
        self as i128
    }
    fn from_i64(v: i64) -> Self {
        v as f64
    }
    fn from_f64(v: f64) -> Self {
        v
    }
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
}

/// Each row's source sample grid (`chunk_plan._sample_lattices`):
/// tick labels are `base + (phase + k * stride) // den`, float ones
/// `base + k * stride`; a zero stride is an unknown lattice. Tick labels
/// keep an integer lattice, whose float terms follow it.
#[derive(Clone, Debug, Default)]
pub struct Lattice {
    pub base_i: Vec<i64>,
    pub stride_i: Vec<i64>,
    pub base_f: Vec<f64>,
    pub stride_f: Vec<f64>,
    pub den: Vec<i64>,
    pub phase: Vec<i64>,
    pub width: Vec<f64>,
}

impl Lattice {
    /// A lattice of whole-tick terms; float bases and strides follow.
    pub fn new(
        base: Vec<i64>,
        stride: Vec<i64>,
        den: Vec<i64>,
        phase: Vec<i64>,
        width: Vec<f64>,
    ) -> Lattice {
        let base_f = base.iter().map(|&x| x as f64).collect();
        let stride_f = stride.iter().map(|&x| x as f64).collect();
        Lattice {
            base_i: base,
            stride_i: stride,
            base_f,
            stride_f,
            den,
            phase,
            width,
        }
    }

    /// A lattice of float terms, for float labels.
    pub fn floats(base: Vec<f64>, stride: Vec<f64>, width: Vec<f64>) -> Lattice {
        let n = base.len();
        Lattice {
            base_i: vec![],
            stride_i: vec![],
            base_f: base,
            stride_f: stride,
            den: vec![1; n],
            phase: vec![0; n],
            width,
        }
    }

    /// The rows at these positions.
    pub fn take(&self, rows: &[usize]) -> Lattice {
        let pick_i = |v: &Vec<i64>| -> Vec<i64> {
            if v.is_empty() {
                vec![]
            } else {
                rows.iter().map(|&i| v[i]).collect()
            }
        };
        let pick_f = |v: &Vec<f64>| -> Vec<f64> { rows.iter().map(|&i| v[i]).collect() };
        Lattice {
            base_i: pick_i(&self.base_i),
            stride_i: pick_i(&self.stride_i),
            base_f: pick_f(&self.base_f),
            stride_f: pick_f(&self.stride_f),
            den: pick_i(&self.den),
            phase: pick_i(&self.phase),
            width: pick_f(&self.width),
        }
    }

    /// Each row's exact spacing between its own labels, as a float
    /// (`chunk_plan._own_steps`); NaN where it states none.
    pub fn own_steps(&self) -> Vec<f64> {
        (0..self.base_f.len())
            .map(|i| {
                let (stride, width) = (self.stride_f[i], self.width[i]);
                let exact = if self.den[i] > 1 {
                    stride / self.den[i] as f64
                } else if stride > 0.0 {
                    stride
                } else {
                    width
                };
                if width.is_finite() && width > 0.0 {
                    exact
                } else {
                    f64::NAN
                }
            })
            .collect()
    }

    /// Each row's first own label at or past `first + offset` (the last
    /// one at or before it, unless `after`), as `chunk_plan._own_label_at`.
    ///
    /// `first` and the answer are forward numbers; a descending row asks
    /// its value-space lattice for the last label at or below the negated
    /// value. A row whose lattice is unknown counts its own steps from
    /// `first`, or, unless `snap`, answers with the position asked about.
    #[expect(clippy::too_many_arguments)]
    pub fn own_label_at<T: Label>(
        &self,
        offset: &[f64],
        rows: &[usize],
        forward: &[i64],
        first: &[T],
        own: &[f64],
        after: bool,
        snap: bool,
    ) -> Result<Vec<T>> {
        let mut out = Vec::with_capacity(offset.len());
        for i in 0..offset.len() {
            let row = rows[i];
            let off = nan_to_num(offset[i]);
            let x = first[i].offset(off, after);
            let value = x.signed(forward[i]);
            let found = if self.stride_f[row] > 0.0 {
                let low = after == (forward[i] > 0);
                let label = if low {
                    T::lattice(value, self, row, false)?
                } else {
                    T::lattice(value.plus(T::bump(own[i])), self, row, true)?
                };
                Some(label.signed(forward[i]))
            } else {
                None
            };
            out.push(match found {
                Some(label) => label,
                None => {
                    let k = off / own[i];
                    let steps = if after {
                        (k - 1e-9).ceil()
                    } else {
                        (k + 1e-9).floor()
                    };
                    let steps = if snap {
                        nan_to_num(steps * own[i])
                    } else {
                        off
                    };
                    first[i].offset(steps, after)
                }
            });
        }
        Ok(out)
    }
}

/// What a label is known to (`chunk_plan._precision`): a tick on a
/// fractional step, or float exactness in the stored dtype.
pub fn precision<T: Label>(step: f64, narrow: bool, a: T, b: T) -> f64 {
    precision_of(T::TICKS, step, narrow, a, b)
}

/// `chunk_plan._precision` with the tick decision given apart from the
/// label type (an integer coordinate a frame holds in floats).
pub fn precision_of<T: Label>(ticks: bool, step: f64, narrow: bool, a: T, b: T) -> f64 {
    if ticks {
        return if step >= MIN_FRACTION_TICKS { 1.0 } else { 0.0 };
    }
    let biggest = np_max(a.f().abs(), b.f().abs());
    let width = if narrow { FloatTy::F32 } else { FloatTy::F64 };
    let ulp = spacing(biggest, width);
    np_max(GRID_RTOL * nan_to_num(step), GRID_ULPS * ulp)
}

/// A float label moved toward `sign` by `GRID_ULPS` ulps of `scale`, the
/// row's largest label in size, in its stored width (`_outward`): a label
/// rebuilt from a row's start and step can differ in its last places from
/// the one that loads. Never past a read's pad of `step`, so it takes in
/// no neighbour where an ulp is a step or more.
pub fn outward(label: f64, scale: f64, step: f64, narrow: bool, sign: f64) -> f64 {
    let width = if narrow { FloatTy::F32 } else { FloatTy::F64 };
    let ulp = spacing(width.round(scale), width);
    // numpy's fmin: a NaN on one side gives the other
    label + sign * (GRID_ULPS * ulp).min(READ_PAD * step.abs())
}

/// Whether a float grid's labels are known well inside half a step
/// (`_sharp`): short of its precision, where three float allowances reach
/// half a step and loading may take a bound to a label other than its
/// nearest. `scale` is the largest value the grid computes a label from,
/// NaN for none.
pub fn sharp(step: f64, narrow: bool, (low, high): (f64, f64), scale: f64) -> bool {
    let biggest = np_max(np_max(low.abs(), high.abs()), scale.abs());
    let width = if narrow { FloatTy::F32 } else { FloatTy::F64 };
    let step = step.abs();
    let precision = np_max(
        GRID_RTOL * nan_to_num(step),
        GRID_ULPS * spacing(biggest, width),
    );
    6.0 * precision < step
}

/// The largest value a float grid computes a label from (`_grid_scales`):
/// a patch cut from a longer grid rounds at that grid's scale.
pub fn grid_scale(grid: &FloatGrid) -> f64 {
    let total = grid.parent.unwrap_or(grid.count) as f64;
    grid.origin.as_f64().abs() + grid.step.as_f64().abs() * total
}

/// A float grid's label at position `k`, as float64 (`_grid_labels`).
fn grid_label(grid: &FloatGrid, dtype: &DType, k: i64) -> Option<f64> {
    Some(grid.labels(&[k], dtype).ok()?.get(0).as_f64())
}

/// A float grid's last position and its first and last labels
/// (`_grid_frame`).
fn grid_frame(grid: &FloatGrid, dtype: &DType) -> Option<(i64, f64, f64)> {
    let last = grid.count - 1;
    Some((
        last,
        grid_label(grid, dtype, 0)?,
        grid_label(grid, dtype, last)?,
    ))
}

/// The grid position of a value, by the grid's first and last labels.
fn position(value: f64, (last, first, end): (i64, f64, f64)) -> f64 {
    nan_to_num((value - first) * last as f64 / (end - first))
}

/// The label of a float grid nearest `value` (`_nearest_labels`).
pub fn nearest_label(grid: &FloatGrid, dtype: &DType, value: f64) -> Option<f64> {
    let frame = grid_frame(grid, dtype)?;
    let at = position(value, frame)
        .round_ties_even()
        .clamp(0.0, frame.0 as f64);
    grid_label(grid, dtype, at as i64)
}

/// The least and greatest labels of a float grid inside `(lo, hi)`, each
/// end first moved out by `margin` (`_recorded_samples`): the labels its
/// file holds. None inside states its least past its greatest (inf and
/// -inf).
pub fn recorded_samples(
    grid: &FloatGrid,
    dtype: &DType,
    (lo, hi): (f64, f64),
    margin: f64,
) -> Option<(f64, f64)> {
    let (lo, hi) = (lo - margin, hi + margin);
    let frame = grid_frame(grid, dtype)?;
    let last = frame.0;
    let (a, b) = (position(lo, frame), position(hi, frame));
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    // the first and last positions inside are within a sample of these
    let mut picks = [last + 1, -1];
    for (n, base) in [a.ceil(), b.floor()].into_iter().enumerate() {
        let base = base as i64;
        for k in (-1..=1).map(|d| base.saturating_add(d).clamp(0, last)) {
            let label = grid_label(grid, dtype, k)?;
            if label >= lo && label <= hi {
                picks[n] = if n == 0 {
                    picks[n].min(k)
                } else {
                    picks[n].max(k)
                };
            }
        }
    }
    if picks[0] > picks[1] {
        return Some((f64::INFINITY, f64::NEG_INFINITY));
    }
    let (x, y) = (
        grid_label(grid, dtype, picks[0])?,
        grid_label(grid, dtype, picks[1])?,
    );
    Some((x.min(y), x.max(y)))
}

/// Whether a float grid's labels need no rounding (`_exact_grids`): the
/// labels rebuilt from its start, step and count are the ones that load.
/// Labels stored narrower than float64 are rounded copies, so never count.
pub fn exact_grid(origin: f64, step: f64, count: f64, narrow: bool) -> bool {
    let usable = origin.is_finite() && step.is_finite() && count.is_finite() && count >= 1.0;
    usable
        && !narrow
        && FloatGrid::plain(Num::f64(origin), Num::f64(step), count as i64)
            .is_ok_and(|g| g.arithmetic_exact())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten float32 labels a tenth apart, cut at 5 from a grid of 30 at -1000.3.
    fn cut() -> (FloatGrid, DType) {
        let f = |x: f64| Num::Float(f64::from(x as f32), FloatTy::F32);
        let grid = FloatGrid::new(f(-1000.3), f(0.1), 10, 5, Some(30), 1).unwrap();
        (grid, DType::Float(FloatTy::F32))
    }

    fn labels(grid: &FloatGrid, dtype: &DType) -> Vec<f64> {
        let column = grid
            .labels(&(0..grid.count).collect::<Vec<_>>(), dtype)
            .unwrap();
        (0..column.len()).map(|i| column.get(i).as_f64()).collect()
    }

    #[test]
    fn a_selection_states_the_labels_inside() {
        let (grid, dtype) = cut();
        let held = labels(&grid, &dtype);
        let (lo, hi) = (held[2] - 0.03, held[6] + 0.03);
        assert_eq!(
            recorded_samples(&grid, &dtype, (lo, hi), 0.0),
            Some((held[2], held[6]))
        );
        // a bound on a label keeps it
        let on = recorded_samples(&grid, &dtype, (held[3], held[7]), 0.0);
        assert_eq!(on, Some((held[3], held[7])));
    }

    #[test]
    fn a_selection_between_two_labels_holds_none() {
        let (grid, dtype) = cut();
        let held = labels(&grid, &dtype);
        let between = (held[4] + 0.02, held[4] + 0.08);
        let none = recorded_samples(&grid, &dtype, between, 0.0);
        assert_eq!(none, Some((f64::INFINITY, f64::NEG_INFINITY)));
        // a margin reaching a label takes it in
        let near = recorded_samples(&grid, &dtype, between, 0.03);
        assert_eq!(near, Some((held[4], held[5])));
    }

    #[test]
    fn the_nearest_label_is_the_file_s() {
        let (grid, dtype) = cut();
        let held = labels(&grid, &dtype);
        for (k, label) in held.iter().enumerate() {
            assert_eq!(
                nearest_label(&grid, &dtype, label + 0.04),
                Some(*label),
                "{k}"
            );
        }
        assert_eq!(nearest_label(&grid, &dtype, -2000.0), Some(held[0]));
        assert_eq!(nearest_label(&grid, &dtype, 0.0), Some(held[9]));
    }

    #[test]
    fn a_grid_at_its_precision_is_not_sharp() {
        let (grid, _) = cut();
        assert!(sharp(0.1, true, (-1000.0, -999.0), grid_scale(&grid)));
        // float32 labels one apart near 1e7 round by half a step
        assert!(!sharp(1.0, true, (1e7, 1e7 + 10.0), f64::NAN));
        assert!(sharp(1.0, false, (1e7, 1e7 + 10.0), 1e7));
    }
}
