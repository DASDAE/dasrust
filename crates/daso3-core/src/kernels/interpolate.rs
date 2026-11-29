//! scipy's linear `interp1d` along an axis, extrapolating past the ends
//! (`Patch.interpolate`, and the interpolation `Patch.resample` ends with
//! where its new step is not exact). The new samples' places and weights
//! are worked out once, as scipy's `_call_linear` works them out; each new
//! row along the axis is then the two old rows beside it, weighted. Every
//! operation is numpy's, in its precision and order, so the results are
//! scipy's bit for bit.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use ndarray::{ArrayD, ArrayViewD, ArrayViewMutD, Axis, Zip};

use super::lanes::{Sample, laid};

/// The old samples' positions, as numpy holds the coordinate's numbers:
/// integers (a time's nanoseconds) or floats.
pub enum Knots<'a> {
    Int(&'a [i64]),
    Float(&'a [f64]),
}

/// Where each new sample falls along `axis`, and the weights of the old
/// samples on either side of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub axis: usize,
    /// The old samples.
    knots: usize,
    /// Each new sample's old samples above and below it, in the order
    /// the data hold them.
    hi: Vec<usize>,
    lo: Vec<usize>,
    w_hi: Vec<f64>,
    w_lo: Vec<f64>,
}

impl Linear {
    /// The interpolation at `new` of samples at `knots`: `searchsorted`
    /// clipped to 1..n-1, both in float64 as numpy compares them, then
    /// `(new - x_lo) / (x_hi - x_lo)` and `(x_hi - new) / (x_hi - x_lo)`,
    /// the gap an integer where the positions are. Positions strictly
    /// decreasing are taken in reverse, as scipy sorts them. None where they
    /// are fewer than two or neither strictly increasing nor decreasing
    /// (scipy divides by a gap of zero), or a position is not finite.
    pub fn new(axis: usize, knots: Knots<'_>, new: &[f64]) -> Option<Linear> {
        let mut ints: Vec<i64> = match knots {
            Knots::Int(x) => x.to_vec(),
            Knots::Float(_) => vec![],
        };
        let mut floats: Vec<f64> = match knots {
            Knots::Int(x) => x.iter().map(|&v| v as f64).collect(),
            Knots::Float(x) => x.to_vec(),
        };
        let n = floats.len();
        let decreasing = match knots {
            Knots::Int(x) => x.windows(2).all(|w| w[0] > w[1]),
            Knots::Float(x) => x.windows(2).all(|w| w[0] > w[1]),
        };
        if decreasing {
            ints.reverse();
            floats.reverse();
        }
        let increasing = match knots {
            Knots::Int(_) => ints.windows(2).all(|w| w[0] < w[1]),
            Knots::Float(_) => floats.windows(2).all(|w| w[0] < w[1]),
        };
        let finite = floats.iter().chain(new).all(|v| v.is_finite());
        if n < 2 || !increasing || !finite {
            return None;
        }
        let gap = |lo: usize| match knots {
            Knots::Int(_) => ints[lo + 1].checked_sub(ints[lo]).map(|g| g as f64),
            Knots::Float(_) => Some(floats[lo + 1] - floats[lo]),
        };
        // the data's own place of a sorted position
        let held = |k: usize| if decreasing { n - 1 - k } else { k };
        let mut out = Linear {
            axis,
            knots: n,
            hi: vec![],
            lo: vec![],
            w_hi: vec![],
            w_lo: vec![],
        };
        for &v in new {
            let at = floats.partition_point(|&x| x < v).clamp(1, n - 1);
            let gap = gap(at - 1)?;
            out.hi.push(held(at));
            out.lo.push(held(at - 1));
            out.w_hi.push((v - floats[at - 1]) / gap);
            out.w_lo.push((floats[at] - v) / gap);
        }
        Some(out)
    }

    /// The old samples it takes.
    pub fn knots(&self) -> usize {
        self.knots
    }

    /// The new samples it makes.
    pub fn len(&self) -> usize {
        self.hi.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hi.is_empty()
    }

    /// The interpolation of `x`, in float64 as scipy's weights make it, laid
    /// out as scipy lays it out: the axis slowest in memory, the others in
    /// order. None where a result is not finite, which numpy may warn of.
    pub fn interpolated<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<f64>> {
        let mut shape = x.shape().to_vec();
        shape[self.axis] = self.len();
        let order: Vec<usize> = std::iter::once(self.axis)
            .chain((0..shape.len()).filter(|&a| a != self.axis))
            .collect();
        let mut out = laid::<f64>(&shape, &order);
        self.into(x, out.view_mut()).then_some(out)
    }

    /// The interpolation of `x` into `out`, of its shape with the new
    /// samples along the axis, which the engine hands it; false where a
    /// result is not finite.
    pub fn into<T: Sample>(&self, x: &ArrayViewD<'_, T>, mut out: ArrayViewMutD<'_, f64>) -> bool {
        let axis = Axis(self.axis);
        let finite = AtomicBool::new(true);
        let row = |k: usize, o: ArrayViewMutD<'_, f64>| {
            let (w_hi, w_lo) = (self.w_hi[k], self.w_lo[k]);
            let upper = x.index_axis(axis, self.hi[k]);
            let lower = x.index_axis(axis, self.lo[k]);
            let ok = Zip::from(o)
                .and(&upper)
                .and(&lower)
                .fold(true, |ok, o, &a, &b| {
                    *o = w_hi * a.wide() + w_lo * b.wide();
                    ok & o.is_finite()
                });
            if !ok {
                finite.store(false, Relaxed);
            }
        };
        let large = crate::pool::splits(out.len());
        let zip = Zip::indexed(out.axis_iter_mut(axis));
        #[cfg(not(target_family = "wasm"))]
        if large {
            crate::pool::install(|| zip.par_for_each(row));
            return finite.into_inner();
        }
        let _ = large;
        zip.for_each(row);
        finite.into_inner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn new_samples_are_weighted_as_scipy_weights_them() {
        let x = Array2::from_shape_fn((3, 4), |(i, j)| (i * 10 + j) as f32).into_dyn();
        // between, on, and past both ends of 0, 1, 2, 3 along axis 1
        let linear = Linear::new(
            1,
            Knots::Float(&[0.0, 1.0, 2.0, 3.0]),
            &[0.5, 2.0, -1.0, 4.0],
        );
        let out = linear
            .expect("increasing knots")
            .interpolated(&x.view())
            .unwrap();
        let row: Vec<f64> = out.index_axis(Axis(0), 1).iter().copied().collect();
        assert_eq!(row, [10.5, 12.0, 9.0, 14.0]);
        // laid out with the axis slowest in memory, as scipy's
        assert_eq!(out.strides(), [1, 3]);
        // nanoseconds: the gap an integer
        let ns = [1_600_000_000_000_000_000, 1_600_000_000_000_000_010];
        let linear = Linear::new(0, Knots::Int(&ns), &[1.6e18 + 4.0]).unwrap();
        assert_eq!(linear.len(), 1);
        assert!(!linear.is_empty());
        let none = Linear::new(0, Knots::Int(&ns), &[]).unwrap();
        assert!(none.is_empty());
        // descending, taken in reverse
        let back = Linear::new(1, Knots::Float(&[3.0, 2.0, 1.0, 0.0]), &[0.5, 4.0]).unwrap();
        let out = back.interpolated(&x.view()).unwrap();
        let row: Vec<f64> = out.index_axis(Axis(0), 1).iter().copied().collect();
        assert_eq!(row, [12.5, 9.0]);
        assert!(Linear::new(0, Knots::Float(&[0.0, 0.0]), &[0.0]).is_none());
        assert!(Linear::new(0, Knots::Float(&[1.0]), &[0.0]).is_none());
    }
}
