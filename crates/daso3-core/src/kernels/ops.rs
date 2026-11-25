//! The operations the engine computes for dascore's processors, each as
//! dascore's numpy kernel computes it: on float32 and float64 data with no
//! NaN (numpy's NaN rules and warnings stay numpy's), in numpy's order of
//! operations where that makes the result exact.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis, IxDyn};

use super::dense::Dense;
use super::lanes::{Sample, all_finite, around, dense_of, map_lanes, reduce_lanes, view};
use super::sum::{self, Order};

/// A norm a slice is divided by (`Patch.normalize`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    L1,
    L2,
    Max,
    Bit,
}

/// An operation along one axis that keeps the array's shape.
#[derive(Clone, Debug, PartialEq)]
pub enum Along {
    /// The least-squares line taken out (`detrend`, linear).
    Detrend,
    /// The mean taken out (`demean`, and `detrend` of a constant).
    Demean,
    /// The mean taken out and the deviation scaled to one (`standardize`).
    Standardize,
    Normalize(Norm),
}

/// A reduction of an axis (`mean`, `sum`, ...), numpy's nan-skipping one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Mean,
    Max,
    Min,
    Std,
}

/// One operation of a chain.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Along {
        axis: usize,
        op: Along,
    },
    /// Axes reduced in turn, each kept at length 1 where marked.
    Reduce {
        op: Reduction,
        axes: Vec<(usize, bool)>,
    },
}

/// The float type data hold, which the kernels compute in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Float {
    F32,
    F64,
}

impl Step {
    /// The step run on `input`, of `float`; None where it is numpy's to
    /// run (NaN present, an empty lane, bytes not of the float).
    pub fn run(&self, input: &Dense, float: Float) -> Option<Dense> {
        let out = match float {
            Float::F32 => self.typed::<f32>(input),
            Float::F64 => self.typed::<f64>(input),
        };
        if out.is_some() {
            super::count::COMPUTED.add(1);
        }
        out
    }

    fn typed<T: Sample>(&self, input: &Dense) -> Option<Dense> {
        let x = view::<T>(input)?;
        if x.is_empty() || !all_finite(&x) {
            return None;
        }
        match self {
            Step::Along { axis, op } => {
                let order = Order::along(&x, *axis);
                let out = map_lanes(&x, *axis, |i, o| along(op, i, o, order));
                // scipy's fit stays finite where the closed form overflows
                if *op == Along::Detrend && !all_finite(&out.view()) {
                    return None;
                }
                Some(dense_of(out))
            }
            Step::Reduce { op, axes } => {
                let mut held: Option<ArrayD<T>> = None;
                for &(axis, keep) in axes {
                    let source = held.as_ref().map_or_else(|| x.view(), |h| h.view());
                    // an overflow made NaN, which numpy's next reduction skips
                    if held.is_some() && !all_finite(&source) {
                        return None;
                    }
                    let mut out = reduced(*op, &source, axis);
                    if keep {
                        out.insert_axis_inplace(Axis(axis));
                    }
                    held = Some(out);
                }
                held.map(dense_of)
            }
        }
    }

    /// Operations along `axis` run in turn on each lane, in one pass; None
    /// where the engine declines the input.
    pub fn fused(axis: usize, ops: &[&Along], input: &Dense, float: Float) -> Option<Dense> {
        let out = match float {
            Float::F32 => fused::<f32>(axis, ops, input),
            Float::F64 => fused::<f64>(axis, ops, input),
        };
        if out.is_some() {
            super::count::COMPUTED.add(ops.len());
        }
        out
    }

    /// The shape the step makes of an array of `shape`.
    pub fn shape(&self, shape: &[usize]) -> Vec<usize> {
        let mut out = shape.to_vec();
        if let Step::Reduce { axes, .. } = self {
            for &(axis, keep) in axes {
                match keep {
                    true => out[axis] = 1,
                    false => drop(out.remove(axis)),
                }
            }
        }
        out
    }
}

fn fused<T: Sample>(axis: usize, ops: &[&Along], input: &Dense) -> Option<Dense> {
    let x = view::<T>(input)?;
    if x.is_empty() || !all_finite(&x) {
        return None;
    }
    // each op reads a lane laid out as the input's (`like`), so in its order
    let order = Order::along(&x, axis);
    let overflowed = std::sync::atomic::AtomicBool::new(false);
    let out = map_lanes(&x, axis, |lane, mut out| {
        let mut held = lane.to_owned();
        let mut next = held.clone();
        for (k, op) in ops.iter().enumerate() {
            // a lane an op made not finite is the next op's numpy's to run
            if k > 0 && !held.iter().all(|v| v.is_finite()) {
                overflowed.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            along(op, held.view(), next.view_mut(), order);
            std::mem::swap(&mut held, &mut next);
        }
        out.assign(&held);
    });
    let unfinite = ops.contains(&&Along::Detrend) && !all_finite(&out.view());
    match overflowed.into_inner() || unfinite {
        true => None,
        false => Some(dense_of(out)),
    }
}

/// numpy's `fmax`/`fmin` reduction of a finite lane: the extreme value,
/// found with the float's own max or min; where it is zero, the sign of
/// the first zero, as a reduction keeping the earlier of equal samples
/// gives it.
fn extremum<T: Sample>(lane: ArrayView1<'_, T>, pick: impl Fn(T, T) -> T) -> T {
    let found = match lane.as_slice() {
        // finite, so any order gives the same value: sixteen at a time
        Some(values) => {
            let mut acc = [values[0]; 16];
            let blocks = values.chunks_exact(16);
            let rest = blocks.remainder();
            for block in blocks {
                acc.iter_mut()
                    .zip(block)
                    .for_each(|(a, &v)| *a = pick(*a, v));
            }
            rest.iter()
                .fold(acc.into_iter().fold(values[0], &pick), |a, &v| pick(a, v))
        }
        None => lane.iter().skip(1).fold(lane[0], |acc, &x| pick(acc, x)),
    };
    match found == T::zero() {
        true => *lane.iter().find(|x| **x == T::zero()).expect("a zero"),
        false => found,
    }
}

/// Columns an extreme across rows takes at a time, one job on the pool.
const COLUMNS: usize = 1 << 12;

/// A reduction of `axis`. An extreme across the rows of a C-ordered array
/// runs a row into the next over blocks of columns, as numpy's reduction
/// across rows runs, and keeps the first zero's sign in a lane whose
/// extreme is zero; anything else is reduced lane by lane.
fn reduced<T: Sample>(op: Reduction, x: &ArrayViewD<'_, T>, axis: usize) -> ArrayD<T> {
    let rows = x.as_slice().is_some() && around(x.shape(), axis).2 > 1;
    match op {
        Reduction::Max if rows => across(x, axis, T::max),
        Reduction::Min if rows => across(x, axis, T::min),
        _ => {
            let order = Order::along(x, axis);
            reduce_lanes(x, axis, |lane| reduce(op, lane, order))
        }
    }
}

/// An extreme across the rows of a C-ordered array, over blocks of
/// columns, each a job on the pool.
fn across<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    pick: impl Fn(T, T) -> T + Sync + Send,
) -> ArrayD<T> {
    let (outer, n, inner) = around(x.shape(), axis);
    let values = x.as_slice().expect("a C-ordered array");
    let blocks = inner.div_ceil(COLUMNS);
    let parts = crate::pool::each(outer * blocks, |job| {
        let (o, b) = (job / blocks, job % blocks);
        let (k0, k1) = (b * COLUMNS, ((b + 1) * COLUMNS).min(inner));
        let row = |i: usize| &values[(o * n + i) * inner + k0..(o * n + i) * inner + k1];
        let mut acc = row(0).to_vec();
        for i in 1..n {
            acc.iter_mut()
                .zip(row(i))
                .for_each(|(a, &v)| *a = pick(*a, v));
        }
        for (k, a) in acc.iter_mut().enumerate().filter(|(_, a)| **a == T::zero()) {
            *a = *(0..n)
                .map(|i| &row(i)[k])
                .find(|v| **v == T::zero())
                .expect("a zero");
        }
        acc
    });
    let mut shape = x.shape().to_vec();
    shape.remove(axis);
    ArrayD::from_shape_vec(IxDyn(&shape), parts.concat()).expect("the reduced shape")
}

fn reduce<T: Sample>(op: Reduction, lane: ArrayView1<'_, T>, order: Order) -> T {
    match op {
        Reduction::Sum => sum::lane(lane, order),
        Reduction::Mean => sum::mean(lane, order),
        Reduction::Std => sum::std(lane, order),
        Reduction::Max => extremum(lane, T::max),
        Reduction::Min => extremum(lane, T::min),
    }
}

/// `x / divisor`, a zero divisor read as one, as dascore guards it.
fn divided<T: Sample>(x: T, divisor: T) -> T {
    x / if divisor == T::zero() {
        T::one()
    } else {
        divisor
    }
}

fn along<T: Sample>(op: &Along, x: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>, order: Order) {
    match op {
        Along::Demean => {
            let m = sum::mean(x, order);
            out.zip_mut_with(&x, |o, &v| *o = v - m);
        }
        Along::Standardize => {
            let (m, s) = (sum::mean(x, order), sum::std(x, order));
            out.zip_mut_with(&x, |o, &v| *o = (v - m) / s);
        }
        Along::Normalize(norm) => {
            let divisor = match norm {
                Norm::L1 => sum::lane_of(x, order, |v| v.abs()),
                Norm::L2 => sum::lane_of(x, order, |v| v.abs() * v.abs()).sqrt(),
                Norm::Max => extremum(x.mapv(|v| v.abs()).view(), T::max),
                Norm::Bit => {
                    out.zip_mut_with(&x, |o, &v| *o = divided(v, v.abs()));
                    return;
                }
            };
            out.zip_mut_with(&x, |o, &v| *o = divided(v, divisor));
        }
        Along::Detrend => detrend(x, out),
    }
}

/// The lane less its least-squares line, fitted in float64 about the
/// lane's middle sample.
fn detrend<T: Sample>(x: ArrayView1<'_, T>, mut out: ArrayViewMut1<'_, T>) {
    let n = x.len();
    let values: Vec<f64> = x.iter().map(|v| v.wide()).collect();
    let mean = sum::pairwise(&values) / n as f64;
    let middle = (n as f64 - 1.0) / 2.0;
    // the sum of squared offsets from the middle, n(n² - 1)/12
    let spread = n as f64 * (n as f64 * n as f64 - 1.0) / 12.0;
    let covariance: Vec<f64> = (values.iter().enumerate())
        .map(|(i, v)| (i as f64 - middle) * (v - mean))
        .collect();
    let slope = match n {
        0 | 1 => 0.0,
        _ => sum::pairwise(&covariance) / spread,
    };
    for (i, (o, v)) in out.iter_mut().zip(&values).enumerate() {
        *o = T::narrow(v - (mean + slope * (i as f64 - middle)));
    }
}
