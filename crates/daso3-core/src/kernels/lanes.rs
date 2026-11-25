//! Typed views of dense arrays, and work along one axis of them: each lane
//! along the axis worked on the engine's pool once the array is large.

use std::fmt::Debug;

use ndarray::{
    ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, IxDyn, ShapeBuilder, Zip,
};
use num_traits::Float;

use super::dense::Dense;

/// A float type the kernels compute in: numpy's float32 and float64.
pub trait Sample: Float + arrow_buffer::ArrowNativeType + Send + Sync + Debug + 'static {
    fn wide(self) -> f64;
    fn narrow(value: f64) -> Self;
}

impl Sample for f32 {
    fn wide(self) -> f64 {
        self as f64
    }

    fn narrow(value: f64) -> f32 {
        value as f32
    }
}

impl Sample for f64 {
    fn wide(self) -> f64 {
        self
    }

    fn narrow(value: f64) -> f64 {
        value
    }
}

/// The array as `T`s, viewing its own bytes with their strides, a reversed
/// axis included; None where they are not `T`'s to read in place (another
/// item size, misaligned), or samples share bytes (a broadcast, a sliding
/// window), whose order numpy's kernels take from the copies they make.
pub fn view<T: Sample>(dense: &Dense) -> Option<ArrayViewD<'_, T>> {
    let item = size_of::<T>() as isize;
    if dense.itemsize != item as usize || !(dense.ptr() as usize).is_multiple_of(align_of::<T>()) {
        return None;
    }
    if dense.strides.iter().any(|s| s % item != 0) || !dense.is_distinct() {
        return None;
    }
    // from the lowest address, every stride positive, then the reversed
    // axes turned back
    let mut first = dense.ptr();
    for (&n, &s) in dense.shape.iter().zip(&dense.strides) {
        if s < 0 && n > 0 {
            first = first.wrapping_offset(s * (n as isize - 1));
        }
    }
    let steps: Vec<usize> = dense
        .strides
        .iter()
        .map(|s| (s.unsigned_abs()) / item as usize)
        .collect();
    let shape = IxDyn(&dense.shape).strides(IxDyn(&steps));
    // SAFETY: the elements lie in the buffer (`Dense::viewing`), aligned
    // and of T's size, and the buffer is never written; an empty array
    // reads none.
    let mut out: ArrayViewD<'_, T> = unsafe { ArrayViewD::from_shape_ptr(shape, first.cast()) };
    for (axis, &s) in dense.strides.iter().enumerate() {
        if s < 0 {
            out.invert_axis(Axis(axis));
        }
    }
    Some(out)
}

/// The C-ordered values of `shape` in `bytes`, as `T`s to write; None
/// where they are not `T`'s (another size, misaligned).
pub fn view_mut<'a, T: Sample>(
    bytes: &'a mut [u8],
    shape: &[usize],
) -> Option<ArrayViewMutD<'a, T>> {
    // SAFETY: every bit pattern is a float.
    let (head, values, tail) = unsafe { bytes.align_to_mut::<T>() };
    if !head.is_empty() || !tail.is_empty() {
        return None;
    }
    ArrayViewMutD::from_shape(IxDyn(shape), values).ok()
}

/// The lengths before, along and after `axis`.
pub fn around(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    let outer = shape[..axis].iter().product();
    let inner = shape[axis + 1..].iter().product();
    (outer, shape[axis], inner)
}

/// The dense array an owned array makes, in the array's own layout.
pub fn dense_of<T: Sample>(array: ArrayD<T>) -> Dense {
    let shape = array.shape().to_vec();
    let item = size_of::<T>() as isize;
    let strides: Vec<isize> = array.strides().iter().map(|s| s * item).collect();
    let (values, offset) = array.into_raw_vec_and_offset();
    let offset = offset.unwrap_or(0) * item as usize;
    let buffer = arrow_buffer::Buffer::from_vec(values);
    Dense::viewing(buffer, offset, shape, strides, item as usize)
        .expect("an owned array's elements lie in its values")
}

/// The axes slowest-varying first, by the size of their strides, ties in
/// the axes' own order, as C order breaks them: numpy's order K.
pub fn k_order(strides: &[isize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..strides.len()).collect();
    order.sort_by_key(|&a| std::cmp::Reverse(strides[a].unsigned_abs()));
    order
}

/// A new array of `x`'s shape laid out in memory as `x` is, its axes in the
/// order of their strides, as numpy's results of an array (order K) are;
/// what reads it next then follows numpy's order of operations.
pub fn like<T: Sample>(x: &ArrayViewD<'_, T>) -> ArrayD<T> {
    laid(x.shape(), &k_order(x.strides()))
}

/// A new array of `shape` whose axes lie in memory in `order`, slowest
/// first.
pub fn laid<T: Sample>(shape: &[usize], order: &[usize]) -> ArrayD<T> {
    let permuted: Vec<usize> = order.iter().map(|&a| shape[a]).collect();
    let mut inverse = vec![0; order.len()];
    for (at, &a) in order.iter().enumerate() {
        inverse[a] = at;
    }
    let n = permuted.iter().product();
    let mut values: Vec<T> = Vec::with_capacity(n);
    // SAFETY: the vector's allocation holds `n` samples.
    unsafe { super::dense::advise_huge(values.as_ptr().cast(), n * size_of::<T>()) };
    values.resize(n, T::zero());
    let laid = ArrayD::from_shape_vec(IxDyn(&permuted), values).expect("the shape's values");
    laid.permuted_axes(IxDyn(&inverse))
}

/// `f(lane, out)` for each lane along `axis`, into a new array laid out as
/// the input is (`like`); on the engine's pool once the array is large. A lane
/// keeps the input's strides, so numpy's order, which follows memory, is
/// read from them.
pub fn map_lanes<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    f: impl Fn(ArrayView1<'_, T>, ArrayViewMut1<'_, T>) + Sync + Send,
) -> ArrayD<T> {
    let mut out = like(x);
    lanes_into(x, &mut out, axis, f);
    out
}

/// `f(lane, out)` for each lane along `axis` and the lane of `out` beside
/// it; on the engine's pool once the array is large.
pub fn lanes_into<T: Sample, U: Sample>(
    x: &ArrayViewD<'_, T>,
    out: &mut ArrayD<U>,
    axis: usize,
    f: impl Fn(ArrayView1<'_, T>, ArrayViewMut1<'_, U>) + Sync + Send,
) {
    let zip = Zip::from(out.lanes_mut(Axis(axis))).and(x.lanes(Axis(axis)));
    let large = crate::pool::splits(x.len());
    #[cfg(not(target_family = "wasm"))]
    if large {
        crate::pool::install(|| zip.par_for_each(|o, i| f(i, o)));
        return;
    }
    let _ = large;
    zip.for_each(|o, i| f(i, o));
}

/// `f(lane)` on each lane along `axis`, in place; on the engine's pool
/// once the array is large.
pub fn each_lane<T: Sample>(
    x: &mut ArrayViewMutD<'_, T>,
    axis: usize,
    f: impl Fn(ArrayViewMut1<'_, T>) + Sync + Send,
) {
    let large = crate::pool::splits(x.len());
    let zip = Zip::from(x.lanes_mut(Axis(axis)));
    #[cfg(not(target_family = "wasm"))]
    if large {
        crate::pool::install(|| zip.par_for_each(f));
        return;
    }
    let _ = large;
    zip.for_each(f);
}

/// `f(lane)` of each lane along `axis`, as an array without that axis laid
/// out as the other axes are, as numpy keeps them; on the engine's pool
/// once the array is large.
pub fn reduce_lanes<T: Sample>(
    x: &ArrayViewD<'_, T>,
    axis: usize,
    f: impl Fn(ArrayView1<'_, T>) -> T + Sync + Send,
) -> ArrayD<T> {
    let mut out = like(&x.index_axis(Axis(axis), 0));
    let zip = Zip::from(&mut out).and(x.lanes(Axis(axis)));
    let large = crate::pool::splits(x.len());
    #[cfg(not(target_family = "wasm"))]
    if large {
        crate::pool::install(|| zip.par_for_each(|o, i| *o = f(i)));
        return out;
    }
    let _ = large;
    zip.for_each(|o, i| *o = f(i));
    out
}

/// Samples a finite-check reads at a time, with no early exit, so it runs
/// as vector instructions.
const CHECKED: usize = 1 << 16;

/// Whether every sample is finite; the kernels leave other arrays to
/// numpy, whose NaN rules and warnings dascore's results carry.
pub fn all_finite<T: Sample>(array: &ArrayViewD<'_, T>) -> bool {
    let finite = |values: &[T]| values.iter().fold(true, |all, x| all & x.is_finite());
    match array.as_slice_memory_order() {
        Some(values) => {
            let blocks = values.len().div_ceil(CHECKED);
            let each = crate::pool::each(blocks, |b| {
                finite(&values[b * CHECKED..((b + 1) * CHECKED).min(values.len())])
            });
            each.into_iter().all(|x| x)
        }
        None => array.iter().all(|x| x.is_finite()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_keep_their_strides() {
        let dense = Dense::from_values((0..6).map(f64::from).collect(), vec![2, 3]);
        let transposed =
            Dense::viewing(dense.buffer.clone(), 0, vec![3, 2], vec![8, 24], 8).unwrap();
        let x = view::<f64>(&transposed).unwrap();
        assert_eq!(x.strides(), &[1, 3]);
        assert_eq!(x[[2, 1]], 5.0);
        assert!(view::<f32>(&dense).is_none());
        let reversed = Dense::viewing(dense.buffer.clone(), 40, vec![6], vec![-8], 8).unwrap();
        let turned = view::<f64>(&reversed).unwrap();
        assert_eq!(
            turned.iter().copied().collect::<Vec<_>>(),
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
        );
    }

    #[test]
    fn lanes_follow_memory() {
        let dense = Dense::from_values((0..6).map(f64::from).collect(), vec![2, 3]);
        let x = view::<f64>(&dense).unwrap();
        let firsts = reduce_lanes(&x, 1, |lane| lane[0]);
        assert_eq!(firsts.as_slice().unwrap(), &[0.0, 3.0]);
        let contiguous = reduce_lanes(&x, 0, |lane| f64::from(u8::from(lane.as_slice().is_some())));
        assert_eq!(contiguous.as_slice().unwrap(), &[0.0, 0.0, 0.0]);
    }
}
