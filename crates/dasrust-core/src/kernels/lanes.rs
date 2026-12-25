//! Typed views of dense arrays, and work along one axis of them: each lane
//! along the axis worked on the engine's pool once the array is large.

use std::fmt::Debug;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use ndarray::{
    ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, IxDyn, ShapeBuilder, Zip,
};
use num_traits::{Float, Zero};
use realfft::num_complex::Complex;

use super::dense::Dense;

/// A float type the kernels compute in: numpy's float32 and float64.
pub trait Sample:
    Float + arrow_buffer::ArrowNativeType + Plain + Send + Sync + Debug + 'static
{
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
pub fn view<T: Plain>(dense: &Dense) -> Option<ArrayViewD<'_, T>> {
    let item = size_of::<T>() as isize;
    if dense.itemsize() != item as usize || !(dense.ptr() as usize).is_multiple_of(align_of::<T>())
    {
        return None;
    }
    if dense.size() == 0 {
        // no element to place, so no pointer: ndarray's own empty view
        return ArrayViewD::from_shape(IxDyn(dense.shape()), &[]).ok();
    }
    if dense.strides().iter().any(|s| s % item != 0) || !dense.is_distinct() {
        return None;
    }
    // from the lowest address, every stride positive, then the reversed
    // axes turned back
    let mut first = dense.ptr();
    for (&n, &s) in dense.shape().iter().zip(dense.strides()) {
        if s < 0 && n > 0 {
            first = first.wrapping_offset(s * (n as isize - 1));
        }
    }
    // an axis of one element steps nowhere, and is never turned around
    let steps: Vec<usize> = (dense.shape().iter().zip(dense.strides()))
        .map(|(&n, s)| {
            if n > 1 {
                s.unsigned_abs() / item as usize
            } else {
                0
            }
        })
        .collect();
    let shape = IxDyn(dense.shape()).strides(IxDyn(&steps));
    // SAFETY: the elements lie in the buffer, and the layout is one ndarray
    // can address (`Dense::viewing`), aligned and of T's size, any bytes of
    // which are a T (`Plain`), and the buffer is never written.
    let mut out: ArrayViewD<'_, T> = unsafe { ArrayViewD::from_shape_ptr(shape, first.cast()) };
    for (axis, (&n, &s)) in dense.shape().iter().zip(dense.strides()).enumerate() {
        if n > 1 && s < 0 {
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

/// The dense array of values computed in float64 for data of `T`, stored
/// in `T` in the same layout, as dascore casts single data's results back;
/// float64 values kept as they are.
pub fn narrowed<T: Sample>(array: ArrayD<f64>) -> Dense {
    let array: Box<dyn std::any::Any> = Box::new(array);
    match array.downcast::<ArrayD<T>>() {
        Ok(kept) => dense_of(*kept),
        Err(array) => {
            let array = array.downcast::<ArrayD<f64>>().expect("float64 values");
            dense_of(array.mapv(T::narrow))
        }
    }
}

/// The axes slowest-varying first, by the size of their strides, ties in
/// the axes' own order, as C order breaks them: numpy's order K.
pub fn k_order(strides: &[isize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..strides.len()).collect();
    order.sort_by_key(|&a| std::cmp::Reverse(strides[a].unsigned_abs()));
    order
}

/// The dense array an owned array of complex samples makes, in the array's
/// own layout: each sample two floats, as numpy's complex dtypes are.
pub fn complex_dense_of<T: Sample>(array: ArrayD<Complex<T>>) -> Dense {
    let shape = array.shape().to_vec();
    let item = 2 * size_of::<T>() as isize;
    let strides: Vec<isize> = array.strides().iter().map(|s| s * item).collect();
    let (values, offset) = array.into_raw_vec_and_offset();
    let offset = offset.unwrap_or(0) * item as usize;
    let mut values = std::mem::ManuallyDrop::new(values);
    // SAFETY: a `Complex<T>` is two `T`s in order (`repr(C)`), aligned as
    // one, so its allocation holds twice as many `T`s, which now own it.
    let floats: Vec<T> = unsafe {
        Vec::from_raw_parts(
            values.as_mut_ptr().cast::<T>(),
            values.len() * 2,
            values.capacity() * 2,
        )
    };
    let buffer = arrow_buffer::Buffer::from_vec(floats);
    Dense::viewing(buffer, offset, shape, strides, item as usize)
        .expect("an owned array's elements lie in its values")
}

/// A new array of `x`'s shape laid out in memory as `x` is, its axes in the
/// order of their strides, as numpy's results of an array (order K) are;
/// what reads it next then follows numpy's order of operations.
pub fn like<T: Plain>(x: &ArrayViewD<'_, T>) -> ArrayD<T> {
    laid(x.shape(), &k_order(x.strides()))
}

/// A new array of `shape` whose axes lie in memory in `order`, slowest
/// first.
pub fn laid<T: Plain>(shape: &[usize], order: &[usize]) -> ArrayD<T> {
    let permuted: Vec<usize> = order.iter().map(|&a| shape[a]).collect();
    let mut inverse = vec![0; order.len()];
    for (at, &a) in order.iter().enumerate() {
        inverse[a] = at;
    }
    let values = zeros::<T>(permuted.iter().product());
    let laid = ArrayD::from_shape_vec(IxDyn(&permuted), values).expect("the shape's values");
    laid.permuted_axes(IxDyn(&inverse))
}

/// A sample type any bytes of its size are a value of, all-zero bytes its
/// zero: the floats and complex floats the kernels read and make, and the
/// bytes of numpy's booleans.
///
/// # Safety
/// Every bit pattern of the type's size is a valid value, and all-zero
/// bytes are zero.
pub unsafe trait Plain: Copy {}

// SAFETY: every bit pattern is a float (NaN among them), IEEE 754 zero is
// all-zero bits, and a complex is two floats.
unsafe impl Plain for f32 {}
// SAFETY: as above.
unsafe impl Plain for f64 {}
// SAFETY: as above.
unsafe impl<T: Plain> Plain for Complex<T> {}
// SAFETY: every byte is a u8, zero among them (numpy's booleans, read as
// their bytes).
unsafe impl Plain for u8 {}

/// `n` zeros, from memory the system hands over zeroed (fresh pages, which
/// nothing writes until the kernel does), asking for huge pages where it is
/// large, as numpy asks for its arrays'.
fn zeros<T: Plain>(n: usize) -> Vec<T> {
    let layout = std::alloc::Layout::array::<T>(n).expect("a size the system can hold");
    if layout.size() == 0 {
        return vec![];
    }
    // SAFETY: a layout of a nonzero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    // SAFETY: the allocation holds `n` samples, each zero (`Plain`).
    unsafe {
        super::dense::advise_huge(ptr, layout.size());
        Vec::from_raw_parts(ptr.cast::<T>(), n, n)
    }
}

/// Whether `lanes` of `len` samples in all are split across the pool: many
/// samples, and more than one lane, which would only wait for a thread to wake.
fn splits(lanes: usize, len: usize) -> bool {
    lanes > 1 && crate::pool::splits(len)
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
pub fn lanes_into<T: Sync, U: Send>(
    x: &ArrayViewD<'_, T>,
    out: &mut ArrayD<U>,
    axis: usize,
    f: impl Fn(ArrayView1<'_, T>, ArrayViewMut1<'_, U>) + Sync + Send,
) {
    let zip = Zip::from(out.lanes_mut(Axis(axis))).and(x.lanes(Axis(axis)));
    let large = splits(zip.size(), x.len());
    #[cfg(threaded)]
    if large {
        crate::pool::install(|| zip.par_for_each(|o, i| f(i, o)));
        return;
    }
    let _ = large;
    zip.for_each(|o, i| f(i, o));
}

/// Lanes strided in memory a thread gathers at once, at most.
const GATHERED: usize = 64;

/// How many of `lanes` of `n` samples a thread takes at a time: several, so
/// that its buffers serve them all and a line of memory read serves every
/// lane it holds; few enough that every thread has some, and that they hold
/// 4 Mi samples at most, or a line's worth of lanes.
fn share(lanes: usize, n: usize) -> usize {
    let threads = match splits(lanes, lanes * n) {
        true => crate::pool::threads(),
        false => 1,
    };
    shared(lanes, n, threads)
}

fn shared(lanes: usize, n: usize, threads: usize) -> usize {
    let room = ((1 << 22) / n.max(1)).clamp(8, GATHERED);
    lanes.div_ceil(threads).clamp(1, room)
}

/// The samples the threads hold at once, at most, of `lanes` of `n` samples
/// that `slices_into` gathers and the `made` of each it writes back.
pub fn staged(lanes: usize, n: usize, made: usize) -> usize {
    let threads = crate::pool::planned_for(lanes.saturating_mul(n));
    let width = shared(lanes, n, threads);
    // a share of fewer lanes than the others has their buffers too
    let at_once = threads.min(lanes.div_ceil(width)).saturating_mul(width);
    at_once.saturating_mul(n.saturating_add(made))
}

/// The pages of a new array that every task is to write across faulted in, a
/// stretch a thread, or the tasks wait on each other's.
pub(super) fn faulted<T: Copy + Zero + Send>(out: &mut ArrayD<T>) {
    #[cfg(threaded)]
    if crate::pool::splits(out.len()) {
        use rayon::prelude::*;
        let all = out.as_slice_memory_order_mut().expect("a new array");
        let part = all.len().div_ceil(crate::pool::threads()).max(1);
        crate::pool::install(|| all.par_chunks_mut(part).for_each(|c| c.fill(T::zero())));
    }
    #[cfg(not(threaded))]
    let _ = out;
}

/// `f(buffers, lane, out)` for each lane of `x` along `axis` and the lane of
/// `out` beside it, both as slices, each task's buffers made once by `init`;
/// on the engine's pool once the array is large. Lanes strided in memory (an
/// axis not innermost) are gathered a few at a time (`share`) into contiguous
/// ones, a sample of each in turn, so a row of memory is read once for them
/// all, and so are the results written back.
pub(super) fn slices_into<T: Copy + Zero + Sync, U: Copy + Zero + Send, B>(
    x: &ArrayViewD<'_, T>,
    out: &mut ArrayD<U>,
    axis: usize,
    init: impl Fn() -> B + Sync + Send,
    f: impl Fn(&mut B, &[T], &mut [U]) + Sync + Send,
) {
    let (n, made) = (x.shape()[axis], out.shape()[axis]);
    let ins: Vec<ArrayView1<'_, T>> = x.lanes(Axis(axis)).into_iter().collect();
    let width = share(ins.len(), n);
    let gathers = ins.first().is_some_and(|l| l.as_slice().is_none());
    let scatters = made > 1 && out.strides()[axis] != 1;
    if scatters {
        faulted(out);
    }
    let mut outs: Vec<ArrayViewMut1<'_, U>> = out.lanes_mut(Axis(axis)).into_iter().collect();
    let staged = || {
        let input = vec![T::zero(); if gathers { width * n } else { 0 }];
        let output = vec![U::zero(); if scatters { width * made } else { 0 }];
        (init(), input, output)
    };
    let block = |(buffers, input, output): &mut (B, Vec<T>, Vec<U>),
                 (outs, ins): (&mut [ArrayViewMut1<'_, U>], &[ArrayView1<'_, T>])| {
        if gathers {
            let step = ins[0].strides()[0];
            let firsts: Vec<*const T> = ins.iter().map(|l| l.as_ptr()).collect();
            for k in 0..n {
                for (g, first) in firsts.iter().enumerate() {
                    // SAFETY: sample k of lane g, inside the array it views.
                    input[g * n + k] = unsafe { *first.offset(k as isize * step) };
                }
            }
        }
        for (g, (o, i)) in outs.iter_mut().zip(ins).enumerate() {
            let lane = match gathers {
                true => &input[g * n..(g + 1) * n],
                false => i.as_slice().expect("a contiguous lane"),
            };
            match scatters {
                true => f(buffers, lane, &mut output[g * made..(g + 1) * made]),
                false => f(buffers, lane, o.as_slice_mut().expect("a contiguous lane")),
            }
        }
        if scatters {
            let step = outs[0].strides()[0];
            let firsts: Vec<*mut U> = outs.iter_mut().map(|l| l.as_mut_ptr()).collect();
            for k in 0..made {
                for (g, first) in firsts.iter().enumerate() {
                    // SAFETY: sample k of lane g, inside the array it views,
                    // which no other lane holds.
                    unsafe { *first.offset(k as isize * step) = output[g * made + k] };
                }
            }
        }
    };
    #[cfg(threaded)]
    if splits(ins.len(), x.len()) {
        use rayon::prelude::*;
        crate::pool::install(|| {
            (outs.par_chunks_mut(width).zip(ins.par_chunks(width))).for_each_init(staged, block)
        });
        return;
    }
    let mut buffers = staged();
    for chunk in outs.chunks_mut(width).zip(ins.chunks(width)) {
        block(&mut buffers, chunk);
    }
}

/// `f(lane)` on each lane along `axis`, in place; on the engine's pool
/// once the array is large.
pub fn each_lane<T: Sample>(
    x: &mut ArrayViewMutD<'_, T>,
    axis: usize,
    f: impl Fn(ArrayViewMut1<'_, T>) + Sync + Send,
) {
    let len = x.len();
    let zip = Zip::from(x.lanes_mut(Axis(axis)));
    let large = splits(zip.size(), len);
    #[cfg(threaded)]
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
    let large = splits(zip.size(), x.len());
    #[cfg(threaded)]
    if large {
        crate::pool::install(|| zip.par_for_each(|o, i| *o = f(i)));
        return out;
    }
    let _ = large;
    zip.for_each(|o, i| *o = f(i));
    out
}

/// `f(first, block)` for each block of `width` of `lanes` (the last maybe
/// fewer), `first` the index of the block's first lane, on the engine's
/// pool once the `len` samples they hold are many, in narrower blocks where
/// threads would have none; false where any gave false, the blocks after it
/// then skipped.
pub fn in_blocks<L: Send>(
    lanes: &mut [L],
    width: usize,
    len: usize,
    f: impl Fn(usize, &mut [L]) -> bool + Sync + Send,
) -> bool {
    let declined = AtomicBool::new(false);
    let each = |first: usize, block: &mut [L]| {
        if !declined.load(Relaxed) && !f(first, block) {
            declined.store(true, Relaxed);
        }
    };
    #[cfg(threaded)]
    if splits(lanes.len(), len) {
        use rayon::prelude::*;
        let width = width.min(self::width(lanes.len().div_ceil(crate::pool::threads())));
        let each = |(k, block): (usize, &mut [L])| each(k * width, block);
        crate::pool::install(|| lanes.par_chunks_mut(width).enumerate().for_each(each));
        return !declined.into_inner();
    }
    let _ = len;
    for (k, block) in lanes.chunks_mut(width).enumerate() {
        each(k * width, block);
    }
    !declined.into_inner()
}

/// The lanes a block of `lanes` is run over side by side: as many, or up to
/// the next power of two, so that a lane alone has a buffer of its own
/// length.
pub fn width(lanes: usize) -> usize {
    lanes.next_power_of_two()
}

/// Whether both parts of a complex sample are finite.
pub fn finite<T: Sample>(c: &Complex<T>) -> bool {
    c.re.is_finite() && c.im.is_finite()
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
        None => strided_all(array, |x| x.is_finite()),
    }
}

/// Whether `holds` holds for every sample of an array not contiguous in
/// memory, a lane at a time along its longest axis, as a walk of the whole
/// array index by index is slow; on the pool once the array is large.
fn strided_all<T: Sample>(array: &ArrayViewD<'_, T>, holds: impl Fn(T) -> bool + Sync) -> bool {
    let Some(axis) = (0..array.ndim()).max_by_key(|&a| array.shape()[a]) else {
        return array.iter().all(|&x| holds(x));
    };
    let lane =
        |all: bool, lane: ArrayView1<'_, T>| all & lane.iter().fold(true, |all, &x| all & holds(x));
    let zip = Zip::from(array.lanes(Axis(axis)));
    #[cfg(threaded)]
    if crate::pool::splits(array.len()) {
        return crate::pool::install(|| zip.par_fold(|| true, lane, |a, b| a & b));
    }
    zip.fold(true, lane)
}

/// Whether every sample's magnitude is below `limit` (a NaN is not), read
/// as `all_finite` reads them; apart from it, which every kernel's check
/// runs, so its loop stays as it measured.
pub fn all_below<T: Sample>(array: &ArrayViewD<'_, T>, limit: T) -> bool {
    let below = |values: &[T]| values.iter().fold(true, |all, x| all & (x.abs() < limit));
    match array.as_slice_memory_order() {
        Some(values) => {
            let blocks = values.len().div_ceil(CHECKED);
            let each = crate::pool::each(blocks, |b| {
                below(&values[b * CHECKED..((b + 1) * CHECKED).min(values.len())])
            });
            each.into_iter().all(|x| x)
        }
        None => strided_all(array, |x| x.abs() < limit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_buffer::Buffer;

    #[test]
    fn an_empty_array_is_viewed_with_no_pointer() {
        // empty, its second axis moving 2 * (isize::MAX / 2) bytes, which
        // ndarray could not offset a pointer by from a one-byte buffer
        let buffer = Buffer::from_vec(vec![0u8]);
        let dense = Dense::viewing(buffer, 0, vec![0, 3], vec![1, isize::MAX / 2], 1).unwrap();
        let out = view::<u8>(&dense).unwrap();
        assert_eq!((out.shape(), out.len()), (&[0, 3][..], 0));
    }

    #[test]
    fn blocks_are_told_their_first_lane() {
        let mut lanes: Vec<usize> = (0..10).collect();
        let seen = std::sync::Mutex::new(vec![]);
        let all = in_blocks(&mut lanes, 4, 10, |first, block| {
            seen.lock().unwrap().push((first, block.to_vec()));
            true
        });
        let mut seen = seen.into_inner().unwrap();
        seen.sort();
        let blocks = [
            (0, vec![0, 1, 2, 3]),
            (4, vec![4, 5, 6, 7]),
            (8, vec![8, 9]),
        ];
        assert!(all && seen == blocks);
        assert!(!in_blocks(&mut lanes, 4, 10, |first, _| first != 4));
    }

    #[test]
    fn one_lane_stays_on_the_calling_thread() {
        let caller = std::thread::current().id();
        let here = || assert_eq!(std::thread::current().id(), caller);
        // one lane, contiguous and strided in memory
        for (n, step) in [(1 << 17, 1), (1 << 17, 2)] {
            let all = ArrayD::<f64>::ones(IxDyn(&[1, n * step]));
            let mut x = all.view();
            x.slice_axis_inplace(Axis(1), ndarray::Slice::from(..).step_by(step as isize));
            let mut out = map_lanes(&x, 1, |i, mut o| {
                here();
                o.assign(&i);
            });
            slices_into(&x, &mut out, 1, || (), |_, _, _| here());
            each_lane(&mut out.view_mut(), 1, |_| here());
            let sums = reduce_lanes(&x, 1, |i| {
                here();
                i.sum()
            });
            assert_eq!(sums[[0]], n as f64);
        }
        // an array of no dimensions is one lane of one sample
        each_lane(&mut ArrayD::<f64>::ones(IxDyn(&[])).view_mut(), 0, |_| {
            here()
        });
        in_blocks(&mut [()], 8, 1 << 17, |_, _| {
            here();
            true
        });
    }

    #[test]
    fn views_keep_their_strides() {
        let dense = Dense::from_values((0..6).map(f64::from).collect(), vec![2, 3]);
        let transposed =
            Dense::viewing(dense.buffer().clone(), 0, vec![3, 2], vec![8, 24], 8).unwrap();
        let x = view::<f64>(&transposed).unwrap();
        assert_eq!(x.strides(), &[1, 3]);
        assert_eq!(x[[2, 1]], 5.0);
        assert!(view::<f32>(&dense).is_none());
        let reversed = Dense::viewing(dense.buffer().clone(), 40, vec![6], vec![-8], 8).unwrap();
        let turned = view::<f64>(&reversed).unwrap();
        assert_eq!(
            turned.iter().copied().collect::<Vec<_>>(),
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
        );
    }

    #[test]
    fn strided_arrays_are_checked_whole() {
        let values: Vec<f64> = (0..24).map(f64::from).collect();
        let x = ndarray::Array::from_shape_vec(IxDyn(&[4, 6]), values).unwrap();
        // every other column, a column (rows of one), and every other row
        // reversed: none contiguous in memory
        let views = [
            x.slice(ndarray::s![.., ..;2]).into_dyn(),
            x.slice(ndarray::s![.., 1..2]).into_dyn(),
            x.slice(ndarray::s![..;-2, ..]).into_dyn(),
        ];
        for view in &views {
            assert!(view.as_slice_memory_order().is_none());
            assert!(all_finite(view));
        }
        for at in [[0, 0], [3, 4], [2, 2]] {
            let mut y = x.clone();
            y[IxDyn(&at)] = f64::NAN;
            assert!(
                !all_finite(&y.slice(ndarray::s![.., ..;2]).into_dyn()),
                "{at:?}"
            );
        }
        for view in &views {
            let most = view.iter().fold(0.0, |m: f64, &x| m.max(x));
            assert!(all_below(view, most + 1.0) && !all_below(view, most));
        }
        let mut y = x.clone();
        y[IxDyn(&[3, 1])] = f64::INFINITY;
        assert!(!all_finite(&y.slice(ndarray::s![.., 1..2]).into_dyn()));
        assert!(!all_finite(&y.slice(ndarray::s![..;-2, ..]).into_dyn()));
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

    #[test]
    fn writes_through_a_view_reach_its_bytes() {
        let mut buffer = arrow_buffer::MutableBuffer::from_len_zeroed(6 * 8);
        let mut x = view_mut::<f64>(buffer.as_slice_mut(), &[2, 3]).unwrap();
        x[[1, 2]] = 2.5;
        assert_eq!(buffer.as_slice()[40..], 2.5f64.to_ne_bytes());
        // a byte in, the floats are misaligned
        assert!(view_mut::<f64>(&mut buffer.as_slice_mut()[1..41], &[5]).is_none());
    }
}
