//! A chain's leading steps run in jobs along an axis none of them works
//! along: each job fills its slab of the recipe and runs the steps on it,
//! on the engine's pool, so the run holds a few jobs' inputs and outputs
//! rather than the whole array, and one job reads while another computes.

use std::cmp::Ordering;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use arrow_buffer::MutableBuffer;

use ndarray::{ArrayViewD, ArrayViewMutD, Axis, IxDyn, ShapeBuilder};

use super::fill::{Dest, Prepared, Readers, prepare};
use super::output;
use super::recipe::Recipe;
use crate::error::Error;
use crate::kernels::chain;
use crate::kernels::dense::{Dense, advise_huge};
use crate::kernels::lanes::{Sample, view};
use crate::kernels::ops::{Float, Step};
use crate::kernels::samples;
use crate::kernels::spectral::Spectral;
use crate::pool;

/// The bytes of input a job fills, about (a thousandth under Miri, so its
/// tests cut arrays it can run).
const JOB_BYTES: usize = if cfg!(miri) { 1 << 12 } else { 1 << 22 };
/// The fewest bytes of input worth a job of their own.
const LEAST_JOB_BYTES: usize = if cfg!(miri) { 1 << 10 } else { 1 << 20 };

/// The axis the most leading steps of a chain leave whole (the first of
/// equals), and how many steps those are; None where the first step works
/// along every axis.
pub fn free_axis(steps: &[Step], ndim: usize) -> Option<(usize, usize)> {
    (0..ndim)
        .map(|axis| (axis, leaving(steps, axis).count()))
        .filter(|&(_, n)| n > 0)
        .max_by_key(|&(axis, n)| (n, std::cmp::Reverse(axis)))
}

/// Where `axis` lies after each leading step that leaves it whole.
fn leaving(steps: &[Step], axis: usize) -> impl Iterator<Item = usize> {
    steps.iter().scan(axis, |at, step| {
        *at = moved(step, *at)?;
        Some(*at)
    })
}

/// Where `axis` lies after `step`; None where the step works along it.
fn moved(step: &Step, axis: usize) -> Option<usize> {
    match step {
        // a floor of the whole array's largest smoothing
        Step::Spectral {
            op: Spectral::Whiten(whitening),
            ..
        } if whitening.water.is_some() => None,
        Step::Along { axis: along, .. }
        | Step::Blend { axis: along, .. }
        | Step::Windows { axis: along, .. }
        | Step::Filter { axis: along, .. }
        | Step::Spectral { axis: along, .. }
        | Step::Integral { axis: along, .. }
        | Step::Decimate { axis: along, .. }
        | Step::Staggered { axis: along, .. }
        | Step::Energy { axis: along, .. }
        | Step::Stalta { axis: along, .. }
        | Step::Kurtosis { axis: along, .. } => (*along != axis).then_some(axis),
        Step::Interpolate(linear) => (linear.axis != axis).then_some(axis),
        // the windows a new last axis
        Step::Stft(stft) => (stft.axis != axis).then_some(axis),
        // the bins and the windows the last two
        Step::Istft(istft) => (axis < istft.axis).then_some(axis),
        Step::Pad { widths, .. } => (widths[axis] == (0, 0)).then_some(axis),
        Step::Map(_) | Step::Arith(_) => Some(axis),
        // a gain that varies along the axis is of the whole array
        Step::Gain(gains) => gains.broadcast_along(axis).then_some(axis),
        Step::Median(median) => (median.size[axis] == 1).then_some(axis),
        Step::Correlate(passes) => passes.iter().all(|p| p.axis != axis).then_some(axis),
        Step::Hampel(hampel) => hampel.leaves(axis).then_some(axis),
        Step::Notch(filters) => filters.iter().all(|f| f.axis != axis).then_some(axis),
        // its condition is of the whole array; the sources are other traces
        Step::Where(_) | Step::Lags(_) | Step::Slope(_) => None,
        Step::Stack(s) if axis == s.stack || axis == s.transform => None,
        Step::Stack(s) => Some(if s.squeeze && axis > s.stack {
            axis - 1
        } else {
            axis
        }),
        Step::Describe(d) => match d.axis.cmp(&axis) {
            Ordering::Equal => None,
            Ordering::Less => Some(axis - 1),
            Ordering::Greater => Some(axis),
        },
        Step::Reduce { axes, .. } => {
            axes.iter()
                .try_fold(axis, |at, &(a, keep)| match a.cmp(&at) {
                    Ordering::Equal => None,
                    Ordering::Less if !keep => Some(at - 1),
                    _ => Some(at),
                })
        }
    }
}

/// The spans of `axis` the jobs take, None where the array is too small to
/// cut. Each span is two samples long at least, so a step's order of
/// operations, which numpy reads from the axes longer than one, is the
/// whole array's.
fn spans(shape: &[usize], item: usize, axis: usize) -> Option<Vec<(usize, usize)>> {
    let bytes = shape.iter().product::<usize>() * item;
    let n = shape[axis];
    let jobs = (bytes.div_ceil(JOB_BYTES).max(pool::threads()))
        .min(bytes / LEAST_JOB_BYTES)
        .min(n / 2);
    (jobs > 1).then(|| {
        (0..jobs)
            .map(|j| (j * n / jobs, (j + 1) * n / jobs))
            .collect()
    })
}

/// Whether every step lays its result out in C order, as the jobs' output
/// lies: a filter along any axis but the innermost (a decimation's
/// included) and a resampling lay their own out as scipy's (the axis
/// innermost), and an interpolation along any axis but the first as
/// scipy's (the axis slowest), which what reads them next follows in its
/// order of operations; the whole array then, as eager runs it.
fn c_ordered(steps: &[Step], shape: &[usize]) -> bool {
    let mut shape = shape.to_vec();
    steps.iter().all(|step| {
        let innermost = match step {
            Step::Filter { axis, .. } => Some(*axis),
            Step::Decimate {
                axis,
                sections: Some(_),
                ..
            } => Some(*axis),
            Step::Spectral {
                axis,
                op: Spectral::Resample { then: None, .. },
            } => Some(*axis),
            _ => None,
        };
        let slowest = match step {
            Step::Interpolate(linear) => Some(linear.axis),
            Step::Spectral {
                op: Spectral::Resample { then: Some(l), .. },
                ..
            } => Some(l.axis),
            _ => None,
        };
        // a filter run forward and back lies reversed along its axis; a
        // short-time transform's windows lie before their bins
        let reversed = matches!(step, Step::Notch(_) | Step::Stft(_));
        let across = innermost.is_some_and(|axis| axis + 1 != shape.len())
            || slowest.is_some_and(|axis| axis != 0)
            || reversed;
        shape = step.shape(&shape);
        !across
    })
}

/// The output, written by the jobs at once, each in its own place.
struct Out(*mut u8);

// SAFETY: each job writes only its own span's samples, which no other job
// writes or reads.
unsafe impl Sync for Out {}

impl Out {
    /// The address `offset` bytes in.
    ///
    /// # Safety
    /// `offset` is inside the output.
    unsafe fn at(&self, offset: usize) -> *mut u8 {
        // SAFETY: the caller's contract.
        unsafe { self.0.add(offset) }
    }
}

/// `steps`, which leave `axis` whole, run on the array `recipe` describes
/// (`prepared`) in jobs along `axis`, each job's slab filled by the engine
/// alone. None where the array is too small to cut, a member is the
/// host's to read, or the engine declines a step on a slab: the caller
/// then fills the whole array and runs the chain on it.
///
/// The leading steps along an axis run in place on the slab; where they
/// are all the steps and the slab is a stretch of the output (cut along
/// the first axis), it is filled where it lands, so nothing is copied.
pub fn run(
    recipe: &Recipe,
    prepared: &Prepared,
    readers: &dyn Readers,
    steps: &[Step],
    axis: usize,
    float: Float,
) -> Result<Option<Dense>, Error> {
    let item = recipe.dtype().dtype.itemsize();
    assert_eq!(float.itemsize(), item, "the recipe's float");
    let moved: Vec<usize> = leaving(steps, axis).collect();
    assert!(
        moved.len() == steps.len(),
        "steps that leave the axis whole"
    );
    let made = steps.iter().fold(float, |f, step| step.float_out(f));
    let padding = matches!(steps.last(), Some(Step::Pad { .. }));
    assert!(!(padding && made.is_complex()), "a pad of real values only");
    let shape: Vec<usize> = recipe.shape().iter().map(|&n| n as usize).collect();
    let Some(spans) = spans(&shape, item, axis).filter(|_| prepared.fills_alone(readers)) else {
        return Ok(None);
    };
    if !c_ordered(steps, &shape) {
        return Ok(None);
    }
    let at = *moved.last().expect("steps that leave the axis whole");
    let out_shape = steps.iter().fold(shape.clone(), |s, step| step.shape(&s));
    let outer: usize = out_shape[..at].iter().product();
    let inner = out_shape[at + 1..].iter().product::<usize>() * made.itemsize();
    let len = outer * shape[axis] * inner;
    let along = steps.iter().take_while(|s| chain::in_place_step(s)).count();
    let (leading, rest) = steps.split_at(along);
    // a pad last lands each job's values where they lie in the padded
    // output, so they are copied once, as without it
    let (rest, pad) = match rest.split_last() {
        Some((Step::Pad { widths, value }, before)) => (before, Some((widths, *value))),
        _ => (rest, None),
    };
    let mut out = MutableBuffer::try_with_capacity(len).map_err(|_| output::unallocated(len))?;
    // SAFETY: the buffer's allocation holds `len` bytes.
    unsafe { advise_huge(out.as_ptr(), len) };
    let place = Out(out.as_mut_ptr());
    let landing = rest.is_empty() && axis == 0 && pad.is_none();
    let declined = AtomicBool::new(false);
    let job = |&(start, stop): &(usize, usize)| -> Result<bool, Error> {
        if declined.load(Relaxed) {
            return Ok(true);
        }
        let mut window: Vec<(i64, i64)> = shape[..axis].iter().map(|&n| (0, n as i64)).collect();
        window.push((start as i64, stop as i64));
        let slab = prepare(&recipe.slice(&window))?;
        let mut lengths = shape.clone();
        lengths[axis] = stop - start;
        let bytes = lengths.iter().product::<usize>() * item;
        if landing {
            // SAFETY: the slab's rows of the output, written by this job
            // alone; read back only once the fill wrote them.
            let to = unsafe { place.at(start * inner) };
            let dest = unsafe { Dest::new(to, bytes) };
            if !slab.run_alone(&dest, readers)? {
                return Ok(false);
            }
            let values = unsafe { std::slice::from_raw_parts_mut(to, bytes) };
            return Ok(chain::in_place(leading, values, &lengths, float));
        }
        let mut held =
            MutableBuffer::try_with_capacity(bytes).map_err(|_| output::unallocated(bytes))?;
        // SAFETY: the buffer holds `bytes` bytes, aligned, written only by
        // the fill until it returns.
        let dest = unsafe { Dest::new(held.as_mut_ptr(), bytes) };
        if !slab.run_alone(&dest, readers)? {
            return Ok(false);
        }
        // SAFETY: the fill wrote every byte.
        unsafe { held.set_len(bytes) };
        if !chain::in_place(leading, held.as_slice_mut(), &lengths, float) {
            return Ok(false);
        }
        let input = Dense::contiguous(held.into(), lengths, item);
        let (done, made) = chain::run(rest, input, float);
        if done != rest.len() {
            return Ok(false);
        }
        if let Some((widths, value)) = pad {
            // SAFETY: the span's samples of the output, written by this job alone.
            unsafe { padded(&place, &out_shape, at, start, &made, widths, value) };
            return Ok(true);
        }
        let Some(values) = made.bytes() else {
            return Ok(false);
        };
        let length = (stop - start) * inner;
        for o in 0..outer {
            // SAFETY: the span's samples of row `o` before the axis, inside
            // the output and written by this job alone.
            unsafe {
                let to = place.at((o * shape[axis] + start) * inner);
                std::ptr::copy_nonoverlapping(values[o * length..].as_ptr(), to, length);
            }
        }
        Ok(true)
    };
    // jobs enough to keep every thread busy keep their kernels to theirs
    let alone = spans.len() >= pool::threads();
    let done = pool::each(spans.len(), |j| {
        let ran = match alone {
            true => pool::alone(|| job(&spans[j])),
            false => job(&spans[j]),
        };
        if !matches!(ran, Ok(true)) {
            declined.store(true, Relaxed);
        }
        ran
    });
    done.into_iter().collect::<Result<Vec<bool>, Error>>()?;
    if declined.into_inner() {
        return Ok(None);
    }
    crate::kernels::count::JOBS.add(spans.len());
    // SAFETY: the spans cover the axis, so the jobs wrote all `len` bytes.
    unsafe { out.set_len(len) };
    Ok(Some(Dense::contiguous(
        out.into(),
        out_shape,
        made.itemsize(),
    )))
}

/// A job's `values` padded into its span from `start` along `at` of the
/// C-ordered output of `out_shape`: the other axes from their pad's width
/// before, the margins the pad's value.
///
/// # Safety
/// The span lies inside the output, and no other job writes or reads it.
unsafe fn padded(
    place: &Out,
    out_shape: &[usize],
    at: usize,
    start: usize,
    values: &Dense,
    widths: &[(usize, usize)],
    value: f64,
) {
    unsafe fn typed<T: Sample>(
        place: &Out,
        out_shape: &[usize],
        at: usize,
        start: usize,
        x: ArrayViewD<'_, T>,
        widths: &[(usize, usize)],
        value: f64,
    ) {
        let mut strides = vec![1; out_shape.len()];
        for a in (0..out_shape.len().saturating_sub(1)).rev() {
            strides[a] = strides[a + 1] * out_shape[a + 1];
        }
        let mut span = out_shape.to_vec();
        span[at] = x.len_of(Axis(at));
        if span.contains(&0) {
            // no sample to write, and no pointer to make
            return;
        }
        // SAFETY: the caller's contract; the span's samples, every stride
        // the output's own.
        let out = unsafe {
            let first = place.at(start * strides[at] * size_of::<T>()).cast::<T>();
            ArrayViewMutD::from_shape_ptr(IxDyn(&span).strides(IxDyn(&strides)), first)
        };
        samples::padded_into(&x, widths, value, false, out);
    }
    // SAFETY: the caller's contract.
    unsafe {
        if let Some(x) = view::<f32>(values) {
            typed(place, out_shape, at, start, x, widths, value);
        } else if let Some(x) = view::<f64>(values) {
            typed(place, out_shape, at, start, x, widths, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::interpolate::{Knots, Linear};
    use crate::kernels::ops::{Along, Reduction};
    use crate::kernels::pointwise::Map;
    use crate::kernels::stack::PhaseStack;
    use crate::lazy::fill::NoReaders;
    use crate::lazy::source::{Memory, Source};
    use arrow_buffer::Buffer;

    fn along(axis: usize) -> Step {
        Step::Along {
            axis,
            op: Along::Demean,
        }
    }

    #[test]
    fn the_free_axis_follows_reductions() {
        let mean = |axes: Vec<(usize, bool)>| Step::Reduce {
            op: Reduction::Mean,
            axes,
        };
        // along time, then time dropped: distance stays axis 0
        assert_eq!(
            free_axis(&[along(1), mean(vec![(1, false)])], 2),
            Some((0, 2))
        );
        // distance dropped: time moves to axis 0, which the next step works along
        let steps = [mean(vec![(0, false)]), along(0), along(1)];
        assert_eq!(free_axis(&steps, 2), Some((1, 1)));
        assert_eq!(free_axis(&[along(0), along(1)], 2), Some((1, 1)));
        assert_eq!(free_axis(&[mean(vec![(0, false), (0, false)])], 2), None);
        // kept at length one, an axis stays where it was
        assert_eq!(leaving(&[mean(vec![(0, true)])], 1).last(), Some(1));
        // a stack squeezed: the axes past it move down one, those before stay
        let stack = Step::Stack(PhaseStack {
            transform: 2,
            stack: 1,
            power: 2.0,
            squeeze: true,
        });
        assert_eq!(moved(&stack, 0), Some(0));
        assert_eq!(moved(&stack, 3), Some(2));
        assert_eq!(moved(&stack, 1), None);
    }

    #[test]
    fn steps_laid_out_as_scipy_lays_them_run_whole() {
        // a resampling lays the axis innermost, an interpolation slowest
        let linear = |axis| Linear::new(axis, Knots::Float(&[0.0, 1.0, 2.0]), &[0.5]).unwrap();
        let resample = |axis, then| Step::Spectral {
            axis,
            op: Spectral::Resample { num: 3, then },
        };
        assert!(c_ordered(&[resample(1, None)], &[4, 3]));
        assert!(!c_ordered(&[resample(0, None)], &[3, 4]));
        assert!(c_ordered(&[Step::Interpolate(linear(0))], &[3, 4]));
        assert!(!c_ordered(&[Step::Interpolate(linear(1))], &[4, 3]));
        assert!(!c_ordered(&[resample(1, Some(linear(1)))], &[4, 3]));
    }

    #[test]
    fn spans_are_two_samples_long_at_least() {
        assert_eq!(spans(&[2, 1 << 20], 4, 0), None);
        let cut = spans(&[64, 1 << 18], 4, 0).expect("a cut");
        assert!(cut.len() > 1 && cut.iter().all(|(a, z)| z - a >= 2));
        assert_eq!(cut.first().map(|s| s.0), Some(0));
        assert_eq!(cut.last().map(|s| s.1), Some(64));
        assert!(cut.windows(2).all(|w| w[0].1 == w[1].0));
        // too small to be worth a job each
        assert_eq!(spans(&[64, LEAST_JOB_BYTES / 1024], 4, 0), None);
    }

    /// A C-ordered array in memory of `shape` and `dtype` (`<f4`, `<f8`),
    /// as a recipe reading it whole and as the dense array it holds.
    fn held(shape: &[usize], dtype: &str) -> (Recipe, Dense) {
        let (dtype, _) = crate::values::DType::parse(dtype).unwrap();
        let item = dtype.itemsize();
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * item);
        for i in 0..n {
            // values of both signs, cheap enough for Miri
            let x = ((i * 7_919) % 2_001) as f64 - 1_000.0;
            match item {
                4 => bytes.extend_from_slice(&(x as f32).to_ne_bytes()),
                _ => bytes.extend_from_slice(&x.to_ne_bytes()),
            }
        }
        // an aligned copy: a Vec of bytes may lie at any address under Miri
        let dense = Dense::contiguous(Buffer::from_slice_ref(&bytes), shape.to_vec(), item);
        let strides = crate::kernels::dense::c_strides(shape, item);
        let dtype = crate::values::CoordDType::native(dtype);
        let memory = Memory::new(
            std::sync::Arc::new(bytes),
            0,
            shape.to_vec(),
            strides,
            dtype,
            "".into(),
        )
        .unwrap();
        let extent: Vec<i64> = shape.iter().map(|&k| k as i64).collect();
        let starts = vec![0; shape.len()];
        let recipe = Recipe::of_source(Source::Memory(memory), extent.clone(), starts, extent);
        (recipe, dense)
    }

    #[test]
    fn jobs_give_what_the_whole_array_gives() {
        // slabs filled where they land (cut along the first axis, every step
        // in place), held and copied out, and padded into place; past a
        // job's bytes, so cut however many threads the pool has
        let rows = JOB_BYTES / 32 + 1;
        let (recipe, whole) = held(&[rows, 4], "<f8");
        let prepared = prepare(&recipe).unwrap();
        let pad = Step::Pad {
            widths: vec![(1, 2), (0, 0)],
            value: 0.5,
        };
        let cases = [
            (vec![Step::Map(Map::Abs)], 0),
            (vec![along(0)], 1),
            (vec![along(0), pad], 1),
        ];
        for (steps, axis) in cases {
            let got = run(&recipe, &prepared, &NoReaders, &steps, axis, Float::F64)
                .unwrap()
                .expect("cut into jobs");
            let (done, want) = chain::run(&steps, whole.clone(), Float::F64);
            assert_eq!(done, steps.len());
            assert_eq!(got.shape(), want.shape());
            assert_eq!(got.bytes(), want.bytes(), "{steps:?}");
        }
    }

    #[test]
    fn jobs_a_step_declines_on_are_the_callers() {
        // a sample not finite: the step declines on its slab, in place or
        // after the leading steps, wherever the slab lands
        let rows = JOB_BYTES / 32 + 1;
        let (mut recipe, _) = held(&[rows, 4], "<f8");
        let nan = Recipe::of_source(
            Source::Constant(crate::lazy::source::Constant {
                value: crate::values::Num::PyFloat(f64::NAN),
                dtype: crate::values::CoordDType::native(
                    crate::values::DType::parse("<f8").unwrap().0,
                ),
            }),
            vec![1, 4],
            vec![0, 0],
            vec![1, 4],
        );
        recipe = crate::lazy::join::concat(&[&recipe, &nan], 0, None).unwrap();
        let prepared = prepare(&recipe).unwrap();
        let mean = Step::Reduce {
            op: Reduction::Mean,
            axes: vec![(1, true)],
        };
        for (steps, axis) in [
            (vec![along(1)], 0),
            (vec![Step::Map(Map::Abs), along(1)], 0),
            (vec![Step::Map(Map::Abs), mean], 0),
        ] {
            let ran = run(&recipe, &prepared, &NoReaders, &steps, axis, Float::F64).unwrap();
            assert!(ran.is_none(), "{steps:?}");
        }
    }

    #[test]
    #[should_panic(expected = "the recipe's float")]
    fn a_float_of_another_size_than_the_recipes_is_refused() {
        // float64 samples run as float32 would lay each slab past its span
        let (recipe, _) = held(&[4, 4], "<f8");
        let prepared = prepare(&recipe).unwrap();
        let steps = [Step::Map(Map::Abs)];
        let _ = run(&recipe, &prepared, &NoReaders, &steps, 0, Float::F32);
    }

    #[test]
    #[should_panic(expected = "steps that leave the axis whole")]
    fn a_step_along_the_axis_is_refused() {
        // a sum along the axis leaves each job one row, of which the output
        // would take a span's
        let (recipe, _) = held(&[4, 4], "<f4");
        let prepared = prepare(&recipe).unwrap();
        let sum = Step::Reduce {
            op: Reduction::Sum,
            axes: vec![(0, true)],
        };
        let steps = [Step::Map(Map::Abs), sum];
        let _ = run(&recipe, &prepared, &NoReaders, &steps, 0, Float::F32);
    }

    #[test]
    #[should_panic(expected = "a pad of real values")]
    fn a_pad_of_complex_values_is_refused() {
        // complex64 samples padded as float64 would take another pad value
        let (recipe, _) = held(&[4, 4], "<f4");
        let prepared = prepare(&recipe).unwrap();
        let hilbert = Step::Spectral {
            axis: 0,
            op: Spectral::Hilbert,
        };
        let pad = Step::Pad {
            widths: vec![(1, 2), (0, 0)],
            value: 0.5,
        };
        let steps = [hilbert, pad];
        let _ = run(&recipe, &prepared, &NoReaders, &steps, 1, Float::F32);
    }
}
