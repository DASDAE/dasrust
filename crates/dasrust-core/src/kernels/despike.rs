//! Outliers replaced by their neighbourhood's median (`Patch.hampel_filter`):
//! the median of each sample's neighbourhood, the median of the absolute
//! deviations from it (a zero read as the float's epsilon), and each sample
//! whose deviation over that is past the threshold replaced by its median,
//! each operation numpy's in the data's float, so the results are dascore's
//! bit for bit but for the sign of a zero.

use ndarray::{ArrayD, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, Zip};

use super::lanes::{Sample, all_finite, laid};
use super::rank::Median;

/// How each sample's neighbourhood median is taken.
#[derive(Clone, Debug, PartialEq)]
pub enum Medians {
    /// The whole neighbourhood at once, as scipy's rank filter.
    Whole(Median),
    /// The median along each axis of these sizes in turn (an axis of 1 left
    /// as it is), each window odd, centred, and mirrored at the ends.
    Separable(Vec<usize>),
}

/// `hampel_filter`'s despiking.
#[derive(Clone, Debug, PartialEq)]
pub struct Hampel {
    pub medians: Medians,
    pub threshold: f64,
    /// Whether the threshold is a float64 scalar, which numpy compares in
    /// float64; a Python number is compared in the data's float.
    pub wide: bool,
}

impl Hampel {
    /// Whether the engine takes data of `shape`.
    pub fn fits(&self, shape: &[usize]) -> bool {
        match &self.medians {
            Medians::Whole(median) => median.fits(shape),
            Medians::Separable(sizes) => {
                let each = |(&w, &n): (&usize, &usize)| w == 1 || (w % 2 == 1 && w <= n);
                sizes.len() == shape.len() && sizes.iter().zip(shape).all(each)
            }
        }
    }

    /// Whether the neighbourhoods are of one sample along `axis`.
    pub fn leaves(&self, axis: usize) -> bool {
        match &self.medians {
            Medians::Whole(median) => median.size[axis] == 1,
            Medians::Separable(sizes) => sizes[axis] == 1,
        }
    }

    /// Each sample's neighbourhood median of `x`, C-ordered; None where a
    /// sample is not finite.
    fn median_of<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<T>> {
        let order: Vec<usize> = (0..x.ndim()).collect();
        let mut out: ArrayD<T> = laid(x.shape(), &order);
        match &self.medians {
            Medians::Whole(median) => median.write_to(x, out.view_mut()).then_some(out),
            Medians::Separable(sizes) => {
                if !all_finite(x) {
                    return None;
                }
                out.assign(x);
                for (d, &size) in sizes.iter().enumerate().filter(|(_, size)| **size > 1) {
                    moving_medians(&mut out.view_mut(), d, size);
                }
                Some(out)
            }
        }
    }

    /// The despiked samples, C-ordered as dascore's copy; None where a
    /// sample is not finite.
    pub fn despiked<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<T>> {
        if x.is_empty() {
            return None;
        }
        let med = self.median_of(x)?;
        let mut deviation = med.clone();
        // the medians lie in C order, as `x` is read
        let devs = deviation.as_slice_mut().expect("C-ordered medians");
        devs.iter_mut()
            .zip(x.iter())
            .for_each(|(d, &v)| *d = (v - *d).abs());
        let mad = self.median_of(&deviation.view())?;
        let order: Vec<usize> = (0..x.ndim()).collect();
        let mut out: ArrayD<T> = laid(x.shape(), &order);
        let (eps, narrow) = (T::epsilon(), T::narrow(self.threshold));
        let (wide, threshold) = (self.wide, self.threshold);
        let (med, deviation, mad) = (
            med.as_slice().expect("C-ordered medians"),
            deviation.as_slice().expect("C-ordered deviations"),
            mad.as_slice().expect("C-ordered medians"),
        );
        let each = med.iter().zip(deviation).zip(mad).zip(x.iter());
        (out.as_slice_mut().expect("C-ordered").iter_mut().zip(each)).for_each(
            |(o, (((&m, &d), &s), &v))| {
                let ratio = d / if s == T::zero() { eps } else { s };
                let outlier = match wide {
                    true => ratio.wide() > threshold,
                    false => ratio > narrow,
                };
                *o = if outlier { m } else { v };
            },
        );
        Some(out)
    }
}

/// The median of the `size` samples about each along `axis`, in place: along
/// the first of two axes a stretch of columns at a time, each column's window
/// kept beside the others', so rows are read in memory's order; else a lane at
/// a time.
fn moving_medians<T: Sample>(x: &mut ArrayViewMutD<'_, T>, axis: usize, size: usize) {
    let large = crate::pool::splits(x.len() * size);
    if x.ndim() == 2 && axis == 0 {
        let blocks: Vec<_> = x.axis_chunks_iter_mut(Axis(1), STRETCH).collect();
        let each = |block: ArrayViewMutD<'_, T>| {
            let block = block
                .into_dimensionality::<ndarray::Ix2>()
                .expect("two axes");
            moving_columns(block, size);
        };
        #[cfg(threaded)]
        if large {
            use rayon::prelude::*;
            crate::pool::install(|| blocks.into_par_iter().for_each(each));
            return;
        }
        blocks.into_iter().for_each(each);
        return;
    }
    let lane = |mut lane: ArrayViewMut1<'_, T>| {
        let mut sorted = vec![0.0; size];
        let medians: Vec<T> = match lane.as_slice() {
            Some(values) => medians(&mut sorted, values.len(), |k| values[k].wide()).collect(),
            None => medians(&mut sorted, lane.len(), |k| lane[k].wide()).collect(),
        };
        lane.iter_mut().zip(medians).for_each(|(o, v)| *o = v);
    };
    let zip = Zip::from(x.lanes_mut(Axis(axis)));
    #[cfg(threaded)]
    if large {
        crate::pool::install(|| zip.par_for_each(lane));
        return;
    }
    let _ = large;
    zip.for_each(lane);
}

/// Columns of a moving median by rows read at a time.
const STRETCH: usize = 64;

/// The moving medians down each column of `block`, in place.
fn moving_columns<T: Sample>(mut block: ndarray::ArrayViewMut2<'_, T>, size: usize) {
    let (n, width) = block.dim();
    let mut sorted = vec![0.0; width * size];
    let mut medians = vec![T::zero(); n * width];
    for e in 0..n + size - 1 {
        let samples = block.row(mirrored(e, n, size));
        let leaves = (e >= size).then(|| block.row(mirrored(e - size, n, size)));
        for (j, window) in sorted.chunks_exact_mut(size).enumerate() {
            let old = leaves.as_ref().map(|row| row[j].wide());
            moved(window, e, old, samples[j].wide());
            if e + 1 >= size {
                medians[(e + 1 - size) * width + j] = T::narrow(window[size / 2]);
            }
        }
    }
    block.iter_mut().zip(medians).for_each(|(o, v)| *o = v);
}

/// The medians of a lane of `n` samples, each of as many about it as
/// `window` holds.
fn medians<T: Sample>(
    window: &mut [f64],
    n: usize,
    sample: impl Fn(usize) -> f64,
) -> impl Iterator<Item = T> {
    let size = window.len();
    for e in 0..size - 1 {
        moved(window, e, None, sample(mirrored(e, n, size)));
    }
    (size - 1..n + size - 1).map(move |e| {
        let old = (e >= size).then(|| sample(mirrored(e - size, n, size)));
        moved(window, e, old, sample(mirrored(e, n, size)));
        T::narrow(window[size / 2])
    })
}

/// The sample at `e` of a lane of `n` with half a window of `size` mirrored
/// before it and after it (scipy's reflect mode).
fn mirrored(e: usize, n: usize, size: usize) -> usize {
    let half = size / 2;
    match e {
        e if e < half => half - 1 - e,
        e if e < half + n => e - half,
        e => 2 * n + half - 1 - e,
    }
}

/// The sorted window of the samples before the `e`th with that one, `new`,
/// in it: for `old`, or added while the window fills.
fn moved(window: &mut [f64], e: usize, old: Option<f64>, new: f64) {
    match old {
        Some(old) => super::rank::replace(window, old, new),
        None => {
            let at = window[..e].partition_point(|p| *p < new);
            window.copy_within(at..e, at + 1);
            window[at] = new;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::IxDyn;

    #[test]
    fn moving_medians_are_centred_and_mirrored() {
        let x = [5.0f64, 1.0, 9.0, 3.0, 7.0, 2.0];
        // of three: [5 5 1], [5 1 9], [1 9 3], [9 3 7], [3 7 2], [7 2 2]; of
        // five: [1 5 5 1 9], [5 5 1 9 3], ..., [9 3 7 2 2], [3 7 2 2 7]
        for (size, want) in [
            (3, [5.0, 5.0, 3.0, 7.0, 3.0, 2.0]),
            (5, [5.0, 5.0, 5.0, 3.0, 3.0, 3.0]),
        ] {
            for shape in [[1, 6], [6, 1]] {
                let mut x = ArrayD::from_shape_vec(IxDyn(&shape), x.to_vec()).expect("one lane");
                moving_medians(&mut x.view_mut(), usize::from(shape[0] == 1), size);
                assert_eq!(x.into_raw_vec_and_offset().0, want);
            }
        }
    }

    #[test]
    fn spikes_are_replaced() {
        let values = vec![1.0f64, 1.1, 0.9, 50.0, 1.0, 1.05, 0.95, 1.0];
        let x = ArrayD::from_shape_vec(IxDyn(&[1, 8]), values).expect("one lane");
        let hampel = Hampel {
            medians: Medians::Separable(vec![1, 3]),
            threshold: 3.0,
            wide: false,
        };
        let out = hampel.despiked(&x.view()).expect("finite");
        assert_eq!(out[[0, 3]], 1.0);
        assert_eq!(out[[0, 1]], 1.1);
    }

    #[test]
    fn each_axis_is_scipys_median() {
        let values = vec![1.0f64, 1.1, 0.9, 50.0, 1.0, 1.05, 0.95, 1.0];
        let x = ArrayD::from_shape_vec(IxDyn(&[1, 8]), values).expect("one lane");
        let hampel = Hampel {
            medians: Medians::Separable(vec![1, 3]),
            threshold: 3.0,
            wide: false,
        };
        assert!(hampel.fits(x.shape()) && hampel.leaves(0) && !hampel.leaves(1));
        let out = hampel.despiked(&x.view()).expect("finite");
        let want = [1.0, 1.1, 0.9, 1.0, 1.0, 1.05, 0.95, 1.0];
        assert_eq!(out.into_raw_vec_and_offset().0, want);
        // dascore's hampel_filter(time=3, threshold=3)
        let values = vec![10.0f64, 2.0, 3.0, 4.0, 2.0, 11.0, 1.0, 13.0];
        let x = ArrayD::from_shape_vec(IxDyn(&[1, 8]), values).expect("one lane");
        let out = hampel.despiked(&x.view()).expect("finite");
        let want = [10.0, 3.0, 3.0, 4.0, 2.0, 11.0, 1.0, 13.0];
        assert_eq!(out.into_raw_vec_and_offset().0, want);
        let empty = ArrayD::<f64>::zeros(IxDyn(&[0, 8]));
        assert!(hampel.despiked(&empty.view()).is_none());
    }
}
