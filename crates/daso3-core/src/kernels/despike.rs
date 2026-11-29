//! Outliers replaced by their neighbourhood's median (`Patch.hampel_filter`):
//! the median of each sample's neighbourhood, the median of the absolute
//! deviations from it (a zero read as the float's epsilon), and each sample
//! whose deviation over that is past the threshold replaced by its median,
//! each operation numpy's in the data's float, so the results are dascore's
//! bit for bit. Where dascore's moving median is bottleneck's, whose heaps
//! choose among zeros of both signs their own way, an outlier replaced by a
//! zero median is dascore's to replace.

use ndarray::{ArrayD, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis, Zip};

use super::lanes::{Sample, all_finite, laid};
use super::rank::Median;

/// How each sample's neighbourhood median is taken.
#[derive(Clone, Debug, PartialEq)]
pub enum Medians {
    /// The whole neighbourhood at once, as scipy's rank filter.
    Whole(Median),
    /// A median along each axis of `sizes` in turn (an axis of 1 left as
    /// it is), each window odd; along a lane, `trailing` takes the moving
    /// median dascore takes where bottleneck is installed: the windows that
    /// end `size / 2` samples on, the first ones short (an even count's
    /// two middle samples averaged in float64), the last `size / 2` the
    /// windows ending there. Else each axis is scipy's rank filter.
    Separable { sizes: Vec<usize>, trailing: bool },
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
            Medians::Separable { sizes, .. } => {
                let each = |(&w, &n): (&usize, &usize)| w == 1 || (w % 2 == 1 && w <= n);
                sizes.len() == shape.len()
                    && sizes.iter().zip(shape).all(each)
                    && (0..sizes.len()).all(|d| self.axis_median(d).is_none_or(|m| m.fits(shape)))
            }
        }
    }

    /// Whether the neighbourhoods are of one sample along `axis`.
    pub fn leaves(&self, axis: usize) -> bool {
        match &self.medians {
            Medians::Whole(median) => median.size[axis] == 1,
            Medians::Separable { sizes, .. } => sizes[axis] == 1,
        }
    }

    /// scipy's rank filter along axis `d` alone, where a separable median
    /// is scipy's and the window is longer than one sample there.
    fn axis_median(&self, d: usize) -> Option<Median> {
        let Medians::Separable {
            sizes,
            trailing: false,
        } = &self.medians
        else {
            return None;
        };
        (sizes[d] > 1).then(|| Median {
            size: (0..sizes.len())
                .map(|a| if a == d { sizes[d] } else { 1 })
                .collect(),
            mode: super::edges::Mode::Reflect,
            cval: 0.0,
        })
    }

    /// Each sample's neighbourhood median of `x`, C-ordered; None where a
    /// sample is not finite.
    fn median_of<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<T>> {
        let order: Vec<usize> = (0..x.ndim()).collect();
        let mut out: ArrayD<T> = laid(x.shape(), &order);
        match &self.medians {
            Medians::Whole(median) => median.write_to(x, out.view_mut()).then_some(out),
            Medians::Separable { sizes, trailing } => {
                if !all_finite(x) {
                    return None;
                }
                out.assign(x);
                for (d, &size) in sizes.iter().enumerate() {
                    if let Some(median) = self.axis_median(d) {
                        out = median.filtered(&out.view())?;
                    } else if *trailing && size > 1 {
                        trailing_medians(&mut out.view_mut(), d, size);
                    }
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
        // bottleneck's heaps pick among zeros of both signs their own way
        let signed = matches!(self.medians, Medians::Separable { trailing: true, .. });
        let mut unsure = false;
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
                unsure |= outlier && signed && m == T::zero();
                *o = if outlier { m } else { v };
            },
        );
        (!unsure).then_some(out)
    }
}

/// The moving median dascore takes with bottleneck along `axis`, in place
/// (`Medians::Separable`'s `trailing`): along the first of two axes a
/// stretch of columns at a time, each column's window kept beside the
/// others', so rows are read in memory's order; else a lane at a time.
fn trailing_medians<T: Sample>(x: &mut ArrayViewMutD<'_, T>, axis: usize, size: usize) {
    let large = crate::pool::splits(x.len() * size);
    if x.ndim() == 2 && axis == 0 {
        let blocks: Vec<_> = x.axis_chunks_iter_mut(Axis(1), STRETCH).collect();
        let each = |block: ArrayViewMutD<'_, T>| {
            let block = block
                .into_dimensionality::<ndarray::Ix2>()
                .expect("two axes");
            trailing_columns(block, size);
        };
        #[cfg(not(target_family = "wasm"))]
        if large {
            use rayon::prelude::*;
            crate::pool::install(|| blocks.into_par_iter().for_each(each));
            return;
        }
        blocks.into_iter().for_each(each);
        return;
    }
    let lane = |mut lane: ArrayViewMut1<'_, T>| {
        let n = lane.len();
        let mut sorted = vec![0.0; size];
        let ending: Vec<f64> = match lane.as_slice() {
            Some(values) => (0..n)
                .map(|e| moved(&mut sorted, e, size, |k| values[k].wide()))
                .collect(),
            None => (0..n)
                .map(|e| moved(&mut sorted, e, size, |k| lane[k].wide()))
                .collect(),
        };
        for (i, o) in lane.iter_mut().enumerate() {
            *o = T::narrow(ending[landed(i, n, size)]);
        }
    };
    let zip = Zip::from(x.lanes_mut(Axis(axis)));
    #[cfg(not(target_family = "wasm"))]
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
fn trailing_columns<T: Sample>(mut block: ndarray::ArrayViewMut2<'_, T>, size: usize) {
    let (n, width) = block.dim();
    let mut sorted = vec![0.0; width * size];
    let mut ending = vec![0.0; n * width];
    for e in 0..n {
        for j in 0..width {
            let window = &mut sorted[j * size..(j + 1) * size];
            ending[e * width + j] = moved(window, e, size, |k| block[[k, j]].wide());
        }
    }
    for i in 0..n {
        let end = landed(i, n, size);
        for j in 0..width {
            block[[i, j]] = T::narrow(ending[end * width + j]);
        }
    }
}

/// The median of the window of `size` ending at sample `e` (the first ones
/// short), `window` holding the one ending at `e - 1` sorted and taking
/// sample `e` in: the middle sample, or the two middle ones' mean in
/// float64 (a zero's sign aside, which `despiked` leaves to dascore where
/// it shows).
fn moved(window: &mut [f64], e: usize, size: usize, sample: impl Fn(usize) -> f64) -> f64 {
    let v = sample(e);
    let c = (e + 1).min(size);
    match e >= size {
        true => super::rank::replace(window, sample(e - size), v),
        false => {
            let at = window[..c - 1].partition_point(|p| *p < v);
            window.copy_within(at..c - 1, at + 1);
            window[at] = v;
        }
    }
    match c % 2 {
        1 => window[c / 2],
        _ => (window[c / 2 - 1] + window[c / 2]) / 2.0,
    }
}

/// The window whose median sample `i` of `n` takes: the one ending `size /
/// 2` on, the last ones those ending where they lie.
fn landed(i: usize, n: usize, size: usize) -> usize {
    if i + size / 2 < n { i + size / 2 } else { i }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::IxDyn;

    #[test]
    fn moving_medians_trail_then_shift() {
        let mut x = ArrayD::from_shape_vec(IxDyn(&[1, 6]), vec![5.0f64, 1.0, 9.0, 3.0, 7.0, 2.0])
            .expect("one lane");
        trailing_medians(&mut x.view_mut(), 1, 3);
        // windows ending one on: [5 1], [5 1 9], [1 9 3], [9 3 7], [3 7 2],
        // then the last ending where it lies: [3 7 2]
        assert_eq!(
            x.into_raw_vec_and_offset().0,
            [3.0, 5.0, 3.0, 7.0, 3.0, 3.0]
        );
    }

    #[test]
    fn spikes_are_replaced() {
        let values = vec![1.0f64, 1.1, 0.9, 50.0, 1.0, 1.05, 0.95, 1.0];
        let x = ArrayD::from_shape_vec(IxDyn(&[1, 8]), values).expect("one lane");
        let hampel = Hampel {
            medians: Medians::Separable {
                sizes: vec![1, 3],
                trailing: true,
            },
            threshold: 3.0,
            wide: false,
        };
        let out = hampel.despiked(&x.view()).expect("finite");
        assert_eq!(out[[0, 3]], 1.0);
        assert_eq!(out[[0, 1]], 1.1);
    }

    #[test]
    fn without_bottleneck_each_axis_is_scipys_median() {
        // scipy's median_filter of each axis in turn, as dascore takes it
        // where bottleneck is not installed
        let values = vec![1.0f64, 1.1, 0.9, 50.0, 1.0, 1.05, 0.95, 1.0];
        let x = ArrayD::from_shape_vec(IxDyn(&[1, 8]), values).expect("one lane");
        let hampel = Hampel {
            medians: Medians::Separable {
                sizes: vec![1, 3],
                trailing: false,
            },
            threshold: 3.0,
            wide: false,
        };
        assert!(hampel.fits(x.shape()) && hampel.leaves(0) && !hampel.leaves(1));
        let out = hampel.despiked(&x.view()).expect("finite");
        let want = [1.0, 1.1, 0.9, 1.0, 1.0, 1.05, 0.95, 1.0];
        assert_eq!(out.into_raw_vec_and_offset().0, want);
        // a lane where a centred median and a trailing one disagree:
        // dascore's hampel_filter(time=3, threshold=3) with bottleneck hidden
        let values = vec![10.0f64, 2.0, 3.0, 4.0, 2.0, 11.0, 1.0, 13.0];
        let x = ArrayD::from_shape_vec(IxDyn(&[1, 8]), values).expect("one lane");
        let out = hampel.despiked(&x.view()).expect("finite");
        let want = [10.0, 3.0, 3.0, 4.0, 2.0, 11.0, 1.0, 13.0];
        assert_eq!(out.into_raw_vec_and_offset().0, want);
        let empty = ArrayD::<f64>::zeros(IxDyn(&[0, 8]));
        assert!(hampel.despiked(&empty.view()).is_none());
    }
}
