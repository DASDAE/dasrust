//! The median of each sample's neighbourhood (`Patch.median_filter`), as
//! scipy's rank filter takes it: the neighbourhood's samples gathered in
//! float64, the window's places in C order, the axes extended by the
//! filter's boundary mode, and the middle one chosen by the same
//! partitioning scipy runs, so the median is scipy's sample bit for bit,
//! a zero's sign included (which of equal samples a selection keeps
//! depends on its order). Hand-written: no crate selects in scipy's order.

use ndarray::{ArrayD, ArrayViewD, ArrayViewMutD, Axis};

use super::edges::Mode;
use super::lanes::{Sample, all_finite, laid};

/// A neighbourhood's median, of `size` samples along each axis.
#[derive(Clone, Debug, PartialEq)]
pub struct Median {
    pub size: Vec<usize>,
    pub mode: Mode,
    /// The value past the ends, for `Mode::Constant`.
    pub cval: f64,
}

impl Median {
    /// The samples a neighbourhood holds.
    fn count(&self) -> usize {
        self.size.iter().product()
    }

    /// Whether the engine takes data of `shape`: two axes or more (scipy
    /// runs another selection along one), a neighbourhood of three samples
    /// or more (one or two make scipy's minimum or maximum filter), each
    /// reaching less than twice its axis (past that scipy's reflection
    /// reads before the array).
    pub fn fits(&self, shape: &[usize]) -> bool {
        let reach = |(&f, &n): (&usize, &usize)| f / 2 < 2 * n.max(1) && f > 0;
        shape.len() >= 2
            && self.size.len() == shape.len()
            && self.count() >= 3
            && self.cval.is_finite()
            && self.size.iter().zip(shape).all(reach)
    }

    /// The median of each sample's neighbourhood, C-ordered as scipy lays
    /// its output out; None where a sample is not finite (scipy's to run).
    pub fn filtered<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<T>> {
        let order: Vec<usize> = (0..x.ndim()).collect();
        let mut out = laid(x.shape(), &order);
        self.write_to(x, out.view_mut()).then_some(out)
    }

    /// The median of each sample's neighbourhood of `x` into `out`, of its
    /// shape; false where a sample is not finite.
    pub fn write_to<T: Sample>(
        &self,
        x: &ArrayViewD<'_, T>,
        mut out: ArrayViewMutD<'_, T>,
    ) -> bool {
        if x.is_empty() || !all_finite(x) {
            return false;
        }
        let shape = x.shape();
        let ndim = shape.len();
        // each axis's element offsets of the window's places, by sample
        let tables: Vec<Vec<Option<isize>>> = (0..ndim)
            .map(|d| {
                let (f, n, s) = (self.size[d], shape[d], x.strides()[d]);
                let half = (f / 2) as isize;
                (0..n)
                    .flat_map(|p| (0..f).map(move |k| p as isize + k as isize - half))
                    .map(|at| self.mode.source(at, n).map(|i| i as isize * s))
                    .collect()
            })
            .collect();
        let cval = T::narrow(self.cval).wide();
        let rank = self.count() / 2;
        let outer = Axis(0);
        let rows = |p0: usize, mut row: ArrayViewMutD<'_, T>| {
            let base = x.as_ptr();
            // SAFETY: each offset is a sample's place in `x`, its axes'
            // indices inside their lengths.
            let read =
                |off: Option<isize>| off.map_or(cval, |off| unsafe { (*base.offset(off)).wide() });
            let mut buffer = vec![0.0; self.count()];
            if let [_, n1] = shape {
                // two axes: the window kept sorted as it moves along the
                // row, a column out and a column in; a median of zero is
                // gathered and chosen again in scipy's order, for its sign
                let (f0, f1) = (self.size[0], self.size[1]);
                let first = &tables[0][p0 * f0..(p0 + 1) * f0];
                let column = |c: Option<isize>, at: usize| match (first[at], c) {
                    (Some(o0), Some(o1)) => read(Some(o0 + o1)),
                    _ => cval,
                };
                let gathered = |p1: usize, buffer: &mut [f64]| {
                    let second = &tables[1][p1 * f1..(p1 + 1) * f1];
                    let mut at = 0;
                    for off0 in first {
                        let place = &mut buffer[at..at + f1];
                        match off0 {
                            None => place.fill(cval),
                            Some(o0) => {
                                for (b, off1) in place.iter_mut().zip(second) {
                                    *b = read(off1.map(|o1| o0 + o1));
                                }
                            }
                        }
                        at += f1;
                    }
                };
                let order = |a: &f64, b: &f64| a.partial_cmp(b).expect("finite samples");
                let mut sorted: Vec<f64> = Vec::with_capacity(self.count());
                for (p1, o) in (0..*n1).zip(row.iter_mut()) {
                    if p1 == 0 {
                        sorted.resize(self.count(), 0.0);
                        gathered(0, &mut sorted);
                        sorted.sort_unstable_by(order);
                    } else {
                        let gone = tables[1][(p1 - 1) * f1];
                        let come = tables[1][p1 * f1 + f1 - 1];
                        for at in 0..f0 {
                            let (old, new) = (column(gone, at), column(come, at));
                            replace(&mut sorted, old, new);
                        }
                    }
                    let median = sorted[rank];
                    *o = T::narrow(match median == 0.0 {
                        true => {
                            gathered(p1, &mut buffer);
                            select(&mut buffer, rank)
                        }
                        false => median,
                    });
                }
                return;
            }
            let mut at = vec![0usize; ndim];
            at[0] = p0;
            for (k, o) in row.iter_mut().enumerate() {
                // the place of the k-th sample of the row, C order
                let mut rest = k;
                for d in (1..ndim).rev() {
                    at[d] = rest % shape[d];
                    rest /= shape[d];
                }
                let mut filled = 0;
                gather(&tables, &self.size, &at, 0, 0, &mut |offset| {
                    buffer[filled] = read(offset);
                    filled += 1;
                });
                *o = T::narrow(select(&mut buffer, rank));
            }
        };
        let large = crate::pool::splits(x.len() * self.count());
        let zip = ndarray::Zip::indexed(out.axis_iter_mut(outer));
        #[cfg(not(target_family = "wasm"))]
        if large {
            crate::pool::install(|| zip.par_for_each(rows));
            return true;
        }
        let _ = large;
        zip.for_each(rows);
        true
    }
}

/// numpy's median of a finite lane: its middle sample, or the mean of the
/// two middle ones in the data's float (`(low + high) / 2`); None where it
/// is a zero and the lane holds zeros of both signs, whose sign numpy's
/// selection decides.
pub fn lane_median<T: Sample>(lane: ndarray::ArrayView1<'_, T>, held: &mut Vec<T>) -> Option<T> {
    held.clear();
    held.extend(lane.iter().copied());
    let n = held.len();
    if n == 0 {
        return None;
    }
    let k = n / 2;
    let order = |a: &T, b: &T| a.partial_cmp(b).expect("finite samples");
    let (left, mid, _) = held.select_nth_unstable_by(k, order);
    let high = *mid;
    let median = match n % 2 {
        1 => high,
        _ => {
            let low = left.iter().copied().fold(T::neg_infinity(), T::max);
            (low + high) / (T::one() + T::one())
        }
    };
    let signs = |zero: bool| {
        lane.iter()
            .any(|v| *v == T::zero() && v.is_sign_negative() == zero)
    };
    let mixed = median == T::zero() && signs(true) && signs(false);
    (!mixed).then_some(median)
}

/// A sorted window's sample `old` replaced by `new`, moving only the
/// samples between their places: found by a scan in a short window (a
/// few samples, where a scan's branches are predicted), else by bisection.
pub(super) fn replace(sorted: &mut [f64], old: f64, new: f64) {
    let short = sorted.len() <= 16;
    let mut at = match short {
        true => sorted
            .iter()
            .position(|p| *p >= old)
            .expect("a sample of the window"),
        false => sorted.partition_point(|p| *p < old),
    };
    if short {
        while at + 1 < sorted.len() && sorted[at + 1] < new {
            sorted[at] = sorted[at + 1];
            at += 1;
        }
        while at > 0 && sorted[at - 1] > new {
            sorted[at] = sorted[at - 1];
            at -= 1;
        }
        sorted[at] = new;
    } else if new >= old {
        let to = at + sorted[at + 1..].partition_point(|p| *p < new);
        sorted.copy_within(at + 1..=to, at);
        sorted[to] = new;
    } else {
        let to = sorted[..at].partition_point(|p| *p < new);
        sorted.copy_within(to..at, to + 1);
        sorted[to] = new;
    }
}

/// `f` of the offset of each place of the window around `at`, the window's
/// places in C order, from axis `d` on, `offset` the sum of the axes'
/// before; None where a place is past an end in constant mode.
fn gather(
    tables: &[Vec<Option<isize>>],
    size: &[usize],
    at: &[usize],
    d: usize,
    offset: isize,
    f: &mut impl FnMut(Option<isize>),
) {
    let row = &tables[d][at[d] * size[d]..(at[d] + 1) * size[d]];
    let last = d + 1 == size.len();
    for place in row {
        match (place, last) {
            (None, true) => f(None),
            (Some(off), true) => f(Some(offset + off)),
            (None, false) => {
                // every place beyond is the constant
                let rest: usize = size[d + 1..].iter().product();
                (0..rest).for_each(|_| f(None));
            }
            (Some(off), false) => gather(tables, size, at, d + 1, offset + off, f),
        }
    }
}

/// The `rank`-th smallest of `values`, chosen as scipy's rank filter
/// chooses it: Hoare's partition about the first sample of the stretch,
/// then the side holding the rank, in turn.
fn select(values: &mut [f64], mut rank: usize) -> f64 {
    let (mut lo, mut hi) = (0usize, values.len() - 1);
    loop {
        if lo == hi {
            return values[lo];
        }
        let pivot = values[lo];
        let (mut i, mut j) = (lo as isize - 1, hi as isize + 1);
        loop {
            j -= 1;
            while values[j as usize] > pivot {
                j -= 1;
            }
            i += 1;
            while values[i as usize] < pivot {
                i += 1;
            }
            if i < j {
                values.swap(i as usize, j as usize);
            } else {
                break;
            }
        }
        let j = j as usize;
        let left = j - lo + 1;
        if rank < left {
            hi = j;
        } else {
            lo = j + 1;
            rank -= left;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_finds_the_rank() {
        let mut v = vec![5.0, 1.0, 4.0, 2.0, 3.0];
        assert_eq!(select(&mut v.clone(), 2), 3.0);
        assert_eq!(select(&mut v.clone(), 0), 1.0);
        assert_eq!(select(&mut v, 4), 5.0);
        // equal samples: the one the partition keeps
        let mut zeros = vec![0.0, -0.0, -0.0];
        assert!(select(&mut zeros, 1).is_sign_negative());
    }

    #[test]
    fn medians_of_neighbourhoods() {
        let values = vec![1.0f64, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0];
        let x =
            ArrayD::from_shape_vec(ndarray::IxDyn(&[2, 4]), values).expect("the shape's values");
        let median = Median {
            size: vec![1, 3],
            mode: Mode::Reflect,
            cval: 0.0,
        };
        let out = median.filtered(&x.view()).expect("finite data");
        // the first row's windows: [1 1 9], [1 9 2], [9 2 8], [2 8 8]
        assert_eq!(
            out.index_axis(Axis(0), 0)
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [1.0, 2.0, 8.0, 8.0]
        );
        let constant = Median {
            mode: Mode::Constant,
            cval: 10.0,
            ..median
        };
        let out = constant.filtered(&x.view()).expect("finite data");
        assert_eq!(
            out.index_axis(Axis(0), 1)
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [7.0, 4.0, 6.0, 6.0]
        );
    }
}
