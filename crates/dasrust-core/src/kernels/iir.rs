//! A recursive filter of numerator and denominator coefficients run
//! forward and back along an axis (`Patch.notch_filter`), as scipy's
//! `filtfilt` runs it: the lane's odd extension in the data's float, then
//! the direct form II transposed recurrence in float64 from scipy's start
//! states (`lfilter_zi`, asked of scipy when the step is made, or `design::steady`'s
//! where there is no Python to ask) times the
//! first sample, forward, then back from the last; each operation in
//! scipy's order, so the result is scipy's bit for bit. Hand-written: the
//! recurrence is a few lines, and the section filter (`filter`) sums its
//! terms in another order.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, Axis};

use super::dense::Dense;
use super::design::steady;
use super::lanes::{Sample, in_blocks, laid, narrowed, width};
use super::ops::finite;

/// The samples through each filter in turn, in float64 between them and
/// stored in their own float at the end. None where there is no filter, or
/// where a lane is not finite, unless `any` may be: such a sample is one to
/// the recurrence as it is to scipy's, and the result is C-ordered.
pub fn in_turn<T: Sample>(filters: &[Filtfilt], x: &ArrayViewD<'_, T>, any: bool) -> Option<Dense> {
    let (first, rest) = filters.split_first()?;
    let mut held = first.made(x, any)?;
    for filter in rest {
        held = filter.made(&held.view(), any)?;
    }
    Some(narrowed::<T>(held))
}

/// A filter's coefficients and start states.
#[derive(Clone, Debug, PartialEq)]
pub struct Filtfilt {
    pub axis: usize,
    /// The numerator and denominator, of one length, as given.
    pub b: Vec<f64>,
    pub a: Vec<f64>,
    /// scipy's start states for a step of one.
    pub zi: Vec<f64>,
}

impl Filtfilt {
    /// A section (`design`) along an axis, from the states a step of one
    /// holds it in; None where it has a pole at one.
    pub fn of_section(axis: usize, section: [f64; 5]) -> Option<Filtfilt> {
        let [b0, b1, b2, a1, a2] = section;
        let start = steady(&[section])?;
        Some(Filtfilt {
            axis,
            b: vec![b0, b1, b2],
            a: vec![1.0, a1, a2],
            zi: start[0].to_vec(),
        })
    }

    /// The samples of odd extension at each end: three times the filter's
    /// length, as `filtfilt` pads.
    pub fn edge(&self) -> usize {
        3 * self.b.len()
    }

    /// Whether the filter runs on data of `shape`: a lane longer than its
    /// extension (scipy refuses others), coefficients of one length past
    /// one, a first denominator coefficient not zero.
    pub fn fits(&self, shape: &[usize]) -> bool {
        let n = self.b.len();
        n > 1
            && self.a.len() == n
            && self.zi.len() == n - 1
            && self.a[0] != 0.0
            && shape.get(self.axis).is_some_and(|&len| len > self.edge())
    }

    /// Each lane filtered forward and back, in float64, laid out as scipy's
    /// result is: C-ordered with the filtered axis reversed in memory (the
    /// second pass's output read backwards); None where a lane is not
    /// finite. `LANES` lanes run side by side, their samples interleaved,
    /// so each step of the recurrence is one vector operation over them.
    pub fn filtered<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<f64>> {
        self.made(x, false)
    }

    fn made<T: Sample>(&self, x: &ArrayViewD<'_, T>, any: bool) -> Option<ArrayD<f64>> {
        let order: Vec<usize> = (0..x.ndim()).collect();
        let mut out: ArrayD<f64> = laid(x.shape(), &order);
        // scipy's layout, which only the bindings have a use for
        if !any {
            out.invert_axis(Axis(self.axis));
        }
        let (b, a) = (self.normalized(&self.b), self.normalized(&self.a));
        let axis = Axis(self.axis);
        let ins: Vec<ArrayView1<'_, T>> = x.lanes(axis).into_iter().collect();
        let mut outs: Vec<ArrayViewMut1<'_, f64>> = out.lanes_mut(axis).into_iter().collect();
        let fine = in_blocks(&mut outs, LANES, x.len(), |at, block| {
            let lanes = &ins[at..at + block.len()];
            let fine = match width(lanes.len()) {
                1 => self.block::<T, 1>(&b, &a, lanes, block),
                2 => self.block::<T, 2>(&b, &a, lanes, block),
                4 => self.block::<T, 4>(&b, &a, lanes, block),
                _ => self.block::<T, LANES>(&b, &a, lanes, block),
            };
            fine || any
        });
        fine.then_some(out)
    }

    /// Coefficients divided by the first denominator coefficient, as scipy
    /// normalizes them once.
    fn normalized(&self, c: &[f64]) -> Vec<f64> {
        let a0 = self.a[0];
        c.iter().map(|v| v / a0).collect()
    }

    /// A block of lanes forward and back into `outs`; whether each lane and
    /// its result are finite.
    fn block<T: Sample, const W: usize>(
        &self,
        b: &[f64],
        a: &[f64],
        lanes: &[ArrayView1<'_, T>],
        outs: &mut [ArrayViewMut1<'_, f64>],
    ) -> bool {
        let fine = lanes.iter().all(|lane| finite(*lane));
        let (n, edge) = (lanes[0].len(), self.edge());
        let len = n + 2 * edge;
        let two = T::one() + T::one();
        // each lane's odd extension, in the data's float, interleaved
        let mut line = vec![[0.0; W]; len];
        for (l, x) in lanes.iter().enumerate() {
            let (first, last) = (x[0], x[n - 1]);
            let ext = (1..=edge).rev().map(|k| (two * first - x[k]).wide());
            let ext = ext.chain(x.iter().map(|v| v.wide()));
            let ext = ext.chain((1..=edge).map(|k| (two * last - x[n - 1 - k]).wide()));
            for (slot, v) in line.iter_mut().zip(ext) {
                slot[l] = v;
            }
        }
        let start = line[0];
        run(b, a, &self.zi, start, line.iter_mut());
        let end = line[len - 1];
        run(b, a, &self.zi, end, line.iter_mut().rev());
        for (l, out) in outs.iter_mut().enumerate() {
            for (o, v) in out.iter_mut().zip(&line[edge..edge + n]) {
                *o = v[l];
            }
        }
        let used = lanes.len();
        fine && line.iter().all(|v| v[..used].iter().all(|v| v.is_finite()))
    }
}

/// Lanes filtered side by side, where there are as many.
const LANES: usize = 8;

/// The direct form II transposed recurrence over interleaved `samples` in
/// place, from the start states times each lane's `x0`, each operation in
/// scipy's order.
fn run<'a, const W: usize>(
    b: &[f64],
    a: &[f64],
    zi: &[f64],
    x0: [f64; W],
    samples: impl Iterator<Item = &'a mut [f64; W]>,
) {
    let mut z: Vec<[f64; W]> = zi.iter().map(|z| x0.map(|x| z * x)).collect();
    let m = b.len();
    for v in samples {
        let x = *v;
        let mut y = [0.0; W];
        for l in 0..W {
            y[l] = z[0][l] + b[0] * x[l];
        }
        for k in 0..m - 2 {
            for l in 0..W {
                z[k][l] = z[k + 1][l] + x[l] * b[k + 1] - y[l] * a[k + 1];
            }
        }
        for l in 0..W {
            z[m - 2][l] = x[l] * b[m - 1] - y[l] * a[m - 1];
        }
        *v = y;
    }
}

#[cfg(test)]
mod tests {
    use super::super::design::notch;
    use super::*;
    use ndarray::IxDyn;

    #[test]
    fn a_pass_filter_keeps_a_constant() {
        // y = x / 2 + x[-1] / 2, from a state that has seen the first sample
        let filter = Filtfilt {
            axis: 1,
            b: vec![0.5, 0.5],
            a: vec![1.0, 0.0],
            zi: vec![0.5],
        };
        let x = ArrayD::from_shape_vec(IxDyn(&[1, 9]), vec![2.0f64; 9]).expect("one lane");
        let out = filter.filtered(&x.view()).expect("finite");
        assert!(out.iter().all(|&v| v == 2.0));
        // the filtered axis lies reversed in memory
        assert!(out.strides()[1] < 0);
    }

    #[test]
    fn a_lane_not_finite_is_declined_or_run_as_it_is() {
        let filter = Filtfilt::of_section(1, notch(0.25, 2.0).unwrap()).expect("a notch");
        let mut x = ArrayD::from_elem(IxDyn(&[2, 12]), 1.0f64);
        x[[0, 3]] = f64::NAN;
        assert!(filter.filtered(&x.view()).is_none());
        let out = filter
            .made(&x.view(), true)
            .expect("lanes past its extension");
        assert!(out.as_slice().is_some());
        let lane = |i| out.index_axis(Axis(0), i);
        assert!(lane(0).iter().all(|v| v.is_nan()));
        assert!(lane(1).iter().all(|v| (v - 1.0).abs() < 1e-12));
    }

    #[test]
    fn lanes_beside_others_are_filtered_as_alone() {
        let filter = Filtfilt::of_section(1, notch(0.25, 2.0).unwrap()).expect("a notch");
        let lanes = LANES + 3;
        let values = (0..lanes * 20).map(|i| (i as f64 * 0.7).sin()).collect();
        let x = ArrayD::from_shape_vec(IxDyn(&[lanes, 20]), values).expect("the lanes");
        let of = |rows: std::ops::Range<usize>| {
            let x = x.slice_axis(Axis(0), rows.into());
            filter.filtered(&x).expect("finite")
        };
        for count in 1..=lanes {
            let out = of(0..count);
            for k in 0..count {
                assert_eq!(
                    out.index_axis(Axis(0), k),
                    of(k..k + 1).index_axis(Axis(0), 0)
                );
            }
        }
    }

    #[test]
    fn a_notch_is_scipys_bit_for_bit() {
        // b, a = iirnotch(0.25, 2.0); filtfilt(b, a, np.sin(0.7 * np.arange(12.)))
        let filter = Filtfilt {
            axis: 0,
            b: vec![0.8340893189596494, -1.1795804271032746, 0.8340893189596494],
            a: vec![1.0, -1.1795804271032746, 0.6681786379192989],
            zi: vec![0.16591068104035056, 0.16591068104035056],
        };
        let x = vec![
            0.0,
            0.644217687237691,
            0.9854497299884601,
            0.8632093666488739,
            0.3349881501559051,
            -0.35078322768961984,
            -0.8715757724135877,
            -0.9824526126243326,
            -0.6312666378723216,
            0.016813900484349713,
            0.6569865987187891,
            0.9881682338770003,
        ];
        let x = ArrayD::from_shape_vec(IxDyn(&[12]), x).expect("one lane");
        let out = filter.filtered(&x.view()).expect("finite");
        let expected = [
            0.011841198803906217,
            0.18494462930405686,
            0.3002878602257897,
            0.30187105313405016,
            0.1601105519100252,
            -0.09921148525094847,
            -0.3788333317575916,
            -0.5294992649601422,
            -0.41475842035299015,
            -0.0026366978303085653,
            0.5645094805919841,
            0.9819401895561547,
        ];
        assert!(out.iter().eq(expected.iter()), "{out:?}");
    }
}
