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
use super::lanes::{Sample, all_finite, dense_of, laid};
use super::recursive::{self, Recurrence};

/// The samples through each filter in turn, in float64 between them and
/// stored in their own float at the end. None where there is no filter, or
/// where a lane is not finite, unless `any` may be: such a sample is one to
/// the recurrence as it is to scipy's, and the result is C-ordered.
pub fn in_turn<T: Sample>(filters: &[Filtfilt], x: &ArrayViewD<'_, T>, any: bool) -> Option<Dense> {
    let (last, before) = filters.split_last()?;
    let Some((first, between)) = before.split_first() else {
        return last.made::<T, T>(x, any).map(dense_of);
    };
    let mut held: ArrayD<f64> = first.made(x, any)?;
    for filter in between {
        held = filter.made(&held.view(), any)?;
    }
    last.made::<f64, T>(&held.view(), any).map(dense_of)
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
    /// second pass's output read backwards); None where a lane or its result
    /// is not finite, or does not fit.
    pub fn filtered<T: Sample>(&self, x: &ArrayViewD<'_, T>) -> Option<ArrayD<f64>> {
        self.made(x, false)
    }

    fn made<T: Sample, O: Sample>(&self, x: &ArrayViewD<'_, T>, any: bool) -> Option<ArrayD<O>> {
        if !self.fits(x.shape()) {
            return None;
        }
        let order: Vec<usize> = (0..x.ndim()).collect();
        let mut out: ArrayD<O> = laid(x.shape(), &order);
        // scipy's layout, which only the bindings have a use for
        if !any {
            out.invert_axis(Axis(self.axis));
        }
        let axis = Axis(self.axis);
        let ins: Vec<ArrayView1<'_, T>> = x.lanes(axis).into_iter().collect();
        let mut outs: Vec<ArrayViewMut1<'_, O>> = out.lanes_mut(axis).into_iter().collect();
        let direct = Direct {
            b: self.normalized(&self.b),
            a: self.normalized(&self.a),
            zi: &self.zi,
        };
        let fine = recursive::filtered(&direct, Some(self.edge()), Some(&ins), &mut outs, any);
        (fine && (any || all_finite(&out.view()))).then_some(out)
    }

    /// Coefficients divided by the first denominator coefficient, as scipy
    /// normalizes them once.
    fn normalized(&self, c: &[f64]) -> Vec<f64> {
        let a0 = self.a[0];
        c.iter().map(|v| v / a0).collect()
    }
}

/// The normalized coefficients, and the states a step of one settles in.
struct Direct<'a> {
    b: Vec<f64>,
    a: Vec<f64>,
    zi: &'a [f64],
}

impl Recurrence<f64> for Direct<'_> {
    type State<const W: usize> = Vec<[f64; W]>;

    fn state<const W: usize>(&self, first: [f64; W]) -> Self::State<W> {
        self.zi.iter().map(|z| first.map(|x| z * x)).collect()
    }

    /// The direct form II transposed recurrence, each operation in scipy's
    /// order.
    #[inline(always)]
    fn step<const W: usize>(&self, z: &mut Self::State<W>, row: &mut [f64; W]) {
        let (x, m) = (*row, self.b.len());
        let (b, a) = (&self.b[..m], &self.a[..m]);
        for l in 0..W {
            row[l] = z[0][l] + b[0] * x[l];
        }
        for k in 0..m - 2 {
            for l in 0..W {
                z[k][l] = z[k + 1][l] + x[l] * b[k + 1] - row[l] * a[k + 1];
            }
        }
        for l in 0..W {
            z[m - 2][l] = x[l] * b[m - 1] - row[l] * a[m - 1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::design::notch;
    use super::super::lanes::view;
    use super::recursive::LANES;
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
        let out: ArrayD<f64> = filter
            .made(&x.view(), true)
            .expect("lanes past its extension");
        assert!(out.as_slice().is_some());
        let lane = |i| out.index_axis(Axis(0), i);
        assert!(lane(0).iter().all(|v| v.is_nan()));
        assert!(lane(1).iter().all(|v| (v - 1.0).abs() < 1e-12));
    }

    #[test]
    fn a_result_in_turn_is_c_ordered() {
        // whose sums a later mean makes in scipy's order
        let filter = Filtfilt::of_section(0, notch(0.25, 2.0).unwrap()).expect("a notch");
        let x = ArrayD::from_elem(IxDyn(&[12, 2]), 1.0f64);
        for filters in [vec![filter.clone()], vec![filter; 2]] {
            let out = in_turn(&filters, &x.view(), true).expect("lanes past its extension");
            assert_eq!(view::<f64>(&out).unwrap().strides(), [2, 1]);
        }
    }

    #[test]
    fn a_result_past_the_float_is_declined() {
        let filter = Filtfilt::of_section(0, notch(0.25, 2.0).unwrap()).expect("a notch");
        let mut x = ArrayD::from_elem(IxDyn(&[12]), 0.0f64);
        x[4] = f64::MAX;
        x[6] = f64::MIN;
        assert!(filter.filtered(&x.view()).is_none());
        x.fill(f64::MAX);
        let short = x.slice_axis(Axis(0), (0..9).into());
        assert!(
            filter.filtered(&short).is_none(),
            "no longer than its extension"
        );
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
