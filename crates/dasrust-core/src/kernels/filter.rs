//! A recursive filter of second-order sections run along an axis, as
//! scipy's `sosfilt` runs it (`Patch.pass_filter`), and forward and back
//! from scipy's start states over scipy's odd extension, as its
//! `sosfiltfilt` does. The sections and the start states are designed in
//! Python, by scipy, where dascore designs them, and by `design` where
//! there is no Python; the engine runs the recurrence, each operation in
//! scipy's order, so the results of the same sections are scipy's bit for
//! bit. Float32 data run through float64 sections as scipy
//! runs them: extended in float32, filtered in float64, the result cast
//! back to float32 as dascore casts it.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis};

use super::design::steady;
use super::lanes::{Sample, laid};
use super::recursive::{self, Recurrence};

/// Second-order sections and how they are run.
#[derive(Clone, Debug, PartialEq)]
pub struct Sections {
    /// Each section's b0, b1, b2, a1 and a2; a0 is one.
    pub coefficients: Vec<[f64; 5]>,
    /// The start state of each section for a step of one (scipy's
    /// `sosfilt_zi`), run forward and back; None for one pass from rest.
    pub start: Option<Vec<[f64; 2]>>,
    /// The samples of odd extension at each end, forward and back.
    pub edge: usize,
    /// Whether the sections are float32, for float32 data only; float64
    /// sections run on either.
    pub single: bool,
}

/// The samples of odd extension at each end `sosfiltfilt` runs sections
/// over: three times their taps, two a section and one, less the
/// second-order terms both sides lack.
pub fn extension(sections: &[[f64; 5]]) -> usize {
    let lacking = |k: usize| sections.iter().filter(|c| c[k] == 0.0).count();
    3 * (2 * sections.len() + 1 - lacking(2).min(lacking(4)))
}

impl Sections {
    /// Float64 sections run forward and back as `sosfiltfilt` runs them, or
    /// once from rest as `sosfilt` does; None where a section has no steady
    /// state to start from, as scipy refuses it.
    pub fn new(coefficients: Vec<[f64; 5]>, zerophase: bool) -> Option<Sections> {
        let (start, edge) = match zerophase {
            true => (Some(steady(&coefficients)?), extension(&coefficients)),
            false => (None, 0),
        };
        Some(Sections {
            coefficients,
            start,
            edge,
            single: false,
        })
    }

    /// Whether a lane of `n` samples is one these sections run on: forward
    /// and back, longer than its extension (scipy refuses others).
    pub fn fits(&self, n: usize) -> bool {
        n > 0 && (self.start.is_none() || n > self.edge && self.edge > 0)
    }

    /// Whether the sections run on data of `T`: float32 sections on
    /// float32 data only.
    pub fn runs_on<T: Sample>(&self) -> bool {
        !self.single || size_of::<T>() == 4
    }

    /// The lanes of `x` along `axis` filtered, laid out as scipy lays its
    /// result (the other axes in order, the filtered one innermost); None
    /// where a lane is not finite (scipy's to run) or does not fit.
    pub fn filtered<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<T>> {
        self.made(x, axis, false)
    }

    /// As `filtered`, whatever the lanes hold: a sample not finite is one to
    /// the recurrence as it is to scipy's.
    pub fn filtered_any<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize) -> Option<ArrayD<T>> {
        self.made(x, axis, true)
    }

    fn made<T: Sample>(&self, x: &ArrayViewD<'_, T>, axis: usize, any: bool) -> Option<ArrayD<T>> {
        let axes: Vec<usize> = (0..x.ndim()).filter(|&a| a != axis).chain([axis]).collect();
        let mut out = laid(x.shape(), &axes);
        let ins: Vec<ArrayView1<'_, T>> = x.lanes(Axis(axis)).into_iter().collect();
        let mut outs: Vec<ArrayViewMut1<'_, T>> = out.lanes_mut(Axis(axis)).into_iter().collect();
        self.run(Some(&ins), &mut outs, any).then_some(out)
    }

    /// The lanes of `x` along `axis` filtered in place; false where one is
    /// not finite or does not fit, `x` then part written.
    pub fn filter_in_place<T: Sample>(&self, x: &mut ArrayViewMutD<'_, T>, axis: usize) -> bool {
        let mut lanes: Vec<ArrayViewMut1<'_, T>> = x.lanes_mut(Axis(axis)).into_iter().collect();
        self.run(None, &mut lanes, false)
    }

    /// A lane filtered in place, whatever it holds, as `filtered_any`
    /// filters it; false where it does not fit.
    pub fn filter_lane<T: Sample>(&self, lane: ArrayViewMut1<'_, T>) -> bool {
        self.run(None, &mut [lane], true)
    }

    /// `recursive::filtered` in the sections' float; false too where a lane
    /// does not fit, or the sections do not run on the data.
    fn run<T: Sample>(
        &self,
        ins: Option<&[ArrayView1<'_, T>]>,
        outs: &mut [ArrayViewMut1<'_, T>],
        any: bool,
    ) -> bool {
        if !self.runs_on::<T>() || outs.first().is_some_and(|lane| !self.fits(lane.len())) {
            return false;
        }
        let back = self.start.as_ref().map(|_| self.edge);
        match self.single {
            true => recursive::filtered(&self.cascade::<T>(), back, ins, outs, any),
            false => recursive::filtered(&self.cascade::<f64>(), back, ins, outs, any),
        }
    }

    fn cascade<C: Sample>(&self) -> Cascade<C> {
        Cascade {
            sections: (self.coefficients.iter())
                .map(|c| c.map(C::narrow))
                .collect(),
            start: match &self.start {
                Some(start) => start.iter().map(|z| z.map(C::narrow)).collect(),
                None => vec![[C::zero(); 2]; self.coefficients.len()],
            },
        }
    }
}

/// Sections in the float they run in, and the start state of each.
struct Cascade<C> {
    sections: Vec<[C; 5]>,
    start: Vec<[C; 2]>,
}

impl<C: Sample> Recurrence<C> for Cascade<C> {
    /// Each section's two states, a lane's beside each other lane's.
    type State<const W: usize> = Vec<[[C; W]; 2]>;

    fn state<const W: usize>(&self, first: [C; W]) -> Self::State<W> {
        let of = |z: &[C; 2]| z.map(|z| first.map(|v| z * v));
        self.start.iter().map(of).collect()
    }

    /// A sample of each lane through every section in turn (transposed
    /// direct form II), each operation in scipy's order.
    #[inline(always)]
    fn step<const W: usize>(&self, state: &mut Self::State<W>, row: &mut [C; W]) {
        let mut current = *row;
        // coefficients by value: no write to a state can change them
        for (&c, [z0, z1]) in self.sections.iter().zip(state) {
            let mut made = [C::zero(); W];
            for g in 0..W {
                made[g] = c[0] * current[g] + z0[g];
                z0[g] = c[1] * current[g] - c[3] * made[g] + z1[g];
                z1[g] = c[2] * current[g] - c[4] * made[g];
            }
            current = made;
        }
        *row = current;
    }
}

#[cfg(test)]
mod tests {
    use super::recursive::LANES;
    use super::*;
    use ndarray::{Array2, IxDyn};

    fn filtered(sections: &Sections, rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        let n = rows[0].len();
        let flat: Vec<f64> = rows.concat();
        let x = Array2::from_shape_vec((flat.len() / n, n), flat).unwrap();
        let out = sections.filtered(&x.view().into_dyn(), 1).unwrap();
        (out.outer_iter())
            .map(|r| r.iter().copied().collect())
            .collect()
    }

    #[test]
    fn one_section_from_rest_is_its_difference_equation() {
        // y[n] = 0.5 x[n] + 0.25 y[n-1], lanes beyond a block too
        let sections = Sections {
            coefficients: vec![[0.5, 0.0, 0.0, -0.25, 0.0]],
            start: None,
            edge: 0,
            single: false,
        };
        let out = filtered(&sections, vec![vec![1.0, 0.0, 0.0]; LANES + 3]);
        assert!(out.iter().all(|r| r == &[0.5, 0.125, 0.03125]));
    }

    #[test]
    fn lanes_beside_others_are_filtered_as_alone() {
        let sections = vec![[0.1, 0.2, 0.1, -0.5, 0.2], [0.5, 0.5, 0.0, -0.3, 0.0]];
        let lane = |k: usize| (0..20).map(|i| ((i * (k + 3)) as f64).sin()).collect();
        for zerophase in [true, false] {
            let sections = Sections::new(sections.clone(), zerophase).unwrap();
            let alone: Vec<Vec<f64>> = (0..LANES + 3)
                .flat_map(|k| filtered(&sections, vec![lane(k)]))
                .collect();
            for count in 1..=alone.len() {
                let out = filtered(&sections, (0..count).map(lane).collect());
                assert_eq!(out, alone[..count]);
            }
        }
    }

    #[test]
    fn a_sample_not_finite_is_the_callers_to_allow() {
        let sections = Sections::new(vec![[0.5, 0.0, 0.0, -0.25, 0.0]], false).unwrap();
        let x = Array2::from_shape_vec((1, 4), vec![1.0, f64::NAN, 0.0, 0.0]).unwrap();
        let x = x.into_dyn();
        assert!(sections.filtered(&x.view(), 1).is_none());
        let out = sections.filtered_any(&x.view(), 1).unwrap();
        // nothing before the sample is touched, everything after it is
        assert!(out[[0, 0]] == 0.5 && out.iter().skip(1).all(|y| y.is_nan()));
        // a lane from its end
        let mut lane = ndarray::arr1(&[0.0, f64::NAN, 1.0]);
        assert!(sections.filter_lane(lane.slice_mut(ndarray::s![..;-1])));
        assert!(lane[2] == 0.5 && lane[1].is_nan() && lane[0].is_nan());
    }

    #[test]
    fn finite_samples_are_filtered_though_a_result_is_not() {
        let sections = Sections {
            coefficients: vec![[2.0, 0.0, 0.0, 0.0, 0.0]],
            start: None,
            edge: 0,
            single: false,
        };
        let out = filtered(&sections, vec![vec![1.0, f64::MAX]]);
        assert_eq!(out, [[2.0, f64::INFINITY]]);
    }

    #[test]
    fn sections_run_as_scipy_runs_them() {
        // an odd order's first-order section has one tap less
        let sections = vec![[0.1, 0.2, 0.1, -0.5, 0.2], [0.5, 0.5, 0.0, -0.3, 0.0]];
        assert_eq!(extension(&sections), 12);
        let back = Sections::new(sections.clone(), true).unwrap();
        assert_eq!((back.edge, back.start.unwrap().len()), (12, 2));
        assert_eq!(Sections::new(sections, false).unwrap().start, None);
        assert_eq!(Sections::new(vec![[1.0, 0.0, 0.0, -1.0, 0.0]], true), None);
    }

    #[test]
    fn forward_and_back_keeps_a_constant() {
        // a lowpass from its steady state passes a constant unchanged
        let sections = Sections {
            coefficients: vec![[0.5, 0.0, 0.0, -0.5, 0.0]],
            start: Some(vec![[0.5, 0.0]]),
            edge: 3,
            single: false,
        };
        assert!(!sections.fits(3) && sections.fits(4));
        assert_eq!(filtered(&sections, vec![vec![2.0; 5]]), [[2.0; 5]]);
        let mut short = ArrayD::<f64>::zeros(IxDyn(&[2, 3]));
        assert!(!sections.filter_in_place(&mut short.view_mut(), 1));
    }
}
