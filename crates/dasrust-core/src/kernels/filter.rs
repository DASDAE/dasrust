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
//!
//! The recurrence waits on its own last result at every sample, so a lane
//! alone runs no faster than scipy's loop. The engine runs `LANES` lanes
//! side by side instead, their samples interleaved, so each step is one
//! vector operation over the lanes and no lane waits on another.

use ndarray::{ArrayD, ArrayView1, ArrayViewD, ArrayViewMut1, ArrayViewMutD, Axis};

use super::design::steady;
use super::lanes::{Sample, in_blocks, laid, width};
use super::ops::finite;

/// Lanes filtered side by side, where there are as many.
const LANES: usize = 8;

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

/// Each section's two states, a lane's beside each other lane's.
type States<T, const W: usize> = Vec<[[T; W]; 2]>;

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
        n > 0 && (self.start.is_none() || n > self.edge)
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
        let fine = in_blocks(&mut outs, LANES, x.len(), |at, block| {
            let Some(buffer) = self.run(&ins[at..at + block.len()], any) else {
                return false;
            };
            buffer.scatter(self.reach(), block);
            true
        });
        fine.then_some(out)
    }

    /// The lanes of `x` along `axis` filtered in place; false where one is
    /// not finite or does not fit, `x` then part written.
    pub fn filter_in_place<T: Sample>(&self, x: &mut ArrayViewMutD<'_, T>, axis: usize) -> bool {
        let len = x.len();
        let mut lanes: Vec<ArrayViewMut1<'_, T>> = x.lanes_mut(Axis(axis)).into_iter().collect();
        in_blocks(&mut lanes, LANES, len, |_, block| {
            let views: Vec<ArrayView1<'_, T>> = block.iter().map(|l| l.view()).collect();
            let Some(buffer) = self.run(&views, false) else {
                return false;
            };
            drop(views);
            buffer.scatter(self.reach(), block);
            true
        })
    }

    /// A block of lanes filtered, in float64 where the sections are and
    /// the data float32; None where a lane is not finite (unless `any` may
    /// be) or does not fit, or the sections do not run on the data.
    fn run<T: Sample>(&self, lanes: &[ArrayView1<'_, T>], any: bool) -> Option<Buffer<T>> {
        let runs = self.runs_on::<T>() && (any || lanes.iter().all(|lane| finite(*lane)));
        if !runs {
            return None;
        }
        if !self.single && size_of::<T>() == 4 {
            let mut buffer = vec![];
            return self
                .block(lanes, &mut buffer)
                .then_some(Buffer::Double(buffer));
        }
        let mut buffer = vec![];
        self.block(lanes, &mut buffer)
            .then_some(Buffer::Data(buffer))
    }

    /// A block of lanes extended in their float `T` and filtered in `C`
    /// into `buffer`, their samples interleaved (a sample of each lane in
    /// turn); false where a lane does not fit.
    fn block<T: Sample, C: Sample>(
        &self,
        lanes: &[ArrayView1<'_, T>],
        buffer: &mut Vec<C>,
    ) -> bool {
        let n = lanes[0].len();
        if !self.fits(n) {
            return false;
        }
        let edge = self.reach();
        let len = n + 2 * edge;
        let wide = width(lanes.len());
        buffer.resize(len * wide, C::zero());
        let two = T::one() + T::one();
        let up = |v: T| C::narrow(v.wide());
        for (g, x) in lanes.iter().enumerate() {
            let (first, last) = (x[0], x[n - 1]);
            for j in 0..edge {
                buffer[j * wide + g] = up(two * first - x[edge - j]);
                buffer[(edge + n + j) * wide + g] = up(two * last - x[n - 2 - j]);
            }
            for (k, &v) in x.iter().enumerate() {
                buffer[(edge + k) * wide + g] = up(v);
            }
        }
        let sections: Vec<[C; 5]> = (self.coefficients.iter())
            .map(|c| c.map(C::narrow))
            .collect();
        let start: Option<Vec<[C; 2]>> =
            (self.start.as_ref()).map(|s| s.iter().map(|z| z.map(C::narrow)).collect());
        passes(&sections, start.as_deref(), buffer, wide);
        true
    }

    /// The samples of odd extension at each end as run: none from rest.
    fn reach(&self) -> usize {
        match self.start {
            Some(_) => self.edge,
            None => 0,
        }
    }
}

/// A block of lanes filtered, their samples interleaved: in the data's
/// float, or in float64.
enum Buffer<T> {
    Data(Vec<T>),
    Double(Vec<f64>),
}

impl<T: Sample> Buffer<T> {
    /// The lanes' filtered samples, past the `edge` of extension, written
    /// out in their float.
    fn scatter(&self, edge: usize, block: &mut [ArrayViewMut1<'_, T>]) {
        match self {
            Buffer::Data(buffer) => scattered(buffer, edge, block),
            Buffer::Double(buffer) => scattered(buffer, edge, block),
        }
    }
}

fn scattered<T: Sample, C: Sample>(buffer: &[C], edge: usize, block: &mut [ArrayViewMut1<'_, T>]) {
    let wide = width(block.len());
    for (g, lane) in block.iter_mut().enumerate() {
        for (k, o) in lane.iter_mut().enumerate() {
            *o = T::narrow(buffer[(edge + k) * wide + g].wide());
        }
    }
}

/// The interleaved lanes run forward, from each section's start state
/// times each lane's first sample, then, where there is a start, back from
/// it times each lane's last result; from rest, once forward. In the
/// processor's wider vectors where it has them.
fn passes<T: Sample>(sections: &[[T; 5]], start: Option<&[[T; 2]]>, buffer: &mut [T], wide: usize) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        /// `run` compiled for AVX2.
        #[target_feature(enable = "avx2")]
        fn avx2<T: Sample>(
            sections: &[[T; 5]],
            start: Option<&[[T; 2]]>,
            buffer: &mut [T],
            wide: usize,
        ) {
            run(sections, start, buffer, wide);
        }
        // SAFETY: the processor has AVX2.
        return unsafe { avx2(sections, start, buffer, wide) };
    }
    #[inline(always)]
    fn run<T: Sample>(
        sections: &[[T; 5]],
        start: Option<&[[T; 2]]>,
        buffer: &mut [T],
        wide: usize,
    ) {
        match wide {
            1 => across::<T, 1>(sections, start, buffer),
            2 => across::<T, 2>(sections, start, buffer),
            4 => across::<T, 4>(sections, start, buffer),
            _ => across::<T, LANES>(sections, start, buffer),
        }
    }
    run(sections, start, buffer, wide);
}

/// `passes` over rows of `W` lanes.
#[inline(always)]
fn across<T: Sample, const W: usize>(
    sections: &[[T; 5]],
    start: Option<&[[T; 2]]>,
    buffer: &mut [T],
) {
    let rows = buffer.as_chunks_mut::<W>().0;
    let mut state = states(sections.len(), start, rows[0]);
    for row in rows.iter_mut() {
        step(sections, &mut state, row);
    }
    if start.is_some() {
        let mut state = states(sections.len(), start, rows[rows.len() - 1]);
        for row in rows.iter_mut().rev() {
            step(sections, &mut state, row);
        }
    }
}

/// Each section's states: its start state times each lane's sample `at`,
/// or rest.
fn states<T: Sample, const W: usize>(
    n: usize,
    start: Option<&[[T; 2]]>,
    at: [T; W],
) -> States<T, W> {
    match start {
        Some(start) => (start.iter())
            .map(|z| [at.map(|v| z[0] * v), at.map(|v| z[1] * v)])
            .collect(),
        None => vec![[[T::zero(); W]; 2]; n],
    }
}

/// A sample of each lane through every section in turn (transposed direct
/// form II), each operation in scipy's order.
#[inline(always)]
fn step<T: Sample, const W: usize>(
    sections: &[[T; 5]],
    state: &mut States<T, W>,
    row: &mut [T; W],
) {
    let mut current = *row;
    for (c, [z0, z1]) in sections.iter().zip(state.iter_mut()) {
        let mut made = [T::zero(); W];
        for g in 0..W {
            made[g] = c[0] * current[g] + z0[g];
            z0[g] = c[1] * current[g] - c[3] * made[g] + z1[g];
            z1[g] = c[2] * current[g] - c[4] * made[g];
        }
        current = made;
    }
    *row = current;
}

#[cfg(test)]
mod tests {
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
